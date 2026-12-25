"""
Experimental V4.1 Pure-NumPy Prototype (Direction 1 Alpha Upgrade).
Does NOT modify `app/benter3_model.py` or production artifacts.

Key V4.1 changes vs V4.0:
  - 66 features (0..40 identical to V3, 41..53 V4 extras, 54..65 V4.1 raw-skill,
    prior-market EMA, class-neutral speed fig, pre-Val draw prior & 90d activity)
  - Drops SetAttention (cols 24, 25) from GBDT & Stage-2 (proved +0.00618 worse OOS)
  - Fixes cols 51/52 (jockey/trainer Z-scores) to standardize RAW skill (54, 56)
  - Adds `DirectMarketResidualLinear` (exact convex Newton-Raphson Win-NLL learner)
  - Stabilizes Stage-2 combiner with stronger ridge grid (15..600) on 7 clean cols
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.benter3_model import (
    GBDT_MASKED_INDICES,
    NUM_V3_FEATURES,
    V3_FEATURE_NAMES,
    DynamicBayesianStateTracker,
    PlackettLuceGBDT,
    _softmax_1d,
    _surf_dist_bucket,
)

V4_EXTRA_FEATURE_NAMES: List[str] = [
    "jockey_eb_mu",          # 41: Separate EB Jockey market-excess skill
    "trainer_eb_mu",         # 42: Separate EB Trainer market-excess skill
    "class_delta",           # 43: Class rank change vs prior run (+ = class drop!)
    "same_cd_top3_eb",       # 44: EB top-3 excess at same (venue, surf, dist_band)
    "recent_margin_edge",    # 45: Recency-weighted beaten-lengths edge (last 5)
    "field_size_norm",       # 46: (n_runners - 12.0) / 3.0
    "bayes_mu_z",            # 47: Within-race Z-score of bayes_mu (col 2)
    "form_score_z",          # 48: Within-race Z-score of form_score (col 4)
    "variant_speed_fig_z",   # 49: Within-race Z-score of variant_speed_fig (col 37)
    "last400_par_edge_z",    # 50: Within-race Z-score of last400_par_edge (col 5)
    "jockey_eb_z",           # 51: Within-race Z-score of jockey_raw_win_eb (col 54)
    "trainer_eb_z",          # 52: Within-race Z-score of trainer_raw_win_eb (col 56)
    "horse_win_eb",          # 53: EB horse career win-excess over market
    "jockey_raw_win_eb",     # 54: (j_wins + 2.5) / (j_starts + 30.0)
    "jockey_raw_t3_eb",      # 55: (j_top3 + 7.5) / (j_starts + 30.0)
    "trainer_raw_win_eb",    # 56: (t_wins + 3.5) / (t_starts + 40.0)
    "trainer_raw_t3_eb",     # 57: (t_top3 + 10.5) / (t_starts + 40.0)
    "horse_raw_win_eb",      # 58: (h_wins + 0.6) / (h_starts + 7.0)
    "horse_raw_t3_eb",       # 59: (h_top3 + 1.8) / (h_starts + 7.0)
    "horse_prev_mkt_ema",    # 60: Field-size-inv EMA of horse prior-race market log-prob
    "horse_prev_mkt_ema_z",  # 61: Within-race Z-score of col 60
    "abs_speed_fig",         # 62: Class-neutral track-variant & weight speed figure EMA
    "abs_speed_fig_z",       # 63: Within-race Z-score of col 62
    "draw_track_prior",      # 64: Strictly pre-Val EB draw-win excess for venue/surf/dist/draw
    "runs_in_90d_norm",      # 65: min(5, starts_in_last_90d) / 3.0
]

V4_FEATURE_NAMES: List[str] = list(V3_FEATURE_NAMES[:41]) + V4_EXTRA_FEATURE_NAMES
NUM_V4_FEATURES: int = len(V4_FEATURE_NAMES)
assert NUM_V3_FEATURES in (41, 66) and NUM_V4_FEATURES == 66

# Mask market (0,1), live-only (7,8,9), AND SetAttention (24,25)
V4_MASKED_INDICES: Tuple[int, ...] = tuple(sorted(set(GBDT_MASKED_INDICES) | {24, 25}))
V4_GBDT_FEATURE_INDICES: Tuple[int, ...] = tuple(
    i for i in range(NUM_V4_FEATURES) if i not in V4_MASKED_INDICES
)


def parse_class_rank(race_class: str) -> float:
    """Numeric HKJC class rank (lower = stronger class, higher = weaker class).
    Therefore class_delta = curr_rank - prev_rank > 0 means a CLASS DROP."""
    s = str(race_class or "").strip()
    if not s:
        return 5.5
    if "一級賽" in s:
        return 1.0
    if "二級賽" in s:
        return 1.5
    if "三級賽" in s:
        return 2.0
    if "四歲" in s or "打吡" in s:
        return 2.5
    if "第一班" in s:
        return 3.0
    if "第二班" in s:
        return 4.0
    if "第三班" in s:
        return 5.0
    if "第四班" in s:
        return 6.0
    if "第五班" in s:
        return 7.0
    if "新馬" in s:
        return 6.5
    return 5.5


def make_draw_prior_key(venue: str, surface: str, distance_m: int, draw: int) -> str:
    surf_tag = "AWT" if "全天候" in (surface or "") else "TURF"
    d = int(distance_m or 1200)
    if venue == "ST" and surf_tag == "TURF" and d == 1000:
        dist_band = "ST1000"
    else:
        _, dist_band = _surf_dist_bucket(surface, d)
    dr = int(draw or 6)
    if dr <= 1:
        db = "1"
    elif dr <= 4:
        db = "2-4"
    elif dr <= 8:
        db = "5-8"
    elif dr <= 11:
        db = "9-11"
    else:
        db = "12+"
    return f"{venue}|{surf_tag}|{dist_band}|{db}"


def finalize_v4_race_matrix(X: np.ndarray) -> np.ndarray:
    """Computes shared within-race relative Z-score & field-size features (cols 46..52, 61, 63)."""
    n = X.shape[0]
    if n == 0:
        return X
    X[:, 46] = (float(n) - 12.0) / 3.0
    z_pairs = (
        (2, 47),   # bayes_mu -> bayes_mu_z
        (4, 48),   # form_score -> form_score_z
        (37, 49),  # variant_speed_fig -> variant_speed_fig_z
        (5, 50),   # last400_par_edge -> last400_par_edge_z
        (54, 51),  # jockey_raw_win_eb -> jockey_eb_z (V4.1 raw skill!)
        (56, 52),  # trainer_raw_win_eb -> trainer_eb_z (V4.1 raw skill!)
        (60, 61),  # horse_prev_mkt_ema -> horse_prev_mkt_ema_z
        (62, 63),  # abs_speed_fig -> abs_speed_fig_z
    )
    for src, dst in z_pairs:
        col = X[:, src]
        if float(np.ptp(col)) < 1e-5:
            X[:, dst] = 0.0
        else:
            m = float(np.mean(col))
            sd = max(1e-3, float(np.std(col)))
            X[:, dst] = np.clip((col - m) / sd, -3.5, 3.5)
    return X


class DynamicBayesianStateTrackerV4(DynamicBayesianStateTracker):
    """Extends DynamicBayesianStateTracker with chronological V4.1 skill & speed trackers."""

    def __init__(self, prior_state: Optional[Dict[str, Any]] = None) -> None:
        self.jockey_stats: Dict[str, Dict[str, float]] = {}
        self.trainer_stats: Dict[str, Dict[str, float]] = {}
        self.horse_cd_stats: Dict[str, Dict[str, float]] = {}
        self.horse_win_stats: Dict[str, Dict[str, float]] = {}
        self.horse_margins: Dict[str, List[float]] = {}
        self.horse_prev_mkt_ema: Dict[str, float] = {}
        self.horse_abs_sf: Dict[str, List[float]] = {}
        self.horse_run_dates: Dict[str, List[str]] = {}
        self.last_class_rank: Dict[str, float] = {}
        self.draw_track_priors: Dict[str, float] = {}
        super().__init__(prior_state)

    def predict_v4_extras(
        self,
        horse_code: str,
        trainer: str,
        jockey: str,
        venue_code: str,
        surface: str,
        distance_m: int,
        race_class: str,
        draw: int = 6,
        race_date: str = "",
    ) -> Dict[str, float]:
        j_rec = self.jockey_stats.get(jockey) if jockey else None
        if j_rec and j_rec.get("starts", 0.0) >= 1.0:
            n_j = float(j_rec["starts"])
            jw = float(j_rec["wins"])
            jt3 = float(j_rec["top3"])
            ex_jw = jw - float(j_rec["exp_wins"])
            ex_jt3 = jt3 - float(j_rec["exp_top3"])
            j_eb = max(-0.35, min(0.35, (ex_jw * 1.5 + ex_jt3 * 0.6) / (n_j + 35.0)))
            j_raw_w = (jw + 2.5) / (n_j + 30.0)
            j_raw_t3 = (jt3 + 7.5) / (n_j + 30.0)
        else:
            j_eb = 0.0
            j_raw_w = 2.5 / 30.0
            j_raw_t3 = 7.5 / 30.0

        t_rec = self.trainer_stats.get(trainer) if trainer else None
        if t_rec and t_rec.get("starts", 0.0) >= 1.0:
            n_t = float(t_rec["starts"])
            tw = float(t_rec["wins"])
            tt3 = float(t_rec["top3"])
            ex_tw = tw - float(t_rec["exp_wins"])
            ex_tt3 = tt3 - float(t_rec["exp_top3"])
            t_eb = max(-0.35, min(0.35, (ex_tw * 1.5 + ex_tt3 * 0.6) / (n_t + 45.0)))
            t_raw_w = (tw + 3.5) / (n_t + 40.0)
            t_raw_t3 = (tt3 + 10.5) / (n_t + 40.0)
        else:
            t_eb = 0.0
            t_raw_w = 3.5 / 40.0
            t_raw_t3 = 10.5 / 40.0

        curr_cr = parse_class_rank(race_class)
        prev_cr = self.last_class_rank.get(horse_code) if horse_code else None
        cls_delta = max(-2.5, min(2.5, curr_cr - float(prev_cr))) if prev_cr is not None else 0.0

        surf_tag, dist_band = _surf_dist_bucket(surface, distance_m)
        cd_key = f"{horse_code}|{venue_code}|{surf_tag}|{dist_band}"
        cd_rec = self.horse_cd_stats.get(cd_key) if horse_code else None
        if cd_rec and cd_rec.get("starts", 0.0) >= 1.0:
            cd_eb = max(
                -0.35,
                min(0.35, (float(cd_rec["top3"]) - float(cd_rec["exp_top3"])) / (float(cd_rec["starts"]) + 4.0)),
            )
        else:
            cd_eb = 0.0

        m_hist = self.horse_margins.get(horse_code) if horse_code else None
        if m_hist:
            ws = [0.72 ** i for i in range(len(m_hist))]
            m_edge = sum(w * v for w, v in zip(ws, m_hist)) / max(1e-6, sum(ws))
        else:
            m_edge = 0.0

        hw_rec = self.horse_win_stats.get(horse_code) if horse_code else None
        if hw_rec and hw_rec.get("starts", 0.0) >= 1.0:
            nh = float(hw_rec["starts"])
            h_wins = float(hw_rec["wins"])
            h_t3 = float(hw_rec.get("top3", 0.0))
            hw_eb = max(-0.30, min(0.35, (h_wins - float(hw_rec["exp_wins"])) / (nh + 8.0)))
            h_raw_w = (h_wins + 0.6) / (nh + 7.0)
            h_raw_t3 = (h_t3 + 1.8) / (nh + 7.0)
        else:
            hw_eb = 0.0
            h_raw_w = 0.6 / 7.0
            h_raw_t3 = 1.8 / 7.0

        prev_mkt_ema = float(self.horse_prev_mkt_ema.get(horse_code, 0.0)) if horse_code else 0.0

        asf_hist = self.horse_abs_sf.get(horse_code) if horse_code else None
        if asf_hist:
            aw_base = [0.55, 0.30, 0.15, 0.08, 0.05][: len(asf_hist)]
            abs_sf_val = sum(w * v for w, v in zip(aw_base, asf_hist)) / max(1e-6, sum(aw_base))
        else:
            abs_sf_val = 0.0

        draw_key = make_draw_prior_key(venue_code, surface, distance_m, draw)
        draw_prior_val = float(self.draw_track_priors.get(draw_key, 0.0))

        runs_90d = 0
        if horse_code and race_date:
            rd_list = self.horse_run_dates.get(horse_code) or []
            if rd_list:
                try:
                    d_now = datetime.strptime(race_date, "%Y-%m-%d")
                    for rd_s in rd_list:
                        if 0 < (d_now - datetime.strptime(rd_s, "%Y-%m-%d")).days <= 90:
                            runs_90d += 1
                except Exception:
                    pass
        runs_90d_norm = min(5, runs_90d) / 3.0

        return {
            "jockey_eb_mu": j_eb,
            "trainer_eb_mu": t_eb,
            "class_delta": cls_delta,
            "same_cd_top3_eb": cd_eb,
            "recent_margin_edge": m_edge,
            "horse_win_eb": hw_eb,
            "jockey_raw_win_eb": j_raw_w,
            "jockey_raw_t3_eb": j_raw_t3,
            "trainer_raw_win_eb": t_raw_w,
            "trainer_raw_t3_eb": t_raw_t3,
            "horse_raw_win_eb": h_raw_w,
            "horse_raw_t3_eb": h_raw_t3,
            "horse_prev_mkt_ema": prev_mkt_ema,
            "abs_speed_fig": abs_sf_val,
            "draw_track_prior": draw_prior_val,
            "runs_in_90d_norm": runs_90d_norm,
        }

    def update_race(
        self,
        race_meta: Dict[str, Any],
        runners_outcomes: List[Dict[str, Any]],
    ) -> None:
        super().update_race(race_meta, runners_outcomes)
        if not runners_outcomes:
            return
        dist_m = int(race_meta.get("distance_m", 1200) or 1200)
        venue_code = str(race_meta.get("venue_code") or race_meta.get("venue") or "ST")
        surface = str(race_meta.get("surface", "草地") or "草地")
        race_date = str(race_meta.get("date", "") or "")
        curr_cr = parse_class_rank(str(race_meta.get("race_class") or ""))
        surf_tag, dist_band = _surf_dist_bucket(surface, dist_m)
        n_field = max(2, len(runners_outcomes))
        log_unif = math.log(1.0 / n_field)

        for o in runners_outcomes:
            pos = int(o.get("finish_pos", 99) or 99)
            if pos > n_field + 2:
                continue
            hc = str(o.get("horse_code") or "").strip()
            trainer = str(o.get("trainer") or "").strip()
            jockey = str(o.get("jockey") or "").strip()
            mkt_p = float(o.get("mkt_win_prob") or (1.0 / n_field))
            beaten_l = float(o.get("beaten_lengths") or max(0.0, (pos - 1) * 1.1))
            exp_t3 = min(0.90, mkt_p * (2.6 if n_field >= 7 else 1.8))
            is_w = 1.0 if pos == 1 else 0.0
            is_t3 = 1.0 if pos <= 3 else 0.0

            if jockey:
                jr = self.jockey_stats.setdefault(
                    jockey, {"starts": 0.0, "wins": 0.0, "top3": 0.0, "exp_wins": 0.0, "exp_top3": 0.0}
                )
                jr["starts"] += 1.0
                jr["wins"] += is_w
                jr["top3"] += is_t3
                jr["exp_wins"] += mkt_p
                jr["exp_top3"] += exp_t3

            if trainer:
                tr = self.trainer_stats.setdefault(
                    trainer, {"starts": 0.0, "wins": 0.0, "top3": 0.0, "exp_wins": 0.0, "exp_top3": 0.0}
                )
                tr["starts"] += 1.0
                tr["wins"] += is_w
                tr["top3"] += is_t3
                tr["exp_wins"] += mkt_p
                tr["exp_top3"] += exp_t3

            if hc:
                cd_key = f"{hc}|{venue_code}|{surf_tag}|{dist_band}"
                cr = self.horse_cd_stats.setdefault(
                    cd_key, {"starts": 0.0, "top3": 0.0, "exp_top3": 0.0}
                )
                cr["starts"] += 1.0
                cr["top3"] += is_t3
                cr["exp_top3"] += exp_t3

                hw = self.horse_win_stats.setdefault(
                    hc, {"starts": 0.0, "wins": 0.0, "top3": 0.0, "exp_wins": 0.0}
                )
                hw["starts"] += 1.0
                hw["wins"] += is_w
                hw["top3"] += is_t3
                hw["exp_wins"] += mkt_p

                m_score = max(-1.2, min(1.0, (3.5 - beaten_l) / 4.5))
                mh = self.horse_margins.setdefault(hc, [])
                mh.insert(0, round(m_score, 4))
                del mh[5:]

                # Field-size-invariant log market prob EMA
                rel_mkt = max(-3.0, min(2.5, math.log(max(1e-4, mkt_p)) - log_unif))
                if hc in self.horse_prev_mkt_ema:
                    self.horse_prev_mkt_ema[hc] = 0.65 * self.horse_prev_mkt_ema[hc] + 0.35 * rel_mkt
                else:
                    self.horse_prev_mkt_ema[hc] = rel_mkt

                abs_sf = o.get("abs_speed_fig")
                if abs_sf is not None:
                    al = self.horse_abs_sf.setdefault(hc, [])
                    al.insert(0, round(max(-2.5, min(2.5, float(abs_sf))), 4))
                    del al[5:]

                if race_date:
                    rd = self.horse_run_dates.setdefault(hc, [])
                    rd.insert(0, race_date)
                    del rd[12:]

                self.last_class_rank[hc] = curr_cr


def _pl_top_k_grad_hess(
    logits: np.ndarray,
    ord_idx: np.ndarray,
    top_k: int = 3,
) -> Tuple[float, np.ndarray, np.ndarray]:
    return PlackettLuceGBDT.plackett_luce_grad_hess(logits, ord_idx, top_k=top_k)


class FastPlackettLuceGBDT:
    """
    Pre-binned uint8 histogram Plackett-Luce GBDT (100% pure-NumPy, exact JSON parity
    with `app.benter3_model.PlackettLuceGBDT`).
    """

    def __init__(self, model_dict: Optional[Dict[str, Any]] = None) -> None:
        self.beta_mkt: float = 0.0
        self.learning_rate: float = 0.05
        self.trees: List[Dict[str, Any]] = []
        self.feature_gain: Dict[int, float] = {}
        if model_dict:
            self.load_dict(model_dict)

    def export_dict(self) -> Dict[str, Any]:
        return {
            "beta_mkt": float(self.beta_mkt),
            "learning_rate": float(self.learning_rate),
            "trees": self.trees,
        }

    def load_dict(self, d: Dict[str, Any]) -> None:
        self.beta_mkt = float(d.get("beta_mkt", 0.0))
        self.learning_rate = float(d.get("learning_rate", 0.05))
        self.trees = list(d.get("trees") or [])

    @staticmethod
    def _predict_tree_batch(tree: Dict[str, Any], x: np.ndarray) -> np.ndarray:
        out = np.empty(x.shape[0], dtype=np.float64)
        mask = np.ones(x.shape[0], dtype=bool)
        FastPlackettLuceGBDT._eval_node_mask(tree, x, mask, out)
        return out

    @staticmethod
    def _eval_node_mask(node: Dict[str, Any], x: np.ndarray, idx_mask: np.ndarray, out: np.ndarray) -> None:
        if "leaf" in node:
            out[idx_mask] = node["leaf"]
            return
        col = x[:, node["feat"]]
        left_m = idx_mask & (col <= node["thresh"])
        right_m = idx_mask & (~(col <= node["thresh"]))
        if np.any(left_m):
            FastPlackettLuceGBDT._eval_node_mask(node["left"], x, left_m, out)
        if np.any(right_m):
            FastPlackettLuceGBDT._eval_node_mask(node["right"], x, right_m, out)

    def predict_residual(self, x: np.ndarray) -> np.ndarray:
        if not self.trees:
            return np.zeros(x.shape[0], dtype=np.float64)
        res = np.zeros(x.shape[0], dtype=np.float64)
        lr = self.learning_rate
        for tr in self.trees:
            res += lr * self._predict_tree_batch(tr, x)
        return res

    def _fit_tree_binned(
        self,
        xb_node: np.ndarray,
        g_node: np.ndarray,
        h_node: np.ndarray,
        feat_edges: List[np.ndarray],
        feat_subset: np.ndarray,
        depth: int,
        max_depth: int,
        min_child_hess: float,
        l2_reg: float,
    ) -> Dict[str, Any]:
        sum_g = float(np.sum(g_node))
        sum_h = float(np.sum(h_node))
        leaf_val = -sum_g / (sum_h + l2_reg)
        if depth >= max_depth or xb_node.shape[0] < 24 or sum_h < 2.0 * min_child_hess:
            return {"leaf": round(leaf_val, 6)}

        parent_score = (sum_g * sum_g) / (sum_h + l2_reg)
        best_gain = 1e-4
        best_local_f = -1
        best_bin = -1

        for lf in feat_subset:
            edges = feat_edges[lf]
            n_bins = len(edges) + 1
            if n_bins <= 1:
                continue
            bins = xb_node[:, lf]
            hg = np.bincount(bins, weights=g_node, minlength=n_bins)
            hh = np.bincount(bins, weights=h_node, minlength=n_bins)
            gl = np.cumsum(hg[:-1])
            hl = np.cumsum(hh[:-1])
            gr = sum_g - gl
            hr = sum_h - hl
            valid = (hl >= min_child_hess) & (hr >= min_child_hess)
            if not np.any(valid):
                continue
            gains = (gl * gl) / (hl + l2_reg) + (gr * gr) / (hr + l2_reg) - parent_score
            gains = np.where(valid, gains, -1.0)
            b_idx = int(np.argmax(gains))
            b_gain = float(gains[b_idx])
            if b_gain > best_gain:
                best_gain = b_gain
                best_local_f = int(lf)
                best_bin = b_idx

        if best_local_f < 0:
            return {"leaf": round(leaf_val, 6)}

        orig_feat = int(self._cand_feats[best_local_f])
        thresh = float(feat_edges[best_local_f][best_bin])
        self.feature_gain[orig_feat] = self.feature_gain.get(orig_feat, 0.0) + best_gain

        left_m = xb_node[:, best_local_f] <= best_bin
        right_m = ~left_m
        return {
            "feat": orig_feat,
            "thresh": round(thresh, 6),
            "left": self._fit_tree_binned(
                xb_node[left_m], g_node[left_m], h_node[left_m],
                feat_edges, feat_subset, depth + 1, max_depth, min_child_hess, l2_reg,
            ),
            "right": self._fit_tree_binned(
                xb_node[right_m], g_node[right_m], h_node[right_m],
                feat_edges, feat_subset, depth + 1, max_depth, min_child_hess, l2_reg,
            ),
        }

    def fit(
        self,
        train_races: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        val_races: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
        n_trees: int = 120,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        l2_reg: float = 55.0,
        min_child_hess: float = 20.0,
        subsample: float = 0.80,
        colsample: float = 0.75,
        max_bins: int = 24,
        beta_mkt: float = 0.0,
        top_k: int = 3,
        early_stop_rounds: int = 18,
        seed: int = 42,
    ) -> Dict[str, Any]:
        rng = np.random.default_rng(seed)
        self.beta_mkt = float(beta_mkt)
        self.learning_rate = float(learning_rate)
        self.trees = []
        self.feature_gain = {}

        if not train_races:
            return {"best_trees": 0, "train_win_ll": 0.0, "val_win_ll": 0.0}

        n_feats = train_races[0][0].shape[1]
        if n_feats == NUM_V4_FEATURES:
            cand_feats = list(V4_GBDT_FEATURE_INDICES)
        elif n_feats == NUM_V3_FEATURES:
            cand_feats = [i for i in range(NUM_V3_FEATURES) if i not in GBDT_MASKED_INDICES]
        else:
            cand_feats = list(range(n_feats))

        X_full = np.vstack([r[0] for r in train_races])
        active_feats: List[int] = []
        feat_edges: List[np.ndarray] = []
        xb_cols: List[np.ndarray] = []
        qs = np.linspace(1.0 / max_bins, 1.0 - 1.0 / max_bins, max_bins - 1)
        for f in cand_feats:
            col = X_full[:, f]
            if float(np.ptp(col)) < 1e-4:
                continue
            edges = np.unique(np.quantile(col, qs))
            if edges.size == 0:
                continue
            active_feats.append(f)
            feat_edges.append(edges)
            xb_cols.append(np.digitize(col, edges, right=True).astype(np.uint8))

        self._cand_feats = active_feats
        n_active = len(active_feats)
        if n_active == 0:
            return {"best_trees": 0, "train_win_ll": 0.0, "val_win_ll": 0.0}

        xb_all = np.column_stack(xb_cols)
        race_slices: List[Tuple[int, int]] = []
        cursor = 0
        for r in train_races:
            nr = r[0].shape[0]
            race_slices.append((cursor, cursor + nr))
            cursor += nr

        n_total_rows = cursor
        train_scores = [self.beta_mkt * r[1].copy() for r in train_races]
        val_scores = [self.beta_mkt * r[1].copy() for r in (val_races or [])]
        X_val_all = np.vstack([r[0] for r in val_races]) if val_races else None
        val_slices: List[Tuple[int, int]] = []
        if val_races:
            vc = 0
            for r in val_races:
                nr = r[0].shape[0]
                val_slices.append((vc, vc + nr))
                vc += nr

        def eval_win_ll(races_list, scores_list) -> float:
            if not races_list:
                return 0.0
            tot = 0.0
            for idx_r, (_, _, ord_idx) in enumerate(races_list):
                p = _softmax_1d(scores_list[idx_r])
                tot += -math.log(max(1e-8, float(p[int(ord_idx[0])])))
            return tot / len(races_list)

        best_val_ll = eval_win_ll(val_races, val_scores) if val_races else float("inf")
        best_n_trees = 0
        n_col_pick = max(1, int(round(n_active * colsample)))
        all_feat_idx = np.arange(n_active)

        for t_idx in range(n_trees):
            g_all = np.zeros(n_total_rows, dtype=np.float64)
            h_all = np.zeros(n_total_rows, dtype=np.float64)
            row_mask = np.zeros(n_total_rows, dtype=bool)
            for idx_r, (_, _, ord_idx) in enumerate(train_races):
                if subsample < 1.0 and rng.random() > subsample:
                    continue
                s0, s1 = race_slices[idx_r]
                _, g_r, h_r = _pl_top_k_grad_hess(train_scores[idx_r], ord_idx, top_k=top_k)
                g_all[s0:s1] = g_r
                h_all[s0:s1] = h_r
                row_mask[s0:s1] = True

            if not np.any(row_mask):
                continue
            feat_sub = rng.choice(all_feat_idx, size=n_col_pick, replace=False) if n_col_pick < n_active else all_feat_idx
            tree = self._fit_tree_binned(
                xb_all[row_mask], g_all[row_mask], h_all[row_mask],
                feat_edges, feat_sub, 0, max_depth, min_child_hess, l2_reg,
            )
            self.trees.append(tree)

            tr_upd = learning_rate * self._predict_tree_batch(tree, X_full)
            for idx_r, (s0, s1) in enumerate(race_slices):
                train_scores[idx_r] += tr_upd[s0:s1]

            if val_races and X_val_all is not None:
                va_upd = learning_rate * self._predict_tree_batch(tree, X_val_all)
                for idx_r, (s0, s1) in enumerate(val_slices):
                    val_scores[idx_r] += va_upd[s0:s1]
                v_ll = eval_win_ll(val_races, val_scores)
                if v_ll < best_val_ll - 1e-5:
                    best_val_ll = v_ll
                    best_n_trees = t_idx + 1
                elif (t_idx + 1) - best_n_trees >= early_stop_rounds:
                    break

        if val_races and 0 < best_n_trees < len(self.trees):
            self.trees = self.trees[:best_n_trees]
        elif val_races and best_n_trees == 0:
            self.trees = []

        return {
            "best_trees": len(self.trees),
            "train_win_ll": round(eval_win_ll(train_races, train_scores), 5) if not val_races else round(
                eval_win_ll(train_races, [self.beta_mkt * r[1] + self.predict_residual(r[0]) for r in train_races]), 5
            ),
            "val_win_ll": round(best_val_ll, 5) if val_races else 0.0,
        }


class PlackettLuceLinearModel:
    """Classic Bill Benter Stage-1 Ridge Plackett-Luce Logit Model."""

    def __init__(self, feature_indices: Optional[Tuple[int, ...]] = None) -> None:
        self.feature_indices: Tuple[int, ...] = feature_indices or V4_GBDT_FEATURE_INDICES
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.active_mask: Optional[np.ndarray] = None
        self.w: Optional[np.ndarray] = None
        self.l2: float = 150.0

    def _transform(self, X: np.ndarray) -> np.ndarray:
        Xs = X[:, self.feature_indices].astype(np.float64)
        out = np.zeros_like(Xs)
        am = self.active_mask
        out[:, am] = np.clip((Xs[:, am] - self.mean[am]) / self.std[am], -6.0, 6.0)
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            return np.zeros(X.shape[0], dtype=np.float64)
        raw = self._transform(X) @ self.w
        return raw - float(np.mean(raw))

    def fit(
        self,
        train_races: List[Tuple[np.ndarray, np.ndarray]],
        l2: float = 150.0,
        top_k: int = 3,
        max_iter: int = 25,
    ) -> float:
        self.l2 = float(l2)
        X_raw = np.vstack([r[0][:, self.feature_indices] for r in train_races]).astype(np.float64)
        self.mean = np.mean(X_raw, axis=0)
        raw_std = np.std(X_raw, axis=0)
        self.active_mask = raw_std >= 1e-4
        self.std = np.where(self.active_mask, raw_std, 1.0)

        p_dim = len(self.feature_indices)
        tr_proc = [(self._transform(X), ord_idx) for X, ord_idx in train_races]
        w = np.zeros(p_dim, dtype=np.float64)

        def loss_grad_hess(w_vec: np.ndarray):
            loss = 0.5 * self.l2 * float(np.dot(w_vec, w_vec))
            g = self.l2 * w_vec.copy()
            H = (self.l2 + 1e-6) * np.eye(p_dim, dtype=np.float64)
            for Xr, ord_idx in tr_proc:
                s = Xr @ w_vec
                k_lim = min(top_k, max(1, Xr.shape[0] - 1))
                for k in range(k_lim):
                    rem = ord_idx[k:]
                    step_w = 1.0 if k == 0 else (0.45 if k == 1 else 0.25)
                    X_rem = Xr[rem]
                    s_rem = s[rem]
                    ms = float(np.max(s_rem))
                    ex = np.exp(np.clip(s_rem - ms, -35.0, 35.0))
                    sum_e = float(np.sum(ex))
                    probs = ex / max(1e-12, sum_e)
                    loss += step_w * (-(float(s_rem[0]) - (ms + math.log(max(1e-12, sum_e)))))
                    xp = X_rem.T @ probs
                    g += step_w * (xp - X_rem[0])
                    H += step_w * ((X_rem * probs[:, None]).T @ X_rem - np.outer(xp, xp))
            return loss, g, H

        prev_loss, g, H = loss_grad_hess(w)
        for _ in range(max_iter):
            if float(np.linalg.norm(g)) < 1e-4:
                break
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                step = np.linalg.solve(H + 1.0 * np.eye(p_dim), g)
            dir_deriv = float(np.dot(g, step))
            if dir_deriv <= 1e-10:
                break
            step_size = 1.0
            accepted = False
            while step_size >= 1e-3:
                w_cand = w - step_size * step
                l_cand, g_cand, H_cand = loss_grad_hess(w_cand)
                if math.isfinite(l_cand) and l_cand <= prev_loss - 1e-4 * step_size * dir_deriv:
                    w, prev_loss, g, H = w_cand, l_cand, g_cand, H_cand
                    accepted = True
                    break
                step_size *= 0.5
            if not accepted or abs(step_size * dir_deriv) < 1e-6:
                break

        self.w = w
        return prev_loss

    def eval_win_ll(self, races: List[Tuple[np.ndarray, np.ndarray]]) -> float:
        if not races:
            return 0.0
        tot = 0.0
        for Xr, ord_idx in races:
            p = _softmax_1d(self.predict(Xr))
            tot += -math.log(max(1e-8, float(p[int(ord_idx[0])])))
        return tot / len(races)

    def top_features(self, names: List[str], top_n: int = 15) -> List[Tuple[str, float]]:
        if self.w is None:
            return []
        pairs = [(names[self.feature_indices[i]], round(float(self.w[i]), 4)) for i in range(len(self.w))]
        pairs.sort(key=lambda x: abs(x[1]), reverse=True)
        return pairs[:top_n]


class DirectMarketResidualLinear:
    """
    Exact Convex Win-NLL (top_k=1) Newton-Raphson Market-Residual Model trained directly
    on the entire training fold (1,340-2,210 races) with ZERO Stage-2 degrees of freedom!

    Design vector per runner:
      0: mlp_c        (prior=1.0, lam_mkt=25.0)
      1: ind_fav      (win_odds < 2.2, race-centered, prior=0.0, lam_flb=25.0)
      2: ind_mid      (3.5 <= win_odds <= 7.5, race-centered, prior=0.0, lam_flb=25.0)
      3: ind_long     (win_odds > 18.0, race-centered, prior=0.0, lam_flb=25.0)
      4..: standardized X[:, feature_indices] (prior=0.0, lam_w tuned on Val-ES)
    """

    def __init__(self, feature_indices: Optional[Tuple[int, ...]] = None) -> None:
        self.feature_indices: Tuple[int, ...] = feature_indices or V4_GBDT_FEATURE_INDICES
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.active_mask: Optional[np.ndarray] = None
        self.w: Optional[np.ndarray] = None
        self.lam_w: float = 1500.0

    def _build_design(self, X: np.ndarray, mlp: np.ndarray, win_odds: np.ndarray) -> np.ndarray:
        mlp_c = mlp - float(np.mean(mlp))
        od = np.asarray(win_odds, dtype=np.float64)
        fav = (od < 2.2).astype(np.float64); fav -= float(np.mean(fav))
        mid = ((od >= 3.5) & (od <= 7.5)).astype(np.float64); mid -= float(np.mean(mid))
        lng = (od > 18.0).astype(np.float64); lng -= float(np.mean(lng))
        Xs = X[:, self.feature_indices].astype(np.float64)
        Z_f = np.zeros_like(Xs)
        am = self.active_mask
        Z_f[:, am] = np.clip((Xs[:, am] - self.mean[am]) / self.std[am], -6.0, 6.0)
        return np.column_stack([mlp_c, fav, mid, lng, Z_f])

    def predict_logits(self, X: np.ndarray, mlp: np.ndarray, win_odds: np.ndarray) -> np.ndarray:
        if self.w is None:
            return mlp - float(np.mean(mlp))
        D = self._build_design(X, mlp, win_odds)
        u = D @ self.w
        return u - float(np.mean(u))

    def predict_residual(self, X: np.ndarray, mlp: np.ndarray, win_odds: np.ndarray) -> np.ndarray:
        u = self.predict_logits(X, mlp, win_odds)
        mlp_c = mlp - float(np.mean(mlp))
        r = u - mlp_c
        return r - float(np.mean(r))

    def fit(
        self,
        train_items: List[Dict[str, Any]],
        lam_w: float = 1500.0,
        lam_mkt: float = 25.0,
        lam_flb: float = 25.0,
        max_iter: int = 25,
    ) -> float:
        self.lam_w = float(lam_w)
        X_raw = np.vstack([it["X"][:, self.feature_indices] for it in train_items]).astype(np.float64)
        self.mean = np.mean(X_raw, axis=0)
        raw_std = np.std(X_raw, axis=0)
        self.active_mask = raw_std >= 1e-4
        self.std = np.where(self.active_mask, raw_std, 1.0)

        p_dim = 4 + len(self.feature_indices)
        prior = np.zeros(p_dim, dtype=np.float64)
        prior[0] = 1.0
        lams = np.full(p_dim, self.lam_w, dtype=np.float64)
        lams[0] = float(lam_mkt)
        lams[1:4] = float(lam_flb)

        tr_proc = [
            (self._build_design(it["X"], it["mkt_log_probs"], it["win_odds"]), int(it["ord_idx"][0]))
            for it in train_items
        ]
        w = prior.copy()

        def loss_grad_hess(w_vec: np.ndarray):
            diff = w_vec - prior
            loss = 0.5 * float(np.sum(lams * diff * diff))
            g = lams * diff
            H = np.diag(lams + 1e-6)
            for D, w_idx in tr_proc:
                u = D @ w_vec
                mu = float(np.max(u))
                ex = np.exp(np.clip(u - mu, -35.0, 35.0))
                se = float(np.sum(ex))
                p = ex / max(1e-12, se)
                loss += -(float(u[w_idx]) - (mu + math.log(max(1e-12, se))))
                dp = D.T @ p
                g += dp - D[w_idx]
                H += (D * p[:, None]).T @ D - np.outer(dp, dp)
            return loss, g, H

        prev_loss, g, H = loss_grad_hess(w)
        for _ in range(max_iter):
            if float(np.linalg.norm(g)) < 1e-4:
                break
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                step = np.linalg.solve(H + 1.0 * np.eye(p_dim), g)
            dir_deriv = float(np.dot(g, step))
            if dir_deriv <= 1e-10:
                break
            step_size = 1.0
            accepted = False
            while step_size >= 1e-3:
                w_cand = w - step_size * step
                l_cand, g_cand, H_cand = loss_grad_hess(w_cand)
                if math.isfinite(l_cand) and l_cand <= prev_loss - 1e-4 * step_size * dir_deriv:
                    w, prev_loss, g, H = w_cand, l_cand, g_cand, H_cand
                    accepted = True
                    break
                step_size *= 0.5
            if not accepted or abs(step_size * dir_deriv) < 1e-6:
                break

        self.w = w
        return prev_loss

    def eval_win_ll(self, items: List[Dict[str, Any]]) -> float:
        if not items:
            return 0.0
        tot = 0.0
        for it in items:
            u = self.predict_logits(it["X"], it["mkt_log_probs"], it["win_odds"])
            p = _softmax_1d(u)
            tot += -math.log(max(1e-8, float(p[int(it["ord_idx"][0])])))
        return tot / len(items)

    def named_weights(self, names: List[str]) -> Dict[str, float]:
        if self.w is None:
            return {}
        out: Dict[str, float] = {
            "mkt_log_prob": float(self.w[0]),
            "ind_fav_<2.2": float(self.w[1]),
            "ind_mid_3.5_7.5": float(self.w[2]),
            "ind_long_>18": float(self.w[3]),
        }
        for i, fi in enumerate(self.feature_indices):
            out[names[fi]] = float(self.w[4 + i])
        return out


STAGE2_COL_NAMES: Tuple[str, ...] = (
    "mlp_c", "flb_mid_c", "flb_long_c", "f_fund_lin_c", "f_fund_gbdt_c", "r_direct_lin_c", "r_gbdt_c",
)


def build_stage2_design_matrix(
    mlp: np.ndarray,
    win_odds: np.ndarray,
    f_lin: np.ndarray,
    f_gbdt: np.ndarray,
    r_direct_lin: np.ndarray,
    r_gbdt: np.ndarray,
) -> np.ndarray:
    """Zero-centered 7-column V4.1 Stage-2 matrix (NO SetAttention)."""
    mlp_c = mlp - float(np.mean(mlp))
    od = np.asarray(win_odds, dtype=np.float64)
    flb_mid = ((od >= 3.5) & (od <= 7.5)).astype(np.float64)
    flb_mid_c = flb_mid - float(np.mean(flb_mid))
    flb_lng = (od > 18.0).astype(np.float64)
    flb_lng_c = flb_lng - float(np.mean(flb_lng))
    cols = [
        mlp_c,
        flb_mid_c,
        flb_lng_c,
        f_lin - float(np.mean(f_lin)),
        f_gbdt - float(np.mean(f_gbdt)),
        r_direct_lin - float(np.mean(r_direct_lin)),
        r_gbdt - float(np.mean(r_gbdt)),
    ]
    return np.column_stack(cols)


def _fit_stage2_newton(
    blocks: List[Tuple[np.ndarray, int]],
    lam: float,
    prior: np.ndarray,
    active_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    d = len(prior)
    if active_mask is None:
        active_mask = np.ones(d, dtype=bool)
    w = prior.copy()
    w[~active_mask] = 0.0
    reg_mat = np.diag(np.where(active_mask, lam, 1e6))

    for _ in range(25):
        g = lam * (w - prior)
        g[~active_mask] = 0.0
        H = reg_mat.copy()
        for Z, w_idx in blocks:
            u = Z @ w
            mu = float(np.max(u))
            ex = np.exp(np.clip(u - mu, -35.0, 35.0))
            p = ex / max(1e-12, float(np.sum(ex)))
            zp = Z.T @ p
            g += zp - Z[w_idx]
            H += (Z * p[:, None]).T @ Z - np.outer(zp, zp)
        g[~active_mask] = 0.0
        try:
            step = np.linalg.solve(H + 1e-6 * np.eye(d), g)
        except np.linalg.LinAlgError:
            break
        step[~active_mask] = 0.0
        w = w - 0.85 * step
        if float(np.linalg.norm(step)) < 1e-6:
            break
    w[~active_mask] = 0.0
    return w


def fit_stage2_convex(
    cal_blocks: List[Tuple[np.ndarray, int]],
    lam_grid: Tuple[float, ...] = (15.0, 40.0, 100.0, 250.0, 600.0),
    active_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, float]:
    """
    Stabilized Ridge Stage-2 Combiner minimizing Win NLL (top_k=1)
    with L2 prior centered at `[1.0, 0.0, ...]` and strong ridge grid (15..600).
    """
    d = cal_blocks[0][0].shape[1] if cal_blocks else len(STAGE2_COL_NAMES)
    prior = np.zeros(d, dtype=np.float64)
    prior[0] = 1.0
    n = len(cal_blocks)
    if n < 20:
        return prior, lam_grid[-1], 0.0

    if active_mask is None:
        all_z = np.vstack([z for z, _ in cal_blocks])
        active_mask = np.array([bool(np.ptp(all_z[:, j]) > 1e-5) for j in range(d)], dtype=bool)
        active_mask[0] = True

    folds = np.array_split(np.arange(n), 3)
    best_lam = lam_grid[-1]
    best_cv = float("inf")
    for lam in lam_grid:
        tot_ll = 0.0
        tot_cnt = 0
        for f_i in range(3):
            val_idx = set(folds[f_i].tolist())
            tr_b = [cal_blocks[i] for i in range(n) if i not in val_idx]
            va_b = [cal_blocks[i] for i in folds[f_i]]
            if not tr_b or not va_b:
                continue
            w_f = _fit_stage2_newton(tr_b, lam, prior, active_mask=active_mask)
            for Z, w_idx in va_b:
                p = _softmax_1d(Z @ w_f)
                tot_ll += -math.log(max(1e-8, float(p[w_idx])))
                tot_cnt += 1
        avg_ll = tot_ll / max(1, tot_cnt)
        if avg_ll < best_cv:
            best_cv = avg_ll
            best_lam = lam

    w_full = _fit_stage2_newton(cal_blocks, best_lam, prior, active_mask=active_mask)
    return w_full, best_lam, best_cv
