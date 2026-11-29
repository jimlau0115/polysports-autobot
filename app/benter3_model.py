"""
HKJC Quant 3.1 Core Model Architecture (Gu-Benter 3.1):
1. Two-Stage Listwise Plackett-Luce GBDT (Pure Fundamental Tree Booster + Market Meta-Layer)
2. Permutation-Equivariant Multi-Head Set Attention with Exact Analytical Backpropagation
3. Multi-Dimensional 4D Dynamic Bayesian State-Space Rating (mu_base, beta_dist, delta_hv, delta_awt, sigma)
   + Empirical Bayes Trainer×Jockey Synergy + Track×Distance×Class Par Sectionals & First-400m Early Speed
4. Common Pace-Factor Correlated + Antithetic 20,000-Trial Vectorized Monte Carlo Exotic Pricer
   (PLA / QIN / QPL / FCT / TRI / 3T)
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# Exact ordered feature list fed into Listwise Plackett-Luce GBDT (zero future leakage)
V3_FEATURE_NAMES: List[str] = [
    "mkt_log_prob",          # Masked (0.0) in Pure Stage-1 Fundamental GBDT
    "mkt_prob",              # Masked (0.0) in Pure Stage-1 Fundamental GBDT
    "bayes_mu",              # 4D State-Space projected skill mean μ_i(dist, venue, surface)
    "bayes_sigma",           # Dynamic Bayesian epistemic uncertainty σ_i
    "form_score",            # Recency-weighted last6run form
    "last400_par_edge",      # Pace-adjusted historical last-400m split vs Track×Dist×Class Par (+ = faster kick)
    "ground_loss_edge",      # Past wide-trip / ground-loss recovery metric
    "trial_edge",            # Live Barrier Trial & Trackwork fitness score (from HKJC BTResult/TrackWork)
    "odds_velocity",         # Multi-pool T-30m -> Gate late-steam velocity
    "cross_pool_ratio",      # Smart-money ratio (QIN+PLA implied vs WIN implied)
    "tj_eb_synergy",         # Multi-season Empirical Bayes Trainer × Jockey excess top-3 alpha
    "weight_diff_z",         # Carried weight vs field mean (standardized)
    "rating_z",              # Official Horse Rating vs field mean (standardized)
    "rating_delta",          # Official Rating drop/rise since prior run
    "draw_norm",             # Normalized barrier draw in [-1, 1]
    "dist_m_norm",           # Race distance normalized (dist - 1400) / 400
    "is_hv",                 # 1.0 if Happy Valley else 0.0
    "is_awt",                # 1.0 if All-Weather Dirt else 0.0
    "is_narrow_course",      # 1.0 if C / C+3 course else 0.0
    "gate_speed_z",          # Continuous early first-400m speed + style z-score
    "censored_boost",        # Official Stewards' Report censored excuse rebound boost
    "days_since_norm",       # Normalized days since last start
    "intraday_draw_proj",    # Today's learned intraday draw bias × draw_norm
    "intraday_pace_proj",    # Today's learned intraday pace bias × closing tendency
    "set_attn_score",        # Permutation-Equivariant Set Attention tactical score
    "early_congestion",      # Set Attention peer early-speed collision density at runner's draw
    "starts_count_log",      # log1p(known historical starts)
    "is_low_sample_newcomer",# 1.0 if < 2 prior official starts
    "first400_par_edge",     # Continuous historical 1st-400m early speed vs Track×Dist×Class Par
    "bayes_dist_slope",      # Learned horse distance preference β_dist,i × dist_norm
]

NUM_V3_FEATURES = len(V3_FEATURE_NAMES)


def _softmax_1d(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    e = np.exp(np.clip(x - m, -40.0, 40.0))
    s = float(np.sum(e))
    return e / max(1e-12, s)


def make_par_key(venue: str, surface: str, distance_m: int, race_class: str = "") -> str:
    surf_tag = "AWT" if "全天候" in (surface or "") else "TURF"
    cls_tag = "HI" if any(k in (race_class or "") for k in ("一", "二", "級")) else ("LOW" if "五" in (race_class or "") else "MID")
    return f"{venue}|{surf_tag}|{int(distance_m)}|{cls_tag}"


def lookup_sectional_par(
    pars: Dict[str, Dict[str, float]],
    venue: str,
    surface: str,
    distance_m: int,
    race_class: str = "",
) -> Dict[str, float]:
    surf_tag = "AWT" if "全天候" in (surface or "") else "TURF"
    for k in (
        make_par_key(venue, surface, distance_m, race_class),
        f"{venue}|{surf_tag}|{int(distance_m)}|MID",
        f"{venue}|{surf_tag}|{int(distance_m)}",
        f"ANY|{surf_tag}|{int(distance_m)}",
    ):
        if k in pars:
            return pars[k]
    return {"early400_par": 24.0, "last400_par": 23.4, "pace_slope": 0.35}


# ---------------------------------------------------------------------------
# 1. 4D Dynamic Bayesian State-Space Rating + Empirical Bayes Trainer × Jockey
# ---------------------------------------------------------------------------
class DynamicBayesianStateTracker:
    """
    Maintains chronological 4D Kalman/Glicko horse ability posteriors:
      mu_i(race) = mu_base + beta_dist * dist_norm + delta_hv * is_hv + delta_awt * is_awt
    plus epistemic uncertainty sigma_i, Track×Dist×Class sectional par edges (1st 400m & pace-adjusted last 400m),
    and Empirical Bayes shrunk Trainer × Jockey excess Top-3 / Win partnership Alpha.
    """

    def __init__(self, prior_state: Optional[Dict[str, Any]] = None) -> None:
        self.horses: Dict[str, Dict[str, Any]] = {}
        self.tj_stats: Dict[str, Dict[str, float]] = {}
        self.horse_sectionals: Dict[str, List[Dict[str, float]]] = {}
        self.sectional_pars: Dict[str, Dict[str, float]] = {}
        if prior_state:
            self.load_dict(prior_state)

    def clone(self) -> "DynamicBayesianStateTracker":
        cloned = DynamicBayesianStateTracker()
        cloned.horses = {k: dict(v) for k, v in self.horses.items()}
        cloned.tj_stats = {k: dict(v) for k, v in self.tj_stats.items()}
        cloned.horse_sectionals = {k: [dict(x) for x in v] for k, v in self.horse_sectionals.items()}
        cloned.sectional_pars = {k: dict(v) for k, v in self.sectional_pars.items()}
        return cloned

    def export_dict(self) -> Dict[str, Any]:
        return {
            "horses": self.horses,
            "tj_stats": self.tj_stats,
            "horse_sectionals": self.horse_sectionals,
            "sectional_pars": self.sectional_pars,
        }

    def load_dict(self, data: Dict[str, Any]) -> None:
        self.horses = {str(k): dict(v) for k, v in (data.get("horses") or {}).items()}
        self.tj_stats = {str(k): dict(v) for k, v in (data.get("tj_stats") or {}).items()}
        self.horse_sectionals = {
            str(k): [dict(x) for x in v] for k, v in (data.get("horse_sectionals") or {}).items()
        }
        self.sectional_pars = {
            str(k): dict(v) for k, v in (data.get("sectional_pars") or {}).items()
        }

    def predict_prior(
        self,
        horse_code: str,
        trainer: str,
        jockey: str,
        distance_m: int,
        surface: str,
        rating: float,
        mean_field_rating: float,
        days_since_last: int,
        recent_positions: List[int],
        venue_code: str = "ST",
        trial_boost: float = 0.0,
    ) -> Dict[str, float]:
        dist_norm = (float(distance_m) - 1400.0) / 400.0
        is_hv = 1.0 if venue_code == "HV" else 0.0
        is_awt = 1.0 if "全天候" in (surface or "") else 0.0

        h_rec = self.horses.get(horse_code) if horse_code else None
        if h_rec:
            mu_base = float(h_rec.get("mu_base", h_rec.get("mu", 0.0)))
            beta_dist = float(h_rec.get("beta_dist", 0.0))
            delta_hv = float(h_rec.get("delta_hv", 0.0))
            delta_awt = float(h_rec.get("delta_awt", 0.0))
            sigma = float(h_rec.get("sigma", 0.95))

            d_gap = max(0, days_since_last)
            decay = math.exp(-0.0020 * max(0, d_gap - 21))
            mu_proj = (mu_base + beta_dist * dist_norm + delta_hv * is_hv + delta_awt * is_awt) * decay
            dist_term = beta_dist * dist_norm * decay

            var = sigma * sigma + 0.0018 * d_gap
            last_dist = int(h_rec.get("last_dist", distance_m) or distance_m)
            last_surf = str(h_rec.get("last_surface", surface) or surface)
            last_tr = str(h_rec.get("last_trainer", trainer) or trainer)
            last_rt = float(h_rec.get("last_rating", rating) or rating)
            if abs(distance_m - last_dist) >= 400:
                var += 0.040
            if is_awt != (1.0 if "全天候" in last_surf else 0.0):
                var += 0.075
            if trainer and last_tr and trainer != last_tr:
                var += 0.040
            if abs(rating - last_rt) >= 5.0:
                var += 0.025
            sigma_prior = min(1.32, max(0.28, math.sqrt(var)))
            starts_known = int(h_rec.get("starts", len(recent_positions)))
        else:
            dist_term = 0.0
            if recent_positions:
                w = [0.76 ** i for i in range(len(recent_positions))]
                pos_s = sum(wi * ((7.2 - p) / 11.0) for wi, p in zip(w, recent_positions)) / max(1e-6, sum(w))
                mu_proj = pos_s * 0.52 + (rating - mean_field_rating) * 0.015
                sigma_prior = min(1.28, max(0.55, 1.15 - 0.09 * min(6, len(recent_positions))))
            else:
                mu_proj = (rating - mean_field_rating) * 0.012 + trial_boost * 0.35
                sigma_prior = 1.25 - (0.08 if abs(trial_boost) > 0.05 else 0.0)
            starts_known = len(recent_positions)

        # Empirical Bayes Trainer × Jockey Partnership Alpha
        tj_key = f"{trainer}|{jockey}"
        tj_rec = self.tj_stats.get(tj_key)
        if tj_rec and tj_rec.get("starts", 0) >= 1:
            n_st = float(tj_rec["starts"])
            ex_w = float(tj_rec.get("wins", 0.0)) - float(tj_rec.get("exp_wins", 0.0))
            ex_t3 = float(tj_rec.get("top3", 0.0)) - float(tj_rec.get("exp_top3", 0.0))
            tj_alpha = (ex_w * 1.4 + ex_t3 * 0.7) / (n_st + 15.0)
            tj_alpha = max(-0.22, min(0.28, tj_alpha))
        else:
            tj_alpha = 0.0

        # Track×Dist×Class Par-Adjusted Sectional Speed & Continuous Early 1st-400m Speed
        sec_hist = self.horse_sectionals.get(horse_code) or []
        if sec_hist:
            w_s = [0.75 ** i for i in range(len(sec_hist))]
            ws_sum = max(1e-6, sum(w_s))
            l400_edge = sum(ws * float(s.get("par_diff", 0.0)) for ws, s in zip(w_s, sec_hist)) / ws_sum
            f400_edge = sum(ws * float(s.get("first400_diff", 0.0)) for ws, s in zip(w_s, sec_hist)) / ws_sum
            g_loss = sum(ws * float(s.get("ground_loss", 0.0)) for ws, s in zip(w_s, sec_hist)) / ws_sum
        else:
            l400_edge = 0.0
            f400_edge = 0.0
            g_loss = 0.0

        return {
            "bayes_mu": round(max(-2.5, min(2.5, mu_proj)), 4),
            "bayes_dist_slope": round(max(-1.0, min(1.0, dist_term)), 4),
            "bayes_sigma": round(sigma_prior, 4),
            "tj_eb_synergy": round(tj_alpha, 4),
            "last400_par_edge": round(max(-0.90, min(0.90, l400_edge)), 4),
            "first400_par_edge": round(max(-0.90, min(0.90, f400_edge)), 4),
            "ground_loss_edge": round(max(-0.50, min(0.85, g_loss)), 4),
            "starts_known": starts_known,
        }

    def update_race(
        self,
        race_meta: Dict[str, Any],
        runners_outcomes: List[Dict[str, Any]],
    ) -> None:
        if not runners_outcomes:
            return
        dist_m = int(race_meta.get("distance_m", 1200) or 1200)
        venue_code = str(race_meta.get("venue_code") or race_meta.get("venue") or "ST")
        surface = str(race_meta.get("surface", "草地") or "草地")
        race_date = str(race_meta.get("date", "") or "")
        n_field = max(2, len(runners_outcomes))

        dist_norm = (float(dist_m) - 1400.0) / 400.0
        is_hv = 1.0 if venue_code == "HV" else 0.0
        is_awt = 1.0 if "全天候" in surface else 0.0

        pre_mus = []
        for o in runners_outcomes:
            rec = self.horses.get(str(o.get("horse_code", ""))) or {}
            m_b = float(rec.get("mu_base", rec.get("mu", 0.0)))
            b_d = float(rec.get("beta_dist", 0.0))
            d_h = float(rec.get("delta_hv", 0.0))
            d_a = float(rec.get("delta_awt", 0.0))
            pre_mus.append(m_b + b_d * dist_norm + d_h * is_hv + d_a * is_awt)
        field_mean_mu = sum(pre_mus) / max(1, len(pre_mus))

        for o in runners_outcomes:
            pos = int(o.get("finish_pos", 99) or 99)
            if pos > n_field + 2:
                continue
            h_code = str(o.get("horse_code") or "").strip()
            trainer = str(o.get("trainer") or "").strip()
            jockey = str(o.get("jockey") or "").strip()
            mkt_p = float(o.get("mkt_win_prob") or (1.0 / n_field))
            beaten_l = float(o.get("beaten_lengths") or max(0.0, (pos - 1) * 1.1))
            cen_b = float(o.get("censored_boost") or 0.0)
            par_diff = o.get("par_last400_diff")
            f400_diff = o.get("first400_par_diff")
            g_loss = float(o.get("ground_loss_score") or 0.0)

            if trainer and jockey:
                tj_key = f"{trainer}|{jockey}"
                rec = self.tj_stats.setdefault(
                    tj_key, {"starts": 0.0, "wins": 0.0, "top3": 0.0, "exp_wins": 0.0, "exp_top3": 0.0}
                )
                rec["starts"] += 1.0
                rec["wins"] += 1.0 if pos == 1 else 0.0
                rec["top3"] += 1.0 if pos <= 3 else 0.0
                rec["exp_wins"] += mkt_p
                rec["exp_top3"] += min(0.90, mkt_p * (2.6 if n_field >= 7 else 1.8))

            if not h_code:
                continue

            rank_score = ((n_field + 1.0) / 2.0 - pos) / max(2.0, n_field / 2.0)
            margin_score = max(-1.5, min(1.0, (3.2 - beaten_l) / 4.2))
            sec_bonus = max(-0.4, min(0.4, float(par_diff or 0.0) * 0.45))
            obs_perf = 0.58 * rank_score + 0.32 * margin_score + 0.10 * sec_bonus + max(0.0, cen_b * 0.45)

            prev = self.horses.get(h_code) or {
                "mu_base": 0.0,
                "beta_dist": 0.0,
                "delta_hv": 0.0,
                "delta_awt": 0.0,
                "sigma": 1.15,
                "starts": 0,
                "last_date": race_date,
                "last_dist": dist_m,
                "last_surface": surface,
                "last_trainer": trainer,
                "last_rating": float(o.get("rating", 60.0) or 60.0),
            }
            mu_b = float(prev.get("mu_base", prev.get("mu", 0.0)))
            b_d = float(prev.get("beta_dist", 0.0))
            d_hv = float(prev.get("delta_hv", 0.0))
            d_awt = float(prev.get("delta_awt", 0.0))
            mu_prev = mu_b + b_d * dist_norm + d_hv * is_hv + d_awt * is_awt

            var_prev = min(1.75, float(prev.get("sigma", 1.15)) ** 2 + 0.03)
            var_obs = 0.62
            kalman_k = var_prev / (var_prev + var_obs)
            expected_perf = max(-1.2, min(1.2, (mu_prev - field_mean_mu) * 0.72))
            innov = obs_perf - expected_perf

            # 4D State-Space Multi-Factor Update with L2 shrinkage on specialty slopes
            mu_b_new = max(-2.2, min(2.2, mu_b + kalman_k * 0.85 * innov))
            b_d_new = max(-0.75, min(0.75, 0.96 * b_d + kalman_k * 0.28 * dist_norm * innov))
            d_hv_new = max(-0.65, min(0.65, (0.97 * d_hv + kalman_k * 0.25 * innov) if is_hv > 0.5 else 0.98 * d_hv))
            d_awt_new = max(-0.75, min(0.75, (0.97 * d_awt + kalman_k * 0.30 * innov) if is_awt > 0.5 else 0.98 * d_awt))
            sigma_new = max(0.28, math.sqrt((1.0 - kalman_k) * var_prev))

            self.horses[h_code] = {
                "mu_base": round(mu_b_new, 4),
                "beta_dist": round(b_d_new, 4),
                "delta_hv": round(d_hv_new, 4),
                "delta_awt": round(d_awt_new, 4),
                "mu": round(mu_b_new, 4),  # backward compat
                "sigma": round(sigma_new, 4),
                "starts": int(prev.get("starts", 0)) + 1,
                "last_date": race_date or prev.get("last_date", ""),
                "last_dist": dist_m,
                "last_surface": surface,
                "last_trainer": trainer or prev.get("last_trainer", ""),
                "last_rating": float(o.get("rating", prev.get("last_rating", 60.0)) or 60.0),
            }

            if par_diff is not None or f400_diff is not None or abs(g_loss) > 0.01:
                hist = self.horse_sectionals.setdefault(h_code, [])
                hist.insert(
                    0,
                    {
                        "par_diff": round(float(par_diff or 0.0), 4),
                        "first400_diff": round(float(f400_diff or 0.0), 4),
                        "ground_loss": round(g_loss, 4),
                    },
                )
                del hist[6:]


# ---------------------------------------------------------------------------
# 2. Permutation-Equivariant 2-Head Set Attention with Exact Analytical Backprop
# ---------------------------------------------------------------------------
class SetCrossHorseAttention:
    """
    2-Head Permutation-Equivariant Self-Attention over all N horses in a race.
    Head 0: Early Pace-Collision Attention (first400 speed, draw, distance, narrow course).
    Head 1: Strength Hierarchy & Closing Space Attention (4D Bayes μ, form, sectional kick, weight).
    Supports exact analytical Plackett-Luce backpropagation!
    """

    def __init__(self, weights_dict: Optional[Dict[str, Any]] = None) -> None:
        self.d_in = 8
        self.d_k = 4
        self.n_heads = 2
        if weights_dict:
            self.load_dict(weights_dict)
        else:
            self._init_default_structured()

    def _init_default_structured(self) -> None:
        self.Wq = [np.zeros((self.d_in, self.d_k), dtype=np.float64) for _ in range(2)]
        self.Wk = [np.zeros((self.d_in, self.d_k), dtype=np.float64) for _ in range(2)]
        self.Wv = [np.zeros((self.d_in, self.d_k), dtype=np.float64) for _ in range(2)]
        # Head 0: Pace Collision Map
        self.Wq[0][0, 0] = 1.2; self.Wq[0][1, 1] = 0.9; self.Wq[0][2, 2] = -0.6; self.Wq[0][3, 3] = 0.8
        self.Wk[0][0, 0] = 1.2; self.Wk[0][1, 1] = 0.8; self.Wk[0][2, 2] = -0.6; self.Wk[0][3, 3] = 0.7
        self.Wv[0][0, 0] = 1.0; self.Wv[0][1, 1] = 0.7; self.Wv[0][5, 2] = 0.6; self.Wv[0][6, 3] = -0.5
        # Head 1: Hierarchy / Closing Context
        self.Wq[1][4, 0] = 1.0; self.Wq[1][5, 1] = 1.0; self.Wq[1][6, 2] = 0.9; self.Wq[1][7, 3] = 0.5
        self.Wk[1][4, 0] = 0.9; self.Wk[1][5, 1] = 1.1; self.Wk[1][0, 2] = -0.8; self.Wk[1][7, 3] = 0.4
        self.Wv[1][4, 0] = 0.8; self.Wv[1][5, 1] = 0.9; self.Wv[1][0, 2] = -0.7; self.Wv[1][6, 3] = 0.8
        self.w_out = np.array([-0.18, -0.06, -0.08, 0.14, 0.12, -0.10, 0.08, 0.14], dtype=np.float64)
        self.scale = 0.25

    def export_dict(self) -> Dict[str, Any]:
        return {
            "Wq": [w.tolist() for w in self.Wq],
            "Wk": [w.tolist() for w in self.Wk],
            "Wv": [w.tolist() for w in self.Wv],
            "w_out": self.w_out.tolist(),
            "scale": float(self.scale),
        }

    def load_dict(self, d: Dict[str, Any]) -> None:
        self.Wq = [np.asarray(w, dtype=np.float64) for w in d["Wq"]]
        self.Wk = [np.asarray(w, dtype=np.float64) for w in d["Wk"]]
        self.Wv = [np.asarray(w, dtype=np.float64) for w in d["Wv"]]
        self.w_out = np.asarray(d["w_out"], dtype=np.float64)
        self.scale = float(d.get("scale", 0.25))

    def get_param_vector(self) -> np.ndarray:
        parts = []
        for h in range(self.n_heads):
            parts.extend([self.Wq[h].ravel(), self.Wk[h].ravel(), self.Wv[h].ravel()])
        parts.append(self.w_out.ravel())
        parts.append(np.array([self.scale], dtype=np.float64))
        return np.concatenate(parts)

    def set_param_vector(self, vec: np.ndarray) -> None:
        idx = 0
        sz = self.d_in * self.d_k
        for h in range(self.n_heads):
            self.Wq[h] = vec[idx : idx + sz].reshape(self.d_in, self.d_k).copy(); idx += sz
            self.Wk[h] = vec[idx : idx + sz].reshape(self.d_in, self.d_k).copy(); idx += sz
            self.Wv[h] = vec[idx : idx + sz].reshape(self.d_in, self.d_k).copy(); idx += sz
        self.w_out = vec[idx : idx + self.n_heads * self.d_k].copy(); idx += self.n_heads * self.d_k
        self.scale = float(vec[idx])

    def forward_with_cache(self, tokens: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        n = tokens.shape[0]
        if n <= 1:
            z = np.zeros(n, dtype=np.float64)
            return z, z.copy(), {}

        eye_mask = np.eye(n, dtype=np.float64) * (-1e9)
        inv_sqrt_dk = 1.0 / math.sqrt(self.d_k)
        qs, ks, vs, attns, ctxs = [], [], [], [], []
        early_cong = np.zeros(n, dtype=np.float64)

        for h in range(self.n_heads):
            q = tokens @ self.Wq[h]
            k = tokens @ self.Wk[h]
            v = tokens @ self.Wv[h]
            scores = (q @ k.T) * inv_sqrt_dk + eye_mask
            scores = scores - np.max(scores, axis=1, keepdims=True)
            attn = np.exp(np.clip(scores, -30.0, 30.0))
            attn = attn / np.maximum(1e-12, np.sum(attn, axis=1, keepdims=True))
            ctx = attn @ v
            qs.append(q); ks.append(k); vs.append(v); attns.append(attn); ctxs.append(ctx)
            if h == 0:
                early_cong = np.clip(attn @ tokens[:, 0], -2.5, 2.5)

        concat_ctx = np.concatenate(ctxs, axis=1)  # (N, 8)
        z = concat_ctx @ self.w_out
        t = np.tanh(z)
        s_raw = self.scale * t
        s_attn = s_raw - float(np.mean(s_raw))
        cache = {
            "tokens": tokens,
            "qs": qs,
            "ks": ks,
            "vs": vs,
            "attns": attns,
            "concat_ctx": concat_ctx,
            "t": t,
        }
        return s_attn, early_cong, cache

    def forward(self, tokens: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        s_attn, early_cong, _ = self.forward_with_cache(tokens)
        return s_attn, early_cong

    def backward_from_d_s_attn(self, d_s_attn: np.ndarray, cache: Dict[str, Any]) -> np.ndarray:
        """Exact analytical gradient wrt parameter vector from upstream loss gradient dL/d(s_attn)."""
        if not cache:
            return np.zeros_like(self.get_param_vector())
        tokens = cache["tokens"]
        n = tokens.shape[0]
        inv_sqrt_dk = 1.0 / math.sqrt(self.d_k)
        t = cache["t"]
        concat_ctx = cache["concat_ctx"]

        d_s_raw = d_s_attn - float(np.mean(d_s_attn))
        d_scale = float(np.sum(d_s_raw * t))
        d_z = d_s_raw * self.scale * (1.0 - t * t)
        d_w_out = concat_ctx.T @ d_z
        d_concat = np.outer(d_z, self.w_out)  # (N, 8)

        grad_parts = []
        off_eye = 1.0 - np.eye(n, dtype=np.float64)
        for h in range(self.n_heads):
            d_ctx = d_concat[:, h * self.d_k : (h + 1) * self.d_k]
            attn = cache["attns"][h]
            q = cache["qs"][h]
            k = cache["ks"][h]
            v = cache["vs"][h]

            d_v = attn.T @ d_ctx
            d_wv = tokens.T @ d_v

            d_attn = d_ctx @ v.T
            # Row-wise softmax Jacobian: attn * (d_attn - sum_j(attn * d_attn))
            dot_row = np.sum(attn * d_attn, axis=1, keepdims=True)
            d_scores = attn * (d_attn - dot_row) * inv_sqrt_dk * off_eye

            d_q = d_scores @ k
            d_k = d_scores.T @ q
            d_wq = tokens.T @ d_q
            d_wk = tokens.T @ d_k
            grad_parts.extend([d_wq.ravel(), d_wk.ravel(), d_wv.ravel()])

        grad_parts.append(d_w_out.ravel())
        grad_parts.append(np.array([d_scale], dtype=np.float64))
        return np.concatenate(grad_parts)


# ---------------------------------------------------------------------------
# 3. Listwise Plackett-Luce GBDT (Pure-NumPy Stage-1 Fundamental Tree Booster)
# ---------------------------------------------------------------------------
class PlackettLuceGBDT:
    def __init__(self, model_dict: Optional[Dict[str, Any]] = None) -> None:
        self.beta_mkt: float = 0.0
        self.learning_rate: float = 0.08
        self.trees: List[Dict[str, Any]] = []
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
        self.learning_rate = float(d.get("learning_rate", 0.08))
        self.trees = list(d.get("trees") or [])

    @staticmethod
    def _predict_tree_batch(tree: Dict[str, Any], x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        out = np.empty(n, dtype=np.float64)
        for i in range(n):
            node = tree
            row = x[i]
            while "leaf" not in node:
                if row[node["feat"]] <= node["thresh"]:
                    node = node["left"]
                else:
                    node = node["right"]
            out[i] = node["leaf"]
        return out

    def predict_residual(self, x: np.ndarray) -> np.ndarray:
        if not self.trees:
            return np.zeros(x.shape[0], dtype=np.float64)
        res = np.zeros(x.shape[0], dtype=np.float64)
        lr = self.learning_rate
        for tr in self.trees:
            res += lr * self._predict_tree_batch(tr, x)
        return res

    def _fit_tree(
        self,
        x: np.ndarray,
        grad: np.ndarray,
        hess: np.ndarray,
        depth: int,
        max_depth: int,
        min_child_hess: float,
        l2_reg: float,
        max_bins: int = 16,
    ) -> Dict[str, Any]:
        sum_g = float(np.sum(grad))
        sum_h = float(np.sum(hess))
        leaf_val = -sum_g / (sum_h + l2_reg)
        if depth >= max_depth or x.shape[0] < 20 or sum_h < 2.0 * min_child_hess:
            return {"leaf": round(leaf_val, 6)}

        parent_score = (sum_g * sum_g) / (sum_h + l2_reg)
        best_gain = 1e-4
        best_feat = -1
        best_thresh = 0.0

        n_feats = x.shape[1]
        qs = np.linspace(0.08, 0.92, max_bins)
        for f in range(n_feats):
            col = x[:, f]
            uniq_thresh = np.unique(np.quantile(col, qs))
            if uniq_thresh.size <= 1:
                continue
            for thr in uniq_thresh:
                left_mask = col <= thr
                hl = float(np.sum(hess[left_mask]))
                hr = sum_h - hl
                if hl < min_child_hess or hr < min_child_hess:
                    continue
                gl = float(np.sum(grad[left_mask]))
                gr = sum_g - gl
                gain = (gl * gl) / (hl + l2_reg) + (gr * gr) / (hr + l2_reg) - parent_score
                if gain > best_gain:
                    best_gain = gain
                    best_feat = f
                    best_thresh = float(thr)

        if best_feat < 0:
            return {"leaf": round(leaf_val, 6)}

        left_mask = x[:, best_feat] <= best_thresh
        right_mask = ~left_mask
        return {
            "feat": int(best_feat),
            "thresh": round(best_thresh, 6),
            "left": self._fit_tree(x[left_mask], grad[left_mask], hess[left_mask], depth + 1, max_depth, min_child_hess, l2_reg, max_bins),
            "right": self._fit_tree(x[right_mask], grad[right_mask], hess[right_mask], depth + 1, max_depth, min_child_hess, l2_reg, max_bins),
        }

    @staticmethod
    def plackett_luce_grad_hess(
        logits_race: np.ndarray,
        ordered_indices: np.ndarray,
        top_k: int = 3,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        n = logits_race.shape[0]
        g = np.zeros(n, dtype=np.float64)
        h = np.zeros(n, dtype=np.float64)
        loss = 0.0
        k_lim = min(top_k, max(1, n - 1))
        for k in range(k_lim):
            rem = ordered_indices[k:]
            s_rem = logits_race[rem]
            m_rem = float(np.max(s_rem))
            exp_rem = np.exp(np.clip(s_rem - m_rem, -30.0, 30.0))
            sum_e = float(np.sum(exp_rem))
            probs = exp_rem / max(1e-12, sum_e)
            winner_local = 0
            step_w = 1.0 if k == 0 else (0.45 if k == 1 else 0.25)
            loss += step_w * (-float(s_rem[winner_local] - (m_rem + math.log(max(1e-12, sum_e)))))
            g_rem = step_w * probs
            g_rem[winner_local] -= step_w
            h_rem = step_w * np.maximum(1e-6, probs * (1.0 - probs))
            g[rem] += g_rem
            h[rem] += h_rem
        return loss, g, h

    def fit(
        self,
        train_races: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        val_races: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
        n_trees: int = 75,
        max_depth: int = 3,
        learning_rate: float = 0.08,
        l2_reg: float = 25.0,
        min_child_hess: float = 12.0,
        subsample: float = 0.85,
        beta_mkt: float = 0.0,
        seed: int = 42,
    ) -> Dict[str, Any]:
        rng = np.random.default_rng(seed)
        self.beta_mkt = float(beta_mkt)
        self.learning_rate = float(learning_rate)
        self.trees = []

        if not train_races:
            return {"best_trees": 0, "train_win_ll": 0.0, "val_win_ll": 0.0}

        train_scores = [self.beta_mkt * r[1].copy() for r in train_races]
        val_scores = [self.beta_mkt * r[1].copy() for r in (val_races or [])]

        best_val_ll = float("inf")
        best_n_trees = 0

        def eval_win_ll(races_list, scores_list) -> float:
            if not races_list:
                return 0.0
            tot = 0.0
            for idx_r, (_, _, ord_idx) in enumerate(races_list):
                p = _softmax_1d(scores_list[idx_r])
                tot += -math.log(max(1e-8, float(p[int(ord_idx[0])])))
            return tot / len(races_list)

        if val_races:
            best_val_ll = eval_win_ll(val_races, val_scores)

        for t_idx in range(n_trees):
            x_blocks = []
            g_blocks = []
            h_blocks = []
            for idx_r, (x_r, _, ord_idx) in enumerate(train_races):
                if subsample < 1.0 and rng.random() > subsample:
                    continue
                _, g_r, h_r = self.plackett_luce_grad_hess(train_scores[idx_r], ord_idx, top_k=3)
                x_blocks.append(x_r)
                g_blocks.append(g_r)
                h_blocks.append(h_r)

            if not x_blocks:
                continue
            x_all = np.vstack(x_blocks)
            g_all = np.concatenate(g_blocks)
            h_all = np.concatenate(h_blocks)

            tree = self._fit_tree(x_all, g_all, h_all, 0, max_depth, min_child_hess, l2_reg)
            self.trees.append(tree)

            for idx_r, (x_r, _, _) in enumerate(train_races):
                train_scores[idx_r] += learning_rate * self._predict_tree_batch(tree, x_r)
            if val_races:
                for idx_r, (x_r, _, _) in enumerate(val_races):
                    val_scores[idx_r] += learning_rate * self._predict_tree_batch(tree, x_r)
                v_ll = eval_win_ll(val_races, val_scores)
                if v_ll < best_val_ll - 1e-5:
                    best_val_ll = v_ll
                    best_n_trees = t_idx + 1
                elif (t_idx + 1) - best_n_trees >= 12:
                    break

        if val_races and 0 < best_n_trees < len(self.trees):
            self.trees = self.trees[:best_n_trees]

        return {
            "best_trees": len(self.trees),
            "train_win_ll": round(eval_win_ll(train_races, [self.beta_mkt * r[1] + self.predict_residual(r[0]) for r in train_races]), 5),
            "val_win_ll": round(best_val_ll, 5) if val_races else 0.0,
        }


# ---------------------------------------------------------------------------
# 4. Common Pace-Factor Correlated + Antithetic 20,000-Trial Monte Carlo
# ---------------------------------------------------------------------------
def run_heteroscedastic_monte_carlo(
    race_id: str,
    horse_nos: List[int],
    win_probs: List[float],
    sigmas: List[float],
    skews: Optional[List[float]] = None,
    pace_loadings: Optional[List[float]] = None,
    n_sims: int = 20000,
    place_pays_three: bool = True,
) -> Dict[str, Any]:
    """
    Heteroscedastic Common-Pace-Factor Latent Performance Monte Carlo using exact
    Antithetic Variates (half_sims + half_sims mirror):
      Y_{m,i} = mu_lat[i] + pace_loadings[i] * Z_pace[m] + noise[m,i]
    Simulates joint pace collapses / closer sweeps across Place, QIN, QPL, FCT, TRI, 3T.
    """
    n = len(horse_nos)
    if n < 2:
        return {
            "place_probs": {h: 1.0 for h in horse_nos},
            "qin_probs": {},
            "qpl_probs": {},
            "fct_probs": {},
            "tri_probs": {},
            "second_probs": [0.0] * n,
            "third_probs": [0.0] * n,
        }

    p_target = np.clip(np.asarray(win_probs, dtype=np.float64), 1e-5, 0.99)
    p_target /= float(np.sum(p_target))

    scale = np.clip(np.asarray(sigmas, dtype=np.float64), 0.72, 1.38)
    sk_arr = np.clip(np.asarray(skews, dtype=np.float64), -0.35, 0.45) if skews else np.zeros(n, dtype=np.float64)
    lam_arr = np.clip(np.asarray(pace_loadings, dtype=np.float64), -0.55, 0.55) if pace_loadings else np.zeros(n, dtype=np.float64)

    digest = hashlib.md5(race_id.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)

    half_n = max(1000, n_sims // 2)
    eff_sims = half_n * 2

    # Antithetic Uniform draws for Gumbel + Antithetic Normal draws for skew & common pace factor Z_pace
    u_half = np.clip(rng.random((half_n, n)), 1e-8, 1.0 - 1e-8)
    u_full = np.vstack([u_half, 1.0 - u_half])
    gumbel_eps = -np.log(-np.log(u_full))

    z_half = rng.standard_normal((half_n, n))
    z_norm = np.vstack([z_half, -z_half])
    skew_shock = np.where(z_norm > 0, z_norm * (1.0 + sk_arr), z_norm * (1.0 - 0.35 * np.maximum(0.0, sk_arr)))
    skew_shock = skew_shock - np.mean(skew_shock, axis=0, keepdims=True)

    zp_half = rng.standard_normal((half_n, 1))
    z_pace = np.vstack([zp_half, -zp_half])  # (eff_sims, 1) common race tempo shock

    noise = (0.76 * gumbel_eps + 0.24 * skew_shock) * scale[None, :] + (z_pace @ lam_arr[None, :])

    # Fixed-point calibration so simulated marginal P(1st == i) == win_probs[i]
    mu = np.log(p_target)
    for _ in range(5):
        scores = mu[None, :] + noise
        winners = np.argmax(scores, axis=1)
        counts = np.bincount(winners, minlength=n).astype(np.float64)
        sim_p1 = np.clip(counts / float(eff_sims), 0.5 / eff_sims, 0.99)
        mu += 0.72 * (np.log(p_target) - np.log(sim_p1))
        mu -= float(np.mean(mu))

    scores = mu[None, :] + noise
    k_top = min(3, n)
    top_k_part = np.argpartition(scores, -k_top, axis=1)[:, -k_top:]
    top_k_scores = np.take_along_axis(scores, top_k_part, axis=1)
    order_within = np.argsort(-top_k_scores, axis=1)
    top_ordered = np.take_along_axis(top_k_part, order_within, axis=1)

    c1 = top_ordered[:, 0]
    c2 = top_ordered[:, 1]
    c3 = top_ordered[:, 2] if k_top >= 3 else None

    first_counts = np.bincount(c1, minlength=n).astype(np.float64) / float(eff_sims)
    second_counts = np.bincount(c2, minlength=n).astype(np.float64) / float(eff_sims)
    third_counts = (
        np.bincount(c3, minlength=n).astype(np.float64) / float(eff_sims)
        if c3 is not None
        else np.zeros(n, dtype=np.float64)
    )

    place_probs: Dict[int, float] = {}
    for idx, h_no in enumerate(horse_nos):
        p_pl = float(first_counts[idx] + second_counts[idx] + (third_counts[idx] if (place_pays_three and k_top >= 3) else 0.0))
        place_probs[h_no] = min(0.97, max(0.002, p_pl))

    fct_codes = c1 * n + c2
    fct_binc = np.bincount(fct_codes, minlength=n * n)
    fct_probs: Dict[str, float] = {}
    qin_probs: Dict[str, float] = {}
    inv_n = 1.0 / float(eff_sims)
    for i in range(n):
        hi = horse_nos[i]
        for j in range(n):
            if i == j:
                continue
            hj = horse_nos[j]
            p_ij = float(fct_binc[i * n + j]) * inv_n
            if p_ij > 0.0:
                fct_probs[f"{hi}>{hj}"] = p_ij
            if i < j:
                a_h, b_h = (hi, hj) if hi < hj else (hj, hi)
                p_q = (float(fct_binc[i * n + j]) + float(fct_binc[j * n + i])) * inv_n
                if p_q > 0.0:
                    qin_probs[f"{a_h}-{b_h}"] = p_q

    qpl_probs: Dict[str, float] = {}
    tri_probs: Dict[str, float] = {}
    if place_pays_three and c3 is not None:
        p12 = np.minimum(c1, c2) * n + np.maximum(c1, c2)
        p13 = np.minimum(c1, c3) * n + np.maximum(c1, c3)
        p23 = np.minimum(c2, c3) * n + np.maximum(c2, c3)
        qpl_binc = (
            np.bincount(p12, minlength=n * n)
            + np.bincount(p13, minlength=n * n)
            + np.bincount(p23, minlength=n * n)
        )
        for i in range(n):
            for j in range(i + 1, n):
                hi, hj = horse_nos[i], horse_nos[j]
                a_h, b_h = (hi, hj) if hi < hj else (hj, hi)
                pq = float(qpl_binc[i * n + j]) * inv_n
                if pq > 0.0:
                    qpl_probs[f"{a_h}-{b_h}"] = min(0.95, pq)

        s_tri = np.sort(top_ordered, axis=1)
        tri_codes = (s_tri[:, 0] * n + s_tri[:, 1]) * n + s_tri[:, 2]
        uniq_codes, uniq_cnts = np.unique(tri_codes, return_counts=True)
        for code, cnt in zip(uniq_codes.tolist(), uniq_cnts.tolist()):
            k_i = code % n
            tmp = code // n
            j_i = tmp % n
            i_i = tmp // n
            h_trip = sorted([horse_nos[i_i], horse_nos[j_i], horse_nos[k_i]])
            tri_probs[f"{h_trip[0]}-{h_trip[1]}-{h_trip[2]}"] = cnt * inv_n

    return {
        "place_probs": place_probs,
        "qin_probs": qin_probs,
        "qpl_probs": qpl_probs,
        "fct_probs": fct_probs,
        "tri_probs": tri_probs,
        "second_probs": [float(x) for x in second_counts],
        "third_probs": [float(x) for x in third_counts],
    }
