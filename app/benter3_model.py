"""
HKJC Quant 3.6 Core Model Architecture (Gu-Benter 3.6 Orthogonal Residual & Full-Covariance Kelly):
1. 41-Feature Pure-Fundamental PlackettLuceGBDT (masking zeroed live-only features to eliminate Train-Serving Skew)
   + Decoupled-AdamW SetCrossHorseAttention + Unified-Scale OnlineMicrostructureHead
   + Residual Rolling Fine-Tuning Guard (preserves 1,101-race pretrained base with Val early stopping)
2. 5D Dynamic Bayesian State-Space Rating (mu_base, beta_dist, delta_hv, delta_awt, delta_wet, sigma)
   + Distance Jump, Trainer-Switch Flag, Import-Category Prior (PP vs PPG/ISG) & Class-Adjusted Variant Speed Figures
3. Dual-Factor (Z_pace + Non-Linear Z_rail) Antithetic 20,000-Trial Monte Carlo with separate 2nd/3rd Place Entropy (theta_2, theta_3)
   + Full-Covariance Damped Newton Multi-Pool Portfolio Kelly Optimizer
"""

from __future__ import annotations

import hashlib
import math
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


V3_FEATURE_NAMES: List[str] = [
    "mkt_log_prob",          # 0: Masked (0.0) in Pure Stage-1 Fundamental GBDT
    "mkt_prob",              # 1: Masked (0.0) in Pure Stage-1 Fundamental GBDT
    "bayes_mu",              # 2: 5D State-Space projected skill mean μ_i(dist, venue, surface, going)
    "bayes_sigma",           # 3: Dynamic Bayesian epistemic uncertainty σ_i
    "form_score",            # 4: Recency-weighted last6run form
    "last400_par_edge",      # 5: Zero-mean pace-adjusted last-400m split vs Track×Dist×Class Par
    "ground_loss_edge",      # 6: Past wide-trip / ground-loss recovery metric
    "trial_edge",            # 7: Live Barrier Trial + Jockey match + Trackwork fitness
    "odds_velocity",         # 8: 4-Pool (WIN/PLA/QIN/QPL) Late-Steam velocity
    "cross_pool_ratio",      # 9: Smart-money ratio (QIN+PLA implied vs WIN implied)
    "tj_eb_synergy",         # 10: Multi-season Empirical Bayes Trainer × Jockey excess alpha
    "weight_diff_z",         # 11: Carried weight vs field mean (standardized)
    "rating_z",              # 12: Official Horse Rating vs field mean (standardized)
    "rating_delta",          # 13: Official Rating drop/rise since prior run
    "draw_norm",             # 14: Normalized barrier draw in [-1, 1]
    "dist_m_norm",           # 15: Race distance normalized (dist - 1400) / 400
    "is_hv",                 # 16: 1.0 if Happy Valley else 0.0
    "is_awt",                # 17: 1.0 if All-Weather Dirt else 0.0
    "is_narrow_course",      # 18: 1.0 if C / C+3 course else 0.0
    "gate_speed_z",          # 19: Continuous early first-400m speed + style z-score
    "censored_boost",        # 20: Official Stewards' Report censored excuse rebound boost
    "days_since_norm",       # 21: Normalized days since last start
    "intraday_draw_proj",    # 22: Today's learned intraday draw bias × draw_norm
    "intraday_pace_proj",    # 23: Today's learned intraday pace bias × closing tendency
    "set_attn_score",        # 24: Decoupled-AdamW Permutation-Equivariant Set Attention tactical score
    "early_congestion",      # 25: Set Attention peer early-speed collision density at runner's draw
    "starts_count_log",      # 26: log1p(known historical starts)
    "is_low_sample_newcomer",# 27: 1.0 if < 2 prior official starts
    "first400_par_edge",     # 28: Zero-mean historical 1st-400m early speed vs Track×Dist×Class Par
    "bayes_dist_slope",      # 29: Learned horse distance preference β_dist,i × dist_norm
    "going_wetness",         # 30: Official Going wetness index (-0.25 firm .. +1.0 heavy/soft)
    "bayes_wet_pref",        # 31: 5D Bayesian wet-track affinity δ_wet,i × max(0, going_wetness)
    "sire_alpha",            # 32: Empirical Bayes Sire aptitude for today's distance/going (esp. newcomers)
    "gear_change",           # 33: First-time / changed gear indicator ('1'/'2' or newly equipped blinker/visor/PC)
    "body_weight_delta_z",   # 34: Pre-race body weight delta vs prior run (lbs / 20.0, clipped [-2.25, +2.25])
    "day_track_variant",     # 35: Surface-isolated intraday Track Variant from earlier races today (- fast / + slow sec vs par)
    "intraday_hot_hand",     # 36: Intraday Jockey/Trainer market-excess rolling momentum before this race
    "variant_speed_fig",     # 37: Bayesian context-weighted track-variant & weight normalized speed figure (sec)
    "dist_jump_norm",        # 38: Distance transition delta from last run ((curr - prev) / 400.0)
    "trainer_change",        # 39: 1.0 if runner switched stables since last official start else 0.0
    "import_pp_flag",        # 40: +1.0 for experienced PP import (<3 HK starts), -0.5 for unraced PPG/ISG (<2 starts), 0.0 otherwise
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
    "draw_track_prior",      # 64: Pre-Val EB draw-win excess for venue/surf/dist/draw
    "runs_in_90d_norm",      # 65: min(5, starts_in_last_90d) / 3.0
]

V4_FEATURE_NAMES: List[str] = V3_FEATURE_NAMES
NUM_V3_FEATURES = len(V3_FEATURE_NAMES)
NUM_V4_FEATURES = NUM_V3_FEATURES
# Mask market (0,1), live-only (7,8,9), AND SetAttention (24,25 — proved +0.00618 worse OOS)
LIVE_MICRO_INDICES: Tuple[int, ...] = (7, 8, 9)
GBDT_MASKED_INDICES: Tuple[int, ...] = (0, 1, 7, 8, 9, 24, 25)
V3_GBDT_FEATURE_INDICES: Tuple[int, ...] = tuple(i for i in range(NUM_V3_FEATURES) if i not in GBDT_MASKED_INDICES)


def _softmax_1d(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    e = np.exp(np.clip(x - m, -40.0, 40.0))
    s = float(np.sum(e))
    return e / max(1e-12, s)


def encode_going_wetness(
    going_str: str,
    penetrometer: Optional[float] = None,
    hammer: Optional[float] = None,
    surface: str = "",
) -> float:
    """
    Maps official HKJC Going ('好/快', '好地至快地', '好', '好地至黏地', '黏', '軟', '濕慢')
    plus live turf Penetrometer (neutral ~2.72) and Clegg Hammer (neutral ~9.2) onto [-0.40, +1.0].
    """
    g = str(going_str or "").strip()
    base = 0.0
    if any(k in g for k in ("軟", "重", "爛", "SOFT", "HEAVY")):
        base = 1.0
    elif any(k in g for k in ("濕慢", "WET SLOW")):
        base = 0.85
    elif any(k in g for k in ("好/黏", "好至黏", "好地至黏", "YIELDING", "GOOD TO YIELDING")):
        base = 0.45
    elif "黏" in g:
        base = 0.80
    elif any(k in g for k in ("快", "FIRM")) and "好" not in g:
        base = -0.35
    elif any(k in g for k in ("好/快", "好至快", "好地至快", "GOOD TO FIRM")):
        base = -0.25

    if "全天候" not in (surface or ""):
        adj = 0.0
        if penetrometer is not None and 2.1 <= float(penetrometer) <= 3.5:
            # Higher penetrometer reading = softer/wetter turf; lower = firmer turf
            adj += max(-0.12, min(0.24, (float(penetrometer) - 2.72) * 1.15))
        if hammer is not None and 5.5 <= float(hammer) <= 13.0:
            # Lower hammer reading = softer/wetter turf; higher = firmer turf
            adj += max(-0.10, min(0.14, (9.20 - float(hammer)) * 0.10))
        base = max(-0.40, min(1.0, base + adj))
    return round(base, 4)


def make_par_key(venue: str, surface: str, distance_m: int, race_class: str = "") -> str:
    surf_tag = "AWT" if "全天候" in (surface or "") else "TURF"
    cls_tag = "HI" if any(k in (race_class or "") for k in ("一", "二", "級")) else ("LOW" if "五" in (race_class or "") else "MID")
    return f"{venue}|{surf_tag}|{int(distance_m)}|{cls_tag}"


def _surf_dist_bucket(surface: str, distance_m: int) -> Tuple[str, str]:
    surf_tag = "AWT" if "全天候" in (surface or "") else "TURF"
    d = int(distance_m or 1200)
    dist_band = "SPRINT" if d <= 1200 else ("STAY" if d >= 1800 else "MILE")
    return surf_tag, dist_band


def _ctx_bucket_weight(entry_surf: str, entry_band: str, curr_surf: str, curr_band: str) -> float:
    if not entry_surf or not entry_band:
        return 0.65  # Legacy flat entry fallback
    if entry_surf == curr_surf and entry_band == curr_band:
        return 1.0
    if entry_surf == curr_surf:
        return 0.45
    return 0.15


def scale_early_split_diff(early400_par: float, early_sec: float) -> float:
    """Normalizes opening split delta (whether 200m ~13.5s, 400m ~24.0s, or 450m ~28.5s) onto a 400m-equivalent scale."""
    par = max(12.0, float(early400_par))
    return (par - float(early_sec)) * (24.0 / par)


def compute_import_pp_flag(import_type: str, starts_known: int) -> float:
    """Encodes HKJC import class prior (+1.0 for experienced PP on first 3 HK starts, -0.5 for unraced PPG/ISG on first 2)."""
    imp_u = str(import_type or "").strip().upper()
    is_new_cat = imp_u in ("PPG", "ISG") or ("新馬" in imp_u) or ("拍賣" in imp_u)
    is_pp_cat = (not is_new_cat) and (imp_u == "PP" or imp_u == "自購馬")
    if is_pp_cat and starts_known < 3:
        return 1.0
    if is_new_cat and starts_known < 2:
        return -0.5
    return 0.0


def detect_gear_change(gear_now: str, gear_prev: Optional[str] = None) -> float:
    """Unified pre-race / historical gear change detector across RaceCard annotations ('1'/'2'/'-') and prior gear strings."""
    import re as _re
    g_n = str(gear_now or "").strip()
    if _re.search(r"[12]|-", g_n):
        return 1.0
    if gear_prev is not None:
        g_p = str(gear_prev or "").strip()
        if any((tag in g_n) != (tag in g_p) for tag in ("B", "V", "PC", "XB", "CP")):
            return 1.0
    return 0.0


def compute_market_excess_residual(actual_pos: int, n_field: int, mkt_win_prob: float) -> float:
    """Unified market-excess finish residual for intraday jockey/trainer momentum."""
    n_safe = max(2, int(n_field))
    return ((n_safe + 1.0) / 2.0 - float(actual_pos)) / max(2.0, n_safe / 2.0) - (float(mkt_win_prob) - 1.0 / n_safe) * 2.5


def parse_class_rank(race_class: str) -> float:
    """Numeric HKJC class rank (lower = stronger class, higher = weaker class).
    class_delta = curr_rank - prev_rank > 0 means a CLASS DROP."""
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
    if n == 0 or X.shape[1] < NUM_V4_FEATURES:
        return X
    X[:, 46] = (float(n) - 12.0) / 3.0
    z_pairs = (
        (2, 47),   # bayes_mu -> bayes_mu_z
        (4, 48),   # form_score -> form_score_z
        (37, 49),  # variant_speed_fig -> variant_speed_fig_z
        (5, 50),   # last400_par_edge -> last400_par_edge_z
        (54, 51),  # jockey_raw_win_eb -> jockey_eb_z (raw skill)
        (56, 52),  # trainer_raw_win_eb -> trainer_eb_z (raw skill)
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


def assemble_v3_runner_vectors(
    bayes_prior: Dict[str, float],
    form_score: float,
    trial_edge: float,
    odds_velocity: float,
    cross_pool_ratio: float,
    weight_diff_z: float,
    rating_z: float,
    rating_delta: float,
    draw_norm: float,
    dist_norm: float,
    is_hv: float,
    is_awt: float,
    is_narrow: float,
    gate_speed_z: float,
    censored_boost: float,
    days_since_last: int,
    day_draw_bias: float,
    day_pace_bias: float,
    style_closer_tend: float,
    going_wetness: float,
    gear_change: float,
    body_weight_delta_z: float,
    day_track_variant: float,
    intraday_hot_hand: float,
    import_pp_flag: float,
    is_low_sample_newcomer: bool,
    v4_extras: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Single-source-of-truth builder returning (10-dim SetAttention token, 66-dim V4.1 feature vector)."""
    tok = np.array([
        gate_speed_z,
        draw_norm,
        dist_norm,
        is_narrow,
        float(bayes_prior.get("bayes_mu", 0.0)),
        float(form_score),
        float(bayes_prior.get("last400_par_edge", 0.0)),
        weight_diff_z,
        float(bayes_prior.get("first400_par_edge", 0.0)),
        going_wetness,
    ], dtype=np.float64)

    x = np.zeros(NUM_V3_FEATURES, dtype=np.float64)
    x[2] = float(bayes_prior.get("bayes_mu", 0.0))
    x[3] = float(bayes_prior.get("bayes_sigma", 0.95))
    x[4] = float(form_score)
    x[5] = float(bayes_prior.get("last400_par_edge", 0.0))
    x[6] = float(bayes_prior.get("ground_loss_edge", 0.0))
    x[7] = float(trial_edge)
    x[8] = float(odds_velocity)
    x[9] = float(cross_pool_ratio)
    x[10] = float(bayes_prior.get("tj_eb_synergy", 0.0))
    x[11] = float(weight_diff_z)
    x[12] = float(rating_z)
    x[13] = float(rating_delta)
    x[14] = float(draw_norm)
    x[15] = float(dist_norm)
    x[16] = float(is_hv)
    x[17] = float(is_awt)
    x[18] = float(is_narrow)
    x[19] = float(gate_speed_z)
    x[20] = float(censored_boost)
    x[21] = (float(days_since_last) - 25.0) / 25.0
    x[22] = float(day_draw_bias) * float(draw_norm)
    x[23] = float(day_pace_bias) * float(style_closer_tend)
    x[26] = math.log1p(int(bayes_prior.get("starts_known", 0)))
    x[27] = 1.0 if is_low_sample_newcomer else 0.0
    x[28] = float(bayes_prior.get("first400_par_edge", 0.0))
    x[29] = float(bayes_prior.get("bayes_dist_slope", 0.0))
    x[30] = float(going_wetness)
    x[31] = float(bayes_prior.get("bayes_wet_pref", 0.0))
    x[32] = float(bayes_prior.get("sire_alpha", 0.0))
    x[33] = float(gear_change)
    x[34] = float(body_weight_delta_z)
    x[35] = max(-1.5, min(1.5, float(day_track_variant)))
    x[36] = max(-1.0, min(1.0, float(intraday_hot_hand)))
    x[37] = float(bayes_prior.get("variant_speed_fig", 0.0))
    x[38] = float(bayes_prior.get("dist_jump_norm", 0.0))
    x[39] = float(bayes_prior.get("trainer_change", 0.0))
    x[40] = float(import_pp_flag)
    if v4_extras:
        x[41] = float(v4_extras.get("jockey_eb_mu", 0.0))
        x[42] = float(v4_extras.get("trainer_eb_mu", 0.0))
        x[43] = float(v4_extras.get("class_delta", 0.0))
        x[44] = float(v4_extras.get("same_cd_top3_eb", 0.0))
        x[45] = float(v4_extras.get("recent_margin_edge", 0.0))
        x[53] = float(v4_extras.get("horse_win_eb", 0.0))
        x[54] = float(v4_extras.get("jockey_raw_win_eb", 2.5 / 30.0))
        x[55] = float(v4_extras.get("jockey_raw_t3_eb", 7.5 / 30.0))
        x[56] = float(v4_extras.get("trainer_raw_win_eb", 3.5 / 40.0))
        x[57] = float(v4_extras.get("trainer_raw_t3_eb", 10.5 / 40.0))
        x[58] = float(v4_extras.get("horse_raw_win_eb", 0.6 / 7.0))
        x[59] = float(v4_extras.get("horse_raw_t3_eb", 1.8 / 7.0))
        x[60] = float(v4_extras.get("horse_prev_mkt_ema", 0.0))
        x[62] = float(v4_extras.get("abs_speed_fig", 0.0))
        x[64] = float(v4_extras.get("draw_track_prior", 0.0))
        x[65] = float(v4_extras.get("runs_in_90d_norm", 0.0))
    return tok, x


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
# 1. 5D Dynamic Bayesian State-Space Rating + Empirical Bayes TJ + Sire Stats
# ---------------------------------------------------------------------------
class DynamicBayesianStateTracker:
    """
    Maintains chronological 5D Kalman/Glicko horse ability posteriors:
      mu_i(race) = mu_base + beta_dist*dist_norm + delta_hv*is_hv + delta_awt*is_awt + delta_wet*max(0, going_wetness)
    plus Empirical Bayes Trainer × Jockey synergy, Empirical Bayes Sire Pedigree profiles,
    and strictly zero-mean population-calibrated Track×Dist×Class sectional par edges.
    """

    def __init__(self, prior_state: Optional[Dict[str, Any]] = None) -> None:
        self.horses: Dict[str, Dict[str, Any]] = {}
        self.tj_stats: Dict[str, Dict[str, float]] = {}
        self.sire_stats: Dict[str, Dict[str, float]] = {}
        self.horse_sectionals: Dict[str, List[Dict[str, Any]]] = {}
        self.horse_speed_figs: Dict[str, List[Any]] = {}
        self.sectional_pars: Dict[str, Any] = {}
        # V4.1 extended chronological trackers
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
        if prior_state:
            self.load_dict(prior_state)

    def clone(self) -> "DynamicBayesianStateTracker":
        cloned = DynamicBayesianStateTracker()
        cloned.horses = {k: dict(v) for k, v in self.horses.items()}
        cloned.tj_stats = {k: dict(v) for k, v in self.tj_stats.items()}
        cloned.sire_stats = {k: dict(v) for k, v in self.sire_stats.items()}
        cloned.horse_sectionals = {k: [dict(x) for x in v] for k, v in self.horse_sectionals.items()}
        cloned.horse_speed_figs = {
            k: [(dict(x) if isinstance(x, dict) else float(x)) for x in v]
            for k, v in self.horse_speed_figs.items()
        }
        cloned.sectional_pars = {
            k: (dict(v) if isinstance(v, dict) else v) for k, v in self.sectional_pars.items()
        }
        cloned.jockey_stats = {k: dict(v) for k, v in self.jockey_stats.items()}
        cloned.trainer_stats = {k: dict(v) for k, v in self.trainer_stats.items()}
        cloned.horse_cd_stats = {k: dict(v) for k, v in self.horse_cd_stats.items()}
        cloned.horse_win_stats = {k: dict(v) for k, v in self.horse_win_stats.items()}
        cloned.horse_margins = {k: list(v) for k, v in self.horse_margins.items()}
        cloned.horse_prev_mkt_ema = dict(self.horse_prev_mkt_ema)
        cloned.horse_abs_sf = {k: list(v) for k, v in self.horse_abs_sf.items()}
        cloned.horse_run_dates = {k: list(v) for k, v in self.horse_run_dates.items()}
        cloned.last_class_rank = dict(self.last_class_rank)
        cloned.draw_track_priors = dict(self.draw_track_priors)
        return cloned

    def export_dict(self) -> Dict[str, Any]:
        return {
            "horses": self.horses,
            "tj_stats": self.tj_stats,
            "sire_stats": self.sire_stats,
            "horse_sectionals": self.horse_sectionals,
            "horse_speed_figs": self.horse_speed_figs,
            "sectional_pars": self.sectional_pars,
            "jockey_stats": self.jockey_stats,
            "trainer_stats": self.trainer_stats,
            "horse_cd_stats": self.horse_cd_stats,
            "horse_win_stats": self.horse_win_stats,
            "horse_margins": self.horse_margins,
            "horse_prev_mkt_ema": self.horse_prev_mkt_ema,
            "horse_abs_sf": self.horse_abs_sf,
            "horse_run_dates": self.horse_run_dates,
            "last_class_rank": self.last_class_rank,
            "draw_track_priors": self.draw_track_priors,
        }

    def load_dict(self, data: Dict[str, Any]) -> None:
        self.horses = {str(k): dict(v) for k, v in (data.get("horses") or {}).items()}
        self.tj_stats = {str(k): dict(v) for k, v in (data.get("tj_stats") or {}).items()}
        self.sire_stats = {str(k): dict(v) for k, v in (data.get("sire_stats") or {}).items()}
        self.horse_sectionals = {
            str(k): [dict(x) for x in v] for k, v in (data.get("horse_sectionals") or {}).items()
        }
        self.horse_speed_figs = {
            str(k): [(dict(x) if isinstance(x, dict) else float(x)) for x in v]
            for k, v in (data.get("horse_speed_figs") or {}).items()
        }
        self.sectional_pars = {
            str(k): (dict(v) if isinstance(v, dict) else v) for k, v in (data.get("sectional_pars") or {}).items()
        }
        self.jockey_stats = {str(k): dict(v) for k, v in (data.get("jockey_stats") or {}).items()}
        self.trainer_stats = {str(k): dict(v) for k, v in (data.get("trainer_stats") or {}).items()}
        self.horse_cd_stats = {str(k): dict(v) for k, v in (data.get("horse_cd_stats") or {}).items()}
        self.horse_win_stats = {str(k): dict(v) for k, v in (data.get("horse_win_stats") or {}).items()}
        self.horse_margins = {str(k): [float(x) for x in v] for k, v in (data.get("horse_margins") or {}).items()}
        self.horse_prev_mkt_ema = {str(k): float(v) for k, v in (data.get("horse_prev_mkt_ema") or {}).items()}
        self.horse_abs_sf = {str(k): [float(x) for x in v] for k, v in (data.get("horse_abs_sf") or {}).items()}
        self.horse_run_dates = {str(k): [str(x) for x in v] for k, v in (data.get("horse_run_dates") or {}).items()}
        self.last_class_rank = {str(k): float(v) for k, v in (data.get("last_class_rank") or {}).items()}
        self.draw_track_priors = {str(k): float(v) for k, v in (data.get("draw_track_priors") or {}).items()}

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
            "jockey_eb_mu": round(j_eb, 5),
            "trainer_eb_mu": round(t_eb, 5),
            "class_delta": round(cls_delta, 4),
            "same_cd_top3_eb": round(cd_eb, 5),
            "recent_margin_edge": round(m_edge, 4),
            "horse_win_eb": round(hw_eb, 5),
            "jockey_raw_win_eb": round(j_raw_w, 5),
            "jockey_raw_t3_eb": round(j_raw_t3, 5),
            "trainer_raw_win_eb": round(t_raw_w, 5),
            "trainer_raw_t3_eb": round(t_raw_t3, 5),
            "horse_raw_win_eb": round(h_raw_w, 5),
            "horse_raw_t3_eb": round(h_raw_t3, 5),
            "horse_prev_mkt_ema": round(prev_mkt_ema, 4),
            "abs_speed_fig": round(abs_sf_val, 4),
            "draw_track_prior": round(draw_prior_val, 5),
            "runs_in_90d_norm": round(runs_90d_norm, 4),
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
        going: str = "好地",
        sire: str = "",
        trial_boost: float = 0.0,
        penetrometer: Optional[float] = None,
        hammer: Optional[float] = None,
    ) -> Dict[str, float]:
        dist_norm = (float(distance_m) - 1400.0) / 400.0
        is_hv = 1.0 if venue_code == "HV" else 0.0
        is_awt = 1.0 if "全天候" in (surface or "") else 0.0
        wetness = encode_going_wetness(going, penetrometer=penetrometer, hammer=hammer, surface=surface)
        wet_pos = max(0.0, wetness)

        h_rec = self.horses.get(horse_code) if horse_code else None
        if h_rec:
            mu_base = float(h_rec.get("mu_base", h_rec.get("mu", 0.0)))
            beta_dist = float(h_rec.get("beta_dist", 0.0))
            delta_hv = float(h_rec.get("delta_hv", 0.0))
            delta_awt = float(h_rec.get("delta_awt", 0.0))
            delta_wet = float(h_rec.get("delta_wet", 0.0))
            sigma = float(h_rec.get("sigma", 0.95))

            d_gap = max(0, days_since_last)
            decay = math.exp(-0.0020 * max(0, d_gap - 21))
            mu_proj = (
                mu_base
                + beta_dist * dist_norm
                + delta_hv * is_hv
                + delta_awt * is_awt
                + delta_wet * wet_pos
            ) * decay
            dist_term = beta_dist * dist_norm * decay
            wet_term = delta_wet * wet_pos * decay

            var = sigma * sigma + 0.0018 * d_gap
            last_dist = int(h_rec.get("last_dist", distance_m) or distance_m)
            last_surf = str(h_rec.get("last_surface", surface) or surface)
            last_tr = str(h_rec.get("last_trainer", trainer) or trainer)
            last_rt = float(h_rec.get("last_rating", rating) or rating)
            dist_jump_norm = max(-2.0, min(2.0, (float(distance_m) - float(last_dist)) / 400.0))
            trainer_change = 1.0 if (trainer and last_tr and trainer != last_tr) else 0.0
            if abs(distance_m - last_dist) >= 400:
                var += 0.040
            if is_awt != (1.0 if "全天候" in last_surf else 0.0):
                var += 0.075
            if trainer_change > 0.5:
                var += 0.040
            if abs(rating - last_rt) >= 5.0:
                var += 0.025
            if wet_pos >= 0.45:
                var += 0.030
            sigma_prior = min(1.32, max(0.28, math.sqrt(var)))
            starts_known = int(h_rec.get("starts", len(recent_positions)))
        else:
            dist_term = 0.0
            wet_term = 0.0
            dist_jump_norm = 0.0
            trainer_change = 0.0
            if recent_positions:
                w = [0.76 ** i for i in range(len(recent_positions))]
                pos_s = sum(wi * ((7.2 - p) / 11.0) for wi, p in zip(w, recent_positions)) / max(1e-6, sum(w))
                mu_proj = pos_s * 0.52 + (rating - mean_field_rating) * 0.015
                sigma_prior = min(1.28, max(0.55, 1.15 - 0.09 * min(6, len(recent_positions))))
            else:
                # International rating / Pre-import newcomer calibration
                mu_proj = (rating - mean_field_rating) * 0.015 + trial_boost * 0.35
                sigma_prior = 1.25 - (0.08 if abs(trial_boost) > 0.05 else 0.0)
            starts_known = len(recent_positions)

        # Empirical Bayes Trainer × Jockey Partnership Alpha
        tj_key = f"{trainer}|{jockey}"
        tj_rec = self.tj_stats.get(tj_key)
        if tj_rec and tj_rec.get("starts", 0) >= 1:
            n_st = float(tj_rec["starts"])
            ex_w = float(tj_rec.get("wins", 0.0)) - float(tj_rec.get("exp_wins", 0.0))
            ex_t3 = float(tj_rec.get("top3", 0.0)) - float(tj_rec.get("exp_top3", 0.0))
            tj_alpha = max(-0.22, min(0.28, (ex_w * 1.4 + ex_t3 * 0.7) / (n_st + 15.0)))
        else:
            tj_alpha = 0.0

        # Empirical Bayes Sire Pedigree Aptitude (Distance / Wet-Track / Early Precocity)
        sire_clean = str(sire or (h_rec.get("sire") if h_rec else "") or "").strip()
        s_rec = self.sire_stats.get(sire_clean) if sire_clean else None
        if s_rec and s_rec.get("starts", 0) >= 1:
            base_ex = (float(s_rec.get("top3", 0.0)) - float(s_rec.get("exp_top3", 0.0))) / (float(s_rec["starts"]) + 20.0)
            if distance_m >= 1600:
                spec_n = float(s_rec.get("stay_starts", 0.0))
                spec_ex = (float(s_rec.get("stay_top3", 0.0)) - float(s_rec.get("stay_exp_top3", 0.0))) / (spec_n + 15.0)
            elif distance_m <= 1200:
                spec_n = float(s_rec.get("sprint_starts", 0.0))
                spec_ex = (float(s_rec.get("sprint_top3", 0.0)) - float(s_rec.get("sprint_exp_top3", 0.0))) / (spec_n + 15.0)
            else:
                spec_ex = base_ex
            wet_ex = 0.0
            if wet_pos >= 0.40:
                wn = float(s_rec.get("wet_starts", 0.0))
                wet_ex = (float(s_rec.get("wet_top3", 0.0)) - float(s_rec.get("wet_exp_top3", 0.0))) / (wn + 12.0)
            sire_alpha = max(-0.20, min(0.25, 0.45 * base_ex + 0.55 * spec_ex + 0.55 * wet_ex))
        else:
            sire_alpha = 0.0

        # Strictly Zero-Centered Population-Calibrated Sectional Par Edges + Bucketed Surface×Distance Weighting
        curr_surf, curr_band = _surf_dist_bucket(surface, distance_m)
        pop_bias = self.sectional_pars.get("_pop_bias") or {}
        l4_bias = float(pop_bias.get("l4_bias", 0.0))
        f4_bias = float(pop_bias.get("f4_bias", 0.0))
        sec_hist = self.horse_sectionals.get(horse_code) or []
        if sec_hist:
            w_s = [
                (0.75 ** i) * _ctx_bucket_weight(str(s.get("s", "")), str(s.get("b", "")), curr_surf, curr_band)
                for i, s in enumerate(sec_hist)
            ]
            ws_sum = max(1e-6, sum(w_s))
            l400_edge = (sum(ws * float(s.get("par_diff", 0.0)) for ws, s in zip(w_s, sec_hist)) / ws_sum) - l4_bias
            f400_edge = (sum(ws * float(s.get("first400_diff", 0.0)) for ws, s in zip(w_s, sec_hist)) / ws_sum) - f4_bias
            g_loss = sum(ws * float(s.get("ground_loss", 0.0)) for ws, s in zip(w_s, sec_hist)) / ws_sum
        else:
            l400_edge = 0.0
            f400_edge = 0.0
            g_loss = 0.0

        sf_bias = float(pop_bias.get("sf_bias", 0.0))
        sf_hist = self.horse_speed_figs.get(horse_code) or []
        if sf_hist:
            base_rec = [0.55, 0.30, 0.15, 0.08, 0.05, 0.03][: len(sf_hist)]
            sf_weights = []
            sf_vals = []
            for i, item_sf in enumerate(sf_hist):
                if isinstance(item_sf, dict):
                    val_sf = float(item_sf.get("v", 0.0))
                    cw = _ctx_bucket_weight(str(item_sf.get("s", "")), str(item_sf.get("b", "")), curr_surf, curr_band)
                else:
                    val_sf = float(item_sf)
                    cw = 0.65
                sf_weights.append(base_rec[i] * cw)
                sf_vals.append(val_sf)
            wsf_sum = max(1e-6, sum(sf_weights))
            var_speed_fig = (sum(ws * v for ws, v in zip(sf_weights, sf_vals)) / wsf_sum) - sf_bias
        else:
            var_speed_fig = 0.0

        return {
            "bayes_mu": round(max(-2.5, min(2.5, mu_proj)), 4),
            "bayes_dist_slope": round(max(-1.0, min(1.0, dist_term)), 4),
            "bayes_wet_pref": round(max(-0.8, min(0.8, wet_term)), 4),
            "bayes_sigma": round(sigma_prior, 4),
            "tj_eb_synergy": round(tj_alpha, 4),
            "sire_alpha": round(sire_alpha, 4),
            "last400_par_edge": round(max(-0.90, min(0.90, l400_edge)), 4),
            "first400_par_edge": round(max(-0.90, min(0.90, f400_edge)), 4),
            "ground_loss_edge": round(max(-0.50, min(0.85, g_loss)), 4),
            "variant_speed_fig": round(max(-0.85, min(0.85, var_speed_fig)), 4),
            "dist_jump_norm": round(dist_jump_norm, 4),
            "trainer_change": trainer_change,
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
        going = str(race_meta.get("going", "好地") or "好地")
        race_date = str(race_meta.get("date", "") or "")
        n_field = max(2, len(runners_outcomes))

        dist_norm = (float(dist_m) - 1400.0) / 400.0
        is_hv = 1.0 if venue_code == "HV" else 0.0
        is_awt = 1.0 if "全天候" in surface else 0.0
        wet_pos = max(
            0.0,
            encode_going_wetness(
                going,
                penetrometer=race_meta.get("penetrometer"),
                hammer=race_meta.get("hammer"),
                surface=surface,
            ),
        )

        pre_mus = []
        for o in runners_outcomes:
            rec = self.horses.get(str(o.get("horse_code", ""))) or {}
            pre_mus.append(
                float(rec.get("mu_base", rec.get("mu", 0.0)))
                + float(rec.get("beta_dist", 0.0)) * dist_norm
                + float(rec.get("delta_hv", 0.0)) * is_hv
                + float(rec.get("delta_awt", 0.0)) * is_awt
                + float(rec.get("delta_wet", 0.0)) * wet_pos
            )
        field_mean_mu = sum(pre_mus) / max(1, len(pre_mus))

        for o in runners_outcomes:
            pos = int(o.get("finish_pos", 99) or 99)
            if pos > n_field + 2:
                continue
            h_code = str(o.get("horse_code") or "").strip()
            trainer = str(o.get("trainer") or "").strip()
            jockey = str(o.get("jockey") or "").strip()
            sire = str(o.get("sire") or "").strip()
            mkt_p = float(o.get("mkt_win_prob") or (1.0 / n_field))
            beaten_l = float(o.get("beaten_lengths") or max(0.0, (pos - 1) * 1.1))
            cen_b = float(o.get("censored_boost") or 0.0)
            par_diff = o.get("par_last400_diff")
            f400_diff = o.get("first400_par_diff")
            g_loss = float(o.get("ground_loss_score") or 0.0)
            exp_t3_approx = min(0.90, mkt_p * (2.6 if n_field >= 7 else 1.8))

            if trainer and jockey:
                tj_key = f"{trainer}|{jockey}"
                rec = self.tj_stats.setdefault(
                    tj_key, {"starts": 0.0, "wins": 0.0, "top3": 0.0, "exp_wins": 0.0, "exp_top3": 0.0}
                )
                rec["starts"] += 1.0
                rec["wins"] += 1.0 if pos == 1 else 0.0
                rec["top3"] += 1.0 if pos <= 3 else 0.0
                rec["exp_wins"] += mkt_p
                rec["exp_top3"] += exp_t3_approx

            if sire:
                sr = self.sire_stats.setdefault(
                    sire,
                    {
                        "starts": 0.0, "top3": 0.0, "exp_top3": 0.0,
                        "sprint_starts": 0.0, "sprint_top3": 0.0, "sprint_exp_top3": 0.0,
                        "stay_starts": 0.0, "stay_top3": 0.0, "stay_exp_top3": 0.0,
                        "wet_starts": 0.0, "wet_top3": 0.0, "wet_exp_top3": 0.0,
                    },
                )
                hit3 = 1.0 if pos <= 3 else 0.0
                sr["starts"] += 1.0; sr["top3"] += hit3; sr["exp_top3"] += exp_t3_approx
                if dist_m <= 1200:
                    sr["sprint_starts"] += 1.0; sr["sprint_top3"] += hit3; sr["sprint_exp_top3"] += exp_t3_approx
                elif dist_m >= 1600:
                    sr["stay_starts"] += 1.0; sr["stay_top3"] += hit3; sr["stay_exp_top3"] += exp_t3_approx
                if wet_pos >= 0.40:
                    sr["wet_starts"] += 1.0; sr["wet_top3"] += hit3; sr["wet_exp_top3"] += exp_t3_approx

            if not h_code:
                continue

            rank_score = ((n_field + 1.0) / 2.0 - pos) / max(2.0, n_field / 2.0)
            margin_score = max(-1.5, min(1.0, (3.2 - beaten_l) / 4.2))
            sec_bonus = max(-0.4, min(0.4, float(par_diff or 0.0) * 0.45))
            obs_perf = 0.58 * rank_score + 0.32 * margin_score + 0.10 * sec_bonus + max(0.0, cen_b * 0.45)

            prev = self.horses.get(h_code) or {
                "mu_base": 0.0, "beta_dist": 0.0, "delta_hv": 0.0, "delta_awt": 0.0, "delta_wet": 0.0,
                "sigma": 1.15, "starts": 0, "last_date": race_date,
                "last_dist": dist_m, "last_surface": surface, "last_trainer": trainer,
                "last_rating": float(o.get("rating", 60.0) or 60.0),
            }
            mu_b = float(prev.get("mu_base", prev.get("mu", 0.0)))
            b_d = float(prev.get("beta_dist", 0.0))
            d_hv = float(prev.get("delta_hv", 0.0))
            d_awt = float(prev.get("delta_awt", 0.0))
            d_wet = float(prev.get("delta_wet", 0.0))
            mu_prev = mu_b + b_d * dist_norm + d_hv * is_hv + d_awt * is_awt + d_wet * wet_pos

            var_prev = min(1.75, float(prev.get("sigma", 1.15)) ** 2 + 0.03)
            var_obs = 0.62
            kalman_k = var_prev / (var_prev + var_obs)
            expected_perf = max(-1.2, min(1.2, (mu_prev - field_mean_mu) * 0.72))
            innov = obs_perf - expected_perf

            mu_b_new = max(-2.2, min(2.2, mu_b + kalman_k * 0.84 * innov))
            b_d_new = max(-0.75, min(0.75, 0.96 * b_d + kalman_k * 0.28 * dist_norm * innov))
            d_hv_new = max(-0.65, min(0.65, (0.97 * d_hv + kalman_k * 0.25 * innov) if is_hv > 0.5 else 0.98 * d_hv))
            d_awt_new = max(-0.75, min(0.75, (0.97 * d_awt + kalman_k * 0.30 * innov) if is_awt > 0.5 else 0.98 * d_awt))
            d_wet_new = max(-0.70, min(0.70, (0.97 * d_wet + kalman_k * 0.35 * wet_pos * innov) if wet_pos >= 0.35 else 0.99 * d_wet))
            sigma_new = max(0.28, math.sqrt((1.0 - kalman_k) * var_prev))

            self.horses[h_code] = {
                "mu_base": round(mu_b_new, 4),
                "beta_dist": round(b_d_new, 4),
                "delta_hv": round(d_hv_new, 4),
                "delta_awt": round(d_awt_new, 4),
                "delta_wet": round(d_wet_new, 4),
                "mu": round(mu_b_new, 4),
                "sigma": round(sigma_new, 4),
                "starts": int(prev.get("starts", 0)) + 1,
                "last_date": race_date or prev.get("last_date", ""),
                "last_dist": dist_m,
                "last_surface": surface,
                "last_trainer": trainer or prev.get("last_trainer", ""),
                "last_rating": float(o.get("rating", prev.get("last_rating", 60.0)) or 60.0),
                "sire": sire or prev.get("sire", ""),
            }

            race_surf_tag, race_dist_band = _surf_dist_bucket(surface, dist_m)
            if par_diff is not None or f400_diff is not None or abs(g_loss) > 0.01:
                hist = self.horse_sectionals.setdefault(h_code, [])
                p_clip = max(-1.20, min(1.20, float(par_diff or 0.0)))
                f_clip = max(-1.20, min(1.20, float(f400_diff or 0.0)))
                hist.insert(
                    0,
                    {
                        "par_diff": round(p_clip, 4),
                        "first400_diff": round(f_clip, 4),
                        "ground_loss": round(g_loss, 4),
                        "s": race_surf_tag,
                        "b": race_dist_band,
                    },
                )
                del hist[6:]

            sf_val = o.get("variant_speed_fig")
            if sf_val is not None:
                sf_list = self.horse_speed_figs.setdefault(h_code, [])
                sf_list.insert(
                    0,
                    {
                        "v": round(max(-1.25, min(1.25, float(sf_val))), 4),
                        "s": race_surf_tag,
                        "b": race_dist_band,
                    },
                )
                del sf_list[6:]

        # ---- V4.1 extended entity & horse updates ----
        curr_cr = parse_class_rank(str(race_meta.get("race_class") or ""))
        race_surf_tag_v4, race_dist_band_v4 = _surf_dist_bucket(surface, dist_m)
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
                cd_key = f"{hc}|{venue_code}|{race_surf_tag_v4}|{race_dist_band_v4}"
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

                rel_mkt = max(-3.0, min(2.5, math.log(max(1e-4, mkt_p)) - log_unif))
                if hc in self.horse_prev_mkt_ema:
                    self.horse_prev_mkt_ema[hc] = round(0.65 * self.horse_prev_mkt_ema[hc] + 0.35 * rel_mkt, 4)
                else:
                    self.horse_prev_mkt_ema[hc] = round(rel_mkt, 4)

                abs_sf = o.get("abs_speed_fig")
                if abs_sf is not None:
                    al = self.horse_abs_sf.setdefault(hc, [])
                    al.insert(0, round(max(-2.5, min(2.5, float(abs_sf))), 4))
                    del al[5:]

                if race_date:
                    rd = self.horse_run_dates.setdefault(hc, [])
                    if race_date not in rd:
                        rd.insert(0, race_date)
                    del rd[6:]

                if race_meta.get("race_class"):
                    self.last_class_rank[hc] = curr_cr


# ---------------------------------------------------------------------------
# 2. Permutation-Equivariant 2-Head Set Attention (Decoupled AdamW Backprop)
# ---------------------------------------------------------------------------
class SetCrossHorseAttention:
    def __init__(self, weights_dict: Optional[Dict[str, Any]] = None, d_in: int = 10) -> None:
        self.d_in = int(d_in)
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
        # Head 0: early speed + barrier draw + narrow track + first-400m split collision
        self.Wq[0][0, 0] = 1.1; self.Wq[0][1, 1] = 0.85; self.Wq[0][2, 2] = -0.55; self.Wq[0][3, 3] = 0.75
        self.Wk[0][0, 0] = 1.1; self.Wk[0][1, 1] = 0.80; self.Wk[0][2, 2] = -0.55; self.Wk[0][3, 3] = 0.70
        self.Wv[0][0, 0] = 0.9; self.Wv[0][1, 1] = 0.65; self.Wv[0][5, 2] = 0.55; self.Wv[0][6, 3] = -0.45
        if self.d_in >= 10:
            self.Wq[0][8, 0] = 0.55; self.Wk[0][8, 0] = 0.55; self.Wv[0][8, 0] = 0.45
        # Head 1: class/ability matchup + closing pace + weight + going wetness interaction
        self.Wq[1][4, 0] = 0.95; self.Wq[1][5, 1] = 0.95; self.Wq[1][6, 2] = 0.85; self.Wq[1][7, 3] = 0.45
        self.Wk[1][4, 0] = 0.85; self.Wk[1][5, 1] = 1.00; self.Wk[1][0, 2] = -0.75; self.Wk[1][7, 3] = 0.40
        self.Wv[1][4, 0] = 0.75; self.Wv[1][5, 1] = 0.85; self.Wv[1][0, 2] = -0.65; self.Wv[1][6, 3] = 0.75
        if self.d_in >= 10:
            self.Wq[1][9, 3] = 0.35; self.Wk[1][9, 3] = 0.35; self.Wv[1][9, 3] = 0.30
        self.w_out = np.array([-0.16, -0.06, -0.08, 0.12, 0.10, -0.09, 0.08, 0.12], dtype=np.float64)
        self.scale = 0.25

    def export_dict(self) -> Dict[str, Any]:
        return {
            "d_in": int(self.d_in),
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
        if self.Wq:
            self.n_heads = len(self.Wq)
            self.d_in = int(self.Wq[0].shape[0])
            self.d_k = int(self.Wq[0].shape[1])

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
        if tokens.shape[1] != self.d_in:
            if tokens.shape[1] > self.d_in:
                tokens = tokens[:, : self.d_in]
            else:
                tokens = np.pad(tokens, ((0, 0), (0, self.d_in - tokens.shape[1])), mode="constant")

        eye_mask = np.eye(n, dtype=np.float64) * (-1e9)
        inv_sqrt_dk = 1.0 / math.sqrt(self.d_k)
        qs, ks, vs, attns, ctxs = [], [], [], [], []
        speed_energies = []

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
            sp_idx = [0, 8] if self.d_in >= 9 else [0]
            e_h = float(np.sum(np.abs(self.Wq[h][sp_idx, :]))) + 0.05
            speed_energies.append(e_h)

        # Multi-head early congestion weighted by each head's learned coupling to early gate/first-400m speed
        e_arr = np.asarray(speed_energies, dtype=np.float64)
        e_weights = e_arr / max(1e-8, float(np.sum(e_arr)))
        raw_cong = np.zeros(n, dtype=np.float64)
        for h in range(self.n_heads):
            raw_cong += float(e_weights[h]) * (attns[h] @ tokens[:, 0])
        early_cong = np.clip(raw_cong, -2.5, 2.5)

        concat_ctx = np.concatenate(ctxs, axis=1)
        z = concat_ctx @ self.w_out
        t = np.tanh(z)
        s_raw = self.scale * t
        s_attn = s_raw - float(np.mean(s_raw))
        cache = {"tokens": tokens, "qs": qs, "ks": ks, "vs": vs, "attns": attns, "concat_ctx": concat_ctx, "t": t}
        return s_attn, early_cong, cache

    def forward(self, tokens: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        s_attn, early_cong, _ = self.forward_with_cache(tokens)
        return s_attn, early_cong

    def backward_from_d_s_attn(self, d_s_attn: np.ndarray, cache: Dict[str, Any]) -> np.ndarray:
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
        d_concat = np.outer(d_z, self.w_out)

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

    def fit_analytical_adamw(
        self,
        train_items: List[Dict[str, Any]],
        val_items: Optional[List[Dict[str, Any]]] = None,
        epochs: int = 22,
        lr: float = 0.008,
        weight_decay: float = 0.0015,
    ) -> Dict[str, Any]:
        """
        Trains SetCrossHorseAttention using Exact Analytical Backprop + Decoupled AdamW
        so weights never collapse to 0 like coupled L2+Adam! Tracks Val Plackett-Luce loss.
        """
        if not train_items:
            return {"best_epoch": 0, "val_pl": 0.0}
        theta = self.get_param_vector()
        m = np.zeros_like(theta)
        v = np.zeros_like(theta)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        rng = np.random.default_rng(101)
        n_train = len(train_items)

        def eval_pl(items_list: List[Dict[str, Any]]) -> Tuple[float, float]:
            tot = 0.0
            stds = []
            for item in items_list:
                s_attn, _ = self.forward(item["tokens"])
                stds.append(float(np.std(s_attn)))
                base_f = 0.65 * item["X"][:, 2] + 0.55 * item["X"][:, 4] + 0.30 * item["X"][:, 5]
                lr_v, _, _ = PlackettLuceGBDT.plackett_luce_grad_hess(base_f + s_attn, item["ord_idx"], top_k=3)
                tot += lr_v
            return tot / max(1, len(items_list)), float(np.mean(stds)) if stds else 0.0

        best_val = float("inf")
        best_theta = theta.copy()
        best_ep = 0
        if val_items:
            best_val, _ = eval_pl(val_items)

        t_step = 0
        for ep in range(epochs):
            perm = rng.permutation(n_train)
            for b_start in range(0, n_train, 64):
                batch_idx = perm[b_start : b_start + 64]
                self.set_param_vector(theta)
                grad_accum = np.zeros_like(theta)
                for i_r in batch_idx:
                    item = train_items[i_r]
                    s_attn, _, cache = self.forward_with_cache(item["tokens"])
                    base_f = 0.65 * item["X"][:, 2] + 0.55 * item["X"][:, 4] + 0.30 * item["X"][:, 5]
                    _, g_pl, _ = PlackettLuceGBDT.plackett_luce_grad_hess(base_f + s_attn, item["ord_idx"], top_k=3)
                    grad_accum += self.backward_from_d_s_attn(g_pl, cache)
                grad_avg = grad_accum / max(1, len(batch_idx))

                t_step += 1
                m = beta1 * m + (1.0 - beta1) * grad_avg
                v = beta2 * v + (1.0 - beta2) * (grad_avg ** 2)
                m_hat = m / (1.0 - beta1 ** t_step)
                v_hat = v / (1.0 - beta2 ** t_step)

                # True Decoupled AdamW: gentle decay ONLY toward zero without gradient-norm distortion; keep scale un-decayed
                decay_mask = np.ones_like(theta)
                decay_mask[-1] = 0.0
                theta = theta * (1.0 - lr * weight_decay * decay_mask) - lr * m_hat / (np.sqrt(v_hat) + eps)
                theta[-1] = float(np.clip(theta[-1], 0.18, 0.55))

            self.set_param_vector(theta)
            if val_items:
                v_pl, v_std = eval_pl(val_items)
                if v_pl < best_val - 1e-5 and v_std >= 0.015:
                    best_val = v_pl
                    best_theta = theta.copy()
                    best_ep = ep + 1

        if val_items:
            self.set_param_vector(best_theta)
        else:
            self.set_param_vector(theta)
        tr_pl, tr_std = eval_pl(train_items[:80])
        return {"best_epoch": best_ep, "val_pl": round(best_val, 5) if val_items else round(tr_pl, 5), "out_std": round(tr_std, 4)}


# ---------------------------------------------------------------------------
# 3. Listwise Plackett-Luce GBDT (With Constant / Noise Feature Guard)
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
    def _eval_node_mask(node: Dict[str, Any], x: np.ndarray, idx_mask: np.ndarray, out: np.ndarray) -> None:
        if "leaf" in node:
            out[idx_mask] = node["leaf"]
            return
        col = x[:, node["feat"]]
        thr = node["thresh"]
        left_m = idx_mask & (col <= thr)
        right_m = idx_mask & (~(col <= thr))
        if np.any(left_m):
            PlackettLuceGBDT._eval_node_mask(node["left"], x, left_m, out)
        if np.any(right_m):
            PlackettLuceGBDT._eval_node_mask(node["right"], x, right_m, out)

    @staticmethod
    def _predict_tree_batch(tree: Dict[str, Any], x: np.ndarray) -> np.ndarray:
        n = x.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        out = np.empty(n, dtype=np.float64)
        PlackettLuceGBDT._eval_node_mask(tree, x, np.ones(n, dtype=bool), out)
        return out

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
        cand_feats: List[int],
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

        orig_feat = int(cand_feats[best_local_f])
        thresh = float(feat_edges[best_local_f][best_bin])
        left_m = xb_node[:, best_local_f] <= best_bin
        right_m = ~left_m
        return {
            "feat": orig_feat,
            "thresh": round(thresh, 6),
            "left": self._fit_tree_binned(
                xb_node[left_m], g_node[left_m], h_node[left_m],
                feat_edges, feat_subset, cand_feats, depth + 1, max_depth, min_child_hess, l2_reg,
            ),
            "right": self._fit_tree_binned(
                xb_node[right_m], g_node[right_m], h_node[right_m],
                feat_edges, feat_subset, cand_feats, depth + 1, max_depth, min_child_hess, l2_reg,
            ),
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
        n_trees: int = 65,
        max_depth: int = 3,
        learning_rate: float = 0.075,
        l2_reg: float = 28.0,
        min_child_hess: float = 12.0,
        subsample: float = 0.85,
        colsample: float = 0.75,
        max_bins: int = 24,
        beta_mkt: float = 0.0,
        seed: int = 42,
        init_train_scores: Optional[List[np.ndarray]] = None,
        init_val_scores: Optional[List[np.ndarray]] = None,
        early_stop_rounds: int = 16,
    ) -> Dict[str, Any]:
        rng = np.random.default_rng(seed)
        self.beta_mkt = float(beta_mkt)
        self.learning_rate = float(learning_rate)
        self.trees = []

        if not train_races:
            return {"best_trees": 0, "train_win_ll": 0.0, "val_win_ll": 0.0}

        n_feats = train_races[0][0].shape[1]
        cand_feats_raw = list(V3_GBDT_FEATURE_INDICES) if n_feats == NUM_V3_FEATURES else list(range(n_feats))
        X_full = np.vstack([r[0] for r in train_races])
        active_feats: List[int] = []
        feat_edges: List[np.ndarray] = []
        xb_cols: List[np.ndarray] = []
        qs = np.linspace(1.0 / max_bins, 1.0 - 1.0 / max_bins, max_bins - 1)
        for f in cand_feats_raw:
            col = X_full[:, f]
            # Strict Noise-Feature Guard: never split on constant or floating-point dust
            if float(np.ptp(col)) < 1e-4:
                continue
            edges = np.unique(np.quantile(col, qs))
            if edges.size == 0:
                continue
            active_feats.append(f)
            feat_edges.append(edges)
            xb_cols.append(np.digitize(col, edges, right=True).astype(np.uint8))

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

        if init_train_scores is not None and len(init_train_scores) == len(train_races):
            train_scores = [self.beta_mkt * r[1].copy() + np.asarray(init_train_scores[i], dtype=np.float64) for i, r in enumerate(train_races)]
        else:
            train_scores = [self.beta_mkt * r[1].copy() for r in train_races]
        if init_val_scores is not None and val_races and len(init_val_scores) == len(val_races):
            val_scores = [self.beta_mkt * r[1].copy() + np.asarray(init_val_scores[i], dtype=np.float64) for i, r in enumerate(val_races)]
        else:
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
                _, g_r, h_r = self.plackett_luce_grad_hess(train_scores[idx_r], ord_idx, top_k=3)
                g_all[s0:s1] = g_r
                h_all[s0:s1] = h_r
                row_mask[s0:s1] = True

            if not np.any(row_mask):
                continue
            feat_sub = rng.choice(all_feat_idx, size=n_col_pick, replace=False) if n_col_pick < n_active else all_feat_idx
            tree = self._fit_tree_binned(
                xb_all[row_mask], g_all[row_mask], h_all[row_mask],
                feat_edges, feat_sub, active_feats, 0, max_depth, min_child_hess, l2_reg,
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

        base_t = init_train_scores if (init_train_scores is not None and len(init_train_scores) == len(train_races)) else [0.0] * len(train_races)
        return {
            "best_trees": len(self.trees),
            "train_win_ll": round(eval_win_ll(train_races, [self.beta_mkt * r[1] + base_t[idx_r] + self.predict_residual(r[0]) for idx_r, r in enumerate(train_races)]), 5),
            "val_win_ll": round(best_val_ll, 5) if val_races else 0.0,
        }


# ---------------------------------------------------------------------------
# 3B. Online Microstructure & Barrier Trial Calibration Head (Incremental Per-Race SGD)
# ---------------------------------------------------------------------------
class OnlineMicrostructureHead:
    """
    Separate online Plackett-Luce linear calibration head operating strictly on
    live-only microstructure & pre-race fitness columns (`trial_edge`, `odds_velocity`, `cross_pool_ratio - 1.0`),
    with unified training & serving scale factor so online SGD matches Stage-2 logits.
    """

    DEFAULT_WEIGHTS: Tuple[float, float, float] = (0.24, 0.20, 0.22)
    MICRO_SCALE: float = 0.28

    def __init__(self, state_dict: Optional[Dict[str, Any]] = None) -> None:
        self.w = np.array(self.DEFAULT_WEIGHTS, dtype=np.float64)
        self.bias_center = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.n_updates: int = 0
        if state_dict:
            self.load_dict(state_dict)

    def export_dict(self) -> Dict[str, Any]:
        return {
            "w": [round(float(x), 5) for x in self.w.tolist()],
            "n_updates": int(self.n_updates),
        }

    def load_dict(self, d: Dict[str, Any]) -> None:
        raw_w = d.get("w")
        if isinstance(raw_w, (list, tuple)) and len(raw_w) == 3:
            self.w = np.clip(np.asarray(raw_w, dtype=np.float64), -0.25, 0.85)
        self.n_updates = int(d.get("n_updates", 0))

    def effective_scale(self) -> float:
        cold_scale = min(1.0, 0.55 + 0.045 * min(10, self.n_updates))
        return cold_scale * self.MICRO_SCALE

    def extract_matrix(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float64)
        m = X[:, LIVE_MICRO_INDICES].astype(np.float64) - self.bias_center[None, :]
        # Zero out cold-start non-informative dimensions cleanly & clip cross-pool outliers
        m[:, 0] = np.clip(m[:, 0], -0.40, 0.60)
        m[:, 1] = np.clip(m[:, 1], -0.60, 0.70)
        m[:, 2] = np.clip(m[:, 2], -0.40, 0.65)
        return m

    def predict_residual(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        Xm = self.extract_matrix(X)
        raw = (Xm @ self.w) * self.effective_scale()
        return raw - float(np.mean(raw))

    def update_race(
        self,
        X: np.ndarray,
        base_logits: np.ndarray,
        ord_idx: np.ndarray,
        lr: float = 0.06,
        l2_anchor: float = 0.05,
        has_dead_heat: bool = False,
    ) -> None:
        if X.shape[0] < 3 or len(ord_idx) < 3 or has_dead_heat:
            return
        Xm = self.extract_matrix(X)
        if float(np.sum(np.abs(Xm))) < 1e-6:
            return
        eff_mult = self.effective_scale()
        scores = base_logits + (Xm @ self.w) * eff_mult
        _, g_pl, _ = PlackettLuceGBDT.plackett_luce_grad_hess(scores, ord_idx, top_k=3)
        grad_w = (Xm.T @ g_pl) * eff_mult
        prior_w = np.array(self.DEFAULT_WEIGHTS, dtype=np.float64)
        w_new = (1.0 - l2_anchor) * (self.w - lr * np.clip(grad_w, -1.0, 1.0)) + l2_anchor * prior_w
        self.w = np.clip(w_new, 0.0, 0.85)
        self.n_updates += 1


# ---------------------------------------------------------------------------
# 4. Dual-Factor (Z_pace + Z_rail) Correlated + Antithetic 20,000 Monte Carlo
# ---------------------------------------------------------------------------
def run_heteroscedastic_monte_carlo(
    race_id: str,
    horse_nos: List[int],
    win_probs: List[float],
    sigmas: List[float],
    skews: Optional[List[float]] = None,
    pace_loadings: Optional[List[float]] = None,
    rail_loadings: Optional[List[float]] = None,
    n_sims: int = 20000,
    place_pays_three: bool = True,
    return_paths: bool = False,
    place_temp_damp: Optional[float] = None,
    place2_temp_damp: float = 0.84,
    place3_temp_damp: float = 0.74,
) -> Dict[str, Any]:
    """
    Dual-Factor Heteroscedastic Monte Carlo using Antithetic Variates + Dual Lo-Bacon-Shone Placement Entropy:
      Winner (1st):     argmax_i (mu_lat[i] + noise[m, i])
      2nd Place:        argmax_{i != c1} (place2_temp_damp * mu_lat[i] + noise[m, i])  [coupled to theta_2]
      3rd Place:        argmax_{i not in (c1,c2)} (place3_temp_damp * mu_lat[i] + noise[m, i]) [coupled to theta_3]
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
    lam_p = np.clip(np.asarray(pace_loadings, dtype=np.float64), -0.55, 0.55) if pace_loadings else np.zeros(n, dtype=np.float64)
    lam_r = np.clip(np.asarray(rail_loadings, dtype=np.float64), -0.45, 0.45) if rail_loadings else np.zeros(n, dtype=np.float64)

    digest = hashlib.md5(race_id.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)

    half_n = max(1000, n_sims // 2)
    eff_sims = half_n * 2

    u_half = np.clip(rng.random((half_n, n)), 1e-8, 1.0 - 1e-8)
    u_full = np.vstack([u_half, 1.0 - u_half])
    gumbel_eps = -np.log(-np.log(u_full))

    z_half = rng.standard_normal((half_n, n))
    z_norm = np.vstack([z_half, -z_half])
    skew_shock = np.where(z_norm > 0, z_norm * (1.0 + sk_arr), z_norm * (1.0 - 0.35 * np.maximum(0.0, sk_arr)))
    skew_shock = skew_shock - np.mean(skew_shock, axis=0, keepdims=True)

    zp_half = rng.standard_normal((half_n, 1))
    z_pace = np.vstack([zp_half, -zp_half])
    zr_half = rng.standard_normal((half_n, 1))
    z_rail = np.vstack([zr_half, -zr_half])

    noise = (
        (0.74 * gumbel_eps + 0.26 * skew_shock) * scale[None, :]
        + (z_pace @ lam_p[None, :])
        + (z_rail @ lam_r[None, :])
    )

    mu = np.log(p_target)
    for _ in range(5):
        scores = mu[None, :] + noise
        winners = np.argmax(scores, axis=1)
        counts = np.bincount(winners, minlength=n).astype(np.float64)
        sim_p1 = np.clip(counts / float(eff_sims), 0.5 / eff_sims, 0.99)
        mu += 0.72 * (np.log(p_target) - np.log(sim_p1))
        mu -= float(np.mean(mu))

    scores_win = mu[None, :] + noise
    c1 = np.argmax(scores_win, axis=1)

    p2_damp = min(1.0, max(0.55, float(place_temp_damp if place_temp_damp is not None else place2_temp_damp)))
    p3_damp = min(1.0, max(0.50, float(place_temp_damp * 0.90 if place_temp_damp is not None else place3_temp_damp)))
    sim_idx = np.arange(eff_sims)

    scores_rem2 = (p2_damp * mu)[None, :] + noise
    scores_rem2[sim_idx, c1] = -1e9
    c2 = np.argmax(scores_rem2, axis=1)

    if n >= 3:
        scores_rem3 = (p3_damp * mu)[None, :] + noise
        scores_rem3[sim_idx, c1] = -1e9
        scores_rem3[sim_idx, c2] = -1e9
        c3 = np.argmax(scores_rem3, axis=1)
        top_ordered = np.column_stack([c1, c2, c3])
    else:
        c3 = None
        top_ordered = np.column_stack([c1, c2])

    first_counts = np.bincount(c1, minlength=n).astype(np.float64) / float(eff_sims)
    second_counts = np.bincount(c2, minlength=n).astype(np.float64) / float(eff_sims)
    third_counts = (
        np.bincount(c3, minlength=n).astype(np.float64) / float(eff_sims)
        if c3 is not None
        else np.zeros(n, dtype=np.float64)
    )

    place_probs: Dict[int, float] = {}
    for idx, h_no in enumerate(horse_nos):
        p_pl = float(first_counts[idx] + second_counts[idx] + (third_counts[idx] if (place_pays_three and c3 is not None) else 0.0))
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

    out_dict: Dict[str, Any] = {
        "place_probs": place_probs,
        "qin_probs": qin_probs,
        "qpl_probs": qpl_probs,
        "fct_probs": fct_probs,
        "tri_probs": tri_probs,
        "second_probs": [float(x) for x in second_counts],
        "third_probs": [float(x) for x in third_counts],
    }
    if return_paths:
        out_dict["mc_paths"] = {
            "horse_nos": list(horse_nos),
            "c1": c1.astype(np.uint8),
            "c2": c2.astype(np.uint8),
            "c3": c3.astype(np.uint8) if (place_pays_three and c3 is not None) else None,
        }
    return out_dict


def optimize_portfolio_kelly(
    mc_paths: Optional[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    bankroll: float,
    kelly_frac: float,
    max_race_budget: float,
    min_bet_unit: float = 10.0,
    small_bankroll_floor_trigger: Optional[float] = None,
) -> List[float]:
    """
    Simultaneous Multi-Pool Portfolio Kelly Optimizer over 20,000 exact Monte Carlo rank paths (c1, c2, c3).
    Solves: max_{f >= 0, sum f <= budget_pct} (1/M) * sum log(1 + sum_k f_k * R_{m,k})
    via Projected Gradient Ascent, automatically reducing stakes when WIN/PLA/QIN/QPL/FCT/TRI overlap
    on the same contenders rather than using hardcoded overlap penalties.
    """
    k_cnt = len(candidates)
    if k_cnt == 0 or bankroll <= 0.0:
        return []
    fallback = [min(float(c.get("cap_hkd", max_race_budget)), max(0.0, float(c.get("single_kelly_hkd", 0.0)))) for c in candidates]
    if not mc_paths or mc_paths.get("c1") is None:
        return fallback

    horse_nos = list(mc_paths.get("horse_nos") or [])
    idx_by_no = {int(h): i for i, h in enumerate(horse_nos)}
    c1 = np.asarray(mc_paths["c1"], dtype=np.int32)
    c2 = np.asarray(mc_paths["c2"], dtype=np.int32)
    c3_raw = mc_paths.get("c3")
    c3 = np.asarray(c3_raw, dtype=np.int32) if c3_raw is not None else None
    m_sims = len(c1)
    if m_sims < 100 or not idx_by_no:
        return fallback

    R = np.full((m_sims, k_cnt), -1.0, dtype=np.float64)
    caps_pct = np.zeros(k_cnt, dtype=np.float64)

    for k, cand in enumerate(candidates):
        ptype = str(cand.get("pool_type") or "")
        s_key = str(cand.get("selection_key") or "")
        odds = max(1.05, float(cand.get("odds") or 2.0))
        cap_hkd = min(max_race_budget, float(cand.get("cap_hkd", max_race_budget)))
        caps_pct[k] = max(0.0, cap_hkd / bankroll)
        nos = [idx_by_no.get(int(x), -1) for x in s_key.replace(">", "-").replace(",", "-").split("-") if x.strip().isdigit()]
        if not nos or any(x < 0 for x in nos):
            continue

        if ptype == "WIN" and len(nos) == 1:
            hit = c1 == nos[0]
        elif ptype == "PLACE" and len(nos) == 1:
            i0 = nos[0]
            hit = (c1 == i0) | (c2 == i0) | (c3 == i0) if c3 is not None else ((c1 == i0) | (c2 == i0))
        elif ptype == "QUINELLA" and len(nos) == 2:
            a, b = nos[0], nos[1]
            hit = ((c1 == a) & (c2 == b)) | ((c1 == b) & (c2 == a))
        elif ptype == "PLACE_QUINELLA" and len(nos) == 2 and c3 is not None:
            a, b = nos[0], nos[1]
            has_a = (c1 == a) | (c2 == a) | (c3 == a)
            has_b = (c1 == b) | (c2 == b) | (c3 == b)
            hit = has_a & has_b
        elif ptype == "FORECAST" and len(nos) == 2:
            hit = (c1 == nos[0]) & (c2 == nos[1])
        elif ptype == "TRIO" and len(nos) == 3 and c3 is not None:
            a, b, c = nos[0], nos[1], nos[2]
            has_a = (c1 == a) | (c2 == a) | (c3 == a)
            has_b = (c1 == b) | (c2 == b) | (c3 == b)
            has_c = (c1 == c) | (c2 == c) | (c3 == c)
            hit = has_a & has_b & has_c
        else:
            hit = np.zeros(m_sims, dtype=bool)
        R[hit, k] = odds - 1.0

    # Full-covariance second-order damped Newton Projected Ascent over 20,000 simulated paths
    eff_scale = max(0.10, min(0.65, float(kelly_frac)))
    total_cap_full = min(0.65, (max_race_budget / bankroll) / max(0.10, eff_scale))
    f_caps = np.array(
        [caps_pct[k] / max(0.10, eff_scale) * math.sqrt(max(0.25, float(candidates[k].get("pool_mult", 1.0)))) for k in range(k_cnt)],
        dtype=np.float64,
    )
    # Initialize at clipped diagonal variance Kelly estimate
    mean_r = np.mean(R, axis=0)
    var_r = np.maximum(0.05, np.mean(R * R, axis=0))
    f = np.clip((mean_r / var_r) * 0.5, 0.0, f_caps)
    if np.sum(f) > total_cap_full and np.sum(f) > 0:
        f *= total_cap_full / float(np.sum(f))

    eye_ridge = np.eye(k_cnt, dtype=np.float64) * 0.04
    for it in range(28):
        wealth = np.maximum(0.10, 1.0 + R @ f)
        r_scaled = R / wealth[:, None]
        grad = np.mean(r_scaled, axis=0)
        hess_cov = (r_scaled.T @ r_scaled) / float(m_sims) + eye_ridge
        try:
            step = np.linalg.solve(hess_cov, grad)
        except np.linalg.LinAlgError:
            step = grad / np.maximum(0.08, np.diag(hess_cov))
        damp = 0.50 if it < 10 else 0.30
        f = f + damp * step
        f = np.clip(f, 0.0, f_caps)
        s_f = float(np.sum(f))
        if s_f > total_cap_full and s_f > 0:
            f *= total_cap_full / s_f

    # Proportional portfolio scaling preserves exact optimal Kelly weights across all pools
    # before rounding to 10-HKD bet units (fixes greedy sequential truncation bias).
    raw_stakes: List[float] = []
    for k, cand in enumerate(candidates):
        raw_hkd = bankroll * float(f[k]) * eff_scale
        cap_hkd = float(cand.get("cap_hkd", max_race_budget))
        raw_stakes.append(min(cap_hkd, max(0.0, raw_hkd)))

    total_raw = sum(raw_stakes)
    if total_raw > max_race_budget > 0.0:
        budget_scale = max_race_budget / total_raw
        raw_stakes = [s * budget_scale for s in raw_stakes]

    stakes: List[float] = []
    promoted_flags: List[bool] = []
    for s in raw_stakes:
        rounded = round(s, -1)
        if rounded >= min_bet_unit:
            stakes.append(rounded)
            promoted_flags.append(False)
        elif (
            small_bankroll_floor_trigger is not None
            and bankroll < 10000.0
            and s >= float(small_bankroll_floor_trigger)
        ):
            stakes.append(min_bet_unit)
            promoted_flags.append(True)
        else:
            stakes.append(0.0)
            promoted_flags.append(False)

    # Drop promoted small-bankroll floor bets in ascending raw-stake order first if total exceeds race budget
    if sum(stakes) > max_race_budget > 0.0 and any(promoted_flags):
        promo_indices = sorted(
            [i for i, is_p in enumerate(promoted_flags) if is_p],
            key=lambda i: raw_stakes[i],
        )
        for idx_p in promo_indices:
            if sum(stakes) <= max_race_budget:
                break
            stakes[idx_p] = 0.0

    # Trim residual rounding overflow (>= 10 HKD above max_race_budget) from largest tickets smoothly
    overflow = sum(stakes) - max_race_budget
    if overflow > 0.0:
        for idx_o in sorted(range(len(stakes)), key=lambda i: stakes[i], reverse=True):
            if overflow <= 0.0:
                break
            if stakes[idx_o] > min_bet_unit:
                trim = min(stakes[idx_o] - min_bet_unit, math.ceil(overflow / 10.0) * 10.0)
                stakes[idx_o] = round(stakes[idx_o] - trim, -1)
                overflow -= trim
    return stakes
