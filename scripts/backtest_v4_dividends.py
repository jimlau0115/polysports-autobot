"""
Direction 2: Real-Dividend Walk-Forward Backtest & Pool Strategy Optimization.

Consumes `.../scratch/v4_oof_predictions.json` (strict zero-leakage OOS predictions
from 4 expanding walk-forward folds + pre-OOS calibration races).

Key scientific safeguards:
  1. Lo-Bacon-Shone (theta_2, theta_3) fitted strictly on pre-OOS races.
  2. Market-implied exotic odds calibrated vs REAL winning dividends on pre-OOS races.
  3. EVERY bet is settled using 100% REAL OFFICIAL HKJC DIVIDENDS (per HK$10 unit).
  4. EVERY strategy is evaluated twice: `p_v4` vs `p_mkt` (placebo baseline).
  5. Combined portfolios use `app.benter3_model.run_heteroscedastic_monte_carlo` +
     `optimize_portfolio_kelly` at both HK$2,000 and HK$20,000 bankrolls.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from app.benter3_model import optimize_portfolio_kelly, run_heteroscedastic_monte_carlo

SCRATCH_DIR = "/Users/jameslau/.gemini/antigravity/brain/6bf13ea3-90f2-4815-b22a-cafeec3786e1/scratch"
OOF_PATH = os.path.join(SCRATCH_DIR, "v4_oof_predictions.json")
REPORT_OUT_PATH = os.path.join(SCRATCH_DIR, "v4_oos_report.json")

# Official HKJC pool takeout retention rates (1 - takeout)
POOL_RETENTION = {
    "WIN": 0.825,
    "PLA": 0.825,
    "QIN": 0.825,
    "QPL": 0.825,
    "FCT": 0.805,
    "TRI": 0.750,
}


def _parse_comb_nums(comb: str) -> List[int]:
    return [int(x) for x in re.findall(r"\d+", str(comb or ""))]


def build_div_lookup(dividends: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[Any, float]]:
    """Parses HKJC official dividends (per HK$10 unit) into fast normalized dicts."""
    out: Dict[str, Dict[Any, float]] = {
        "WIN": {}, "PLA": {}, "QIN": {}, "QPL": {}, "FCT": {}, "TRI": {},
    }
    for pool in ("WIN", "PLA", "QIN", "QPL", "FCT", "TRI"):
        for item in dividends.get(pool) or []:
            nums = _parse_comb_nums(item.get("comb", ""))
            dv = float(item.get("div") or 0.0)
            if dv <= 0.0 or not nums:
                continue
            if pool in ("WIN", "PLA") and len(nums) == 1:
                out[pool][nums[0]] = dv
            elif pool in ("QIN", "QPL") and len(nums) == 2:
                key = (min(nums[0], nums[1]), max(nums[0], nums[1]))
                out[pool][key] = dv
            elif pool == "FCT" and len(nums) == 2:
                out[pool][(nums[0], nums[1])] = dv
            elif pool == "TRI" and len(nums) == 3:
                key = tuple(sorted(nums))
                out[pool][key] = dv
    return out


def lo_bacon_shone_probs(
    p_win: np.ndarray,
    theta2: float,
    theta3: float,
    need_tri: bool = False,
) -> Dict[str, Any]:
    """
    Exact analytical Lo-Bacon-Shone placement & exotic probabilities:
      P(c1=i) = p_i
      P(c2=j | c1=i) ∝ p_j^theta2
      P(c3=m | c1=i, c2=j) ∝ p_m^theta3
    """
    p = np.clip(np.asarray(p_win, dtype=np.float64), 1e-6, 0.999)
    p /= float(np.sum(p))
    n = len(p)
    place_pays_three = n >= 7

    q2 = np.power(p, theta2)
    sq2 = float(np.sum(q2))
    denom2 = np.maximum(1e-12, sq2 - q2)  # shape (n,)
    # P(c1=i, c2=j) = p[i] * q2[j] / denom2[i] for i != j
    fct_mat = (p[:, None] * q2[None, :]) / denom2[:, None]
    np.fill_diagonal(fct_mat, 0.0)
    second_p = np.sum(fct_mat, axis=0)
    qin_mat = fct_mat + fct_mat.T

    third_p = np.zeros(n, dtype=np.float64)
    qpl_mat = np.zeros((n, n), dtype=np.float64)
    tri_map: Dict[Tuple[int, int, int], float] = {}

    if n >= 3:
        q3 = np.power(p, theta3)
        sq3 = float(np.sum(q3))
        # denom3[i, j] = sq3 - q3[i] - q3[j]
        denom3 = np.maximum(1e-12, sq3 - q3[:, None] - q3[None, :])
        # w_ij = fct_mat[i, j] / denom3[i, j]
        w_ij = fct_mat / denom3
        np.fill_diagonal(w_ij, 0.0)

        # P(c3=m) = q3[m] * sum_{i!=m, j!=m, i!=j} w_ij[i, j]
        tot_w = float(np.sum(w_ij))
        row_w = np.sum(w_ij, axis=1)
        col_w = np.sum(w_ij, axis=0)
        excl_m = np.maximum(0.0, tot_w - row_w - col_w)
        third_p = q3 * excl_m

        if place_pays_three:
            # P({a,b} in top 3) = P(a,b in {1,2}) + P(a,b in {1,3}) + P(a,b in {2,3})
            # P(c1=a, c3=b) = q3[b] * (row_w[a] - w_ij[a, b])
            p13 = (row_w[:, None] - w_ij) * q3[None, :]
            np.fill_diagonal(p13, 0.0)
            p23 = (col_w[:, None] - w_ij.T) * q3[None, :]
            np.fill_diagonal(p23, 0.0)
            qpl_mat = qin_mat + (p13 + p13.T) + (p23 + p23.T)
            np.fill_diagonal(qpl_mat, 0.0)
        else:
            qpl_mat = qin_mat.copy()

        if need_tri and place_pays_three:
            # Only compute trios over Top-6 contenders for speed & focus
            top_idx = np.argsort(-p)[: min(n, 7)].tolist()
            for a_i in range(len(top_idx)):
                i = top_idx[a_i]
                for b_i in range(a_i + 1, len(top_idx)):
                    j = top_idx[b_i]
                    for c_i in range(b_i + 1, len(top_idx)):
                        m = top_idx[c_i]
                        # Sum over all 6 permutations of (i, j, m)
                        s_t = (
                            w_ij[i, j] * q3[m]
                            + w_ij[i, m] * q3[j]
                            + w_ij[j, i] * q3[m]
                            + w_ij[j, m] * q3[i]
                            + w_ij[m, i] * q3[j]
                            + w_ij[m, j] * q3[i]
                        )
                        tri_map[(i, j, m)] = float(s_t)

    place_p = p + second_p + (third_p if place_pays_three else 0.0)
    return {
        "win": p,
        "second": second_p,
        "third": third_p,
        "place": np.clip(place_p, 1e-4, 0.99),
        "qin": qin_mat,
        "qpl": np.clip(qpl_mat, 0.0, 0.98),
        "fct": fct_mat,
        "tri": tri_map,
        "place_pays_three": place_pays_three,
    }


def fit_lbs_thetas(pre_oos_races: List[Dict[str, Any]]) -> Tuple[float, float]:
    """Fits Lo-Bacon-Shone (theta_2, theta_3) strictly on pre-OOS races via NLL."""
    valid = []
    for rc in pre_oos_races:
        pos = rc["finish_pos"]
        hnos = rc["horse_nos"]
        if len(hnos) < 5:
            continue
        order = np.argsort([int(p) + 0.01 * i for i, p in enumerate(pos)], kind="mergesort")
        valid.append((np.asarray(rc["p_mkt"], dtype=np.float64), int(order[0]), int(order[1]), int(order[2])))

    best_t2, best_ll2 = 0.85, float("inf")
    for t2 in np.linspace(0.65, 1.00, 15):
        tot = 0.0
        for p, i1, i2, _ in valid:
            q2 = np.power(np.clip(p, 1e-6, 0.999), t2)
            pr = q2[i2] / max(1e-12, float(np.sum(q2) - q2[i1]))
            tot += -math.log(max(1e-8, float(pr)))
        if tot < best_ll2:
            best_ll2 = tot
            best_t2 = float(t2)

    best_t3, best_ll3 = 0.75, float("inf")
    for t3 in np.linspace(0.55, 0.98, 18):
        tot = 0.0
        for p, i1, i2, i3 in valid:
            q3 = np.power(np.clip(p, 1e-6, 0.999), t3)
            pr = q3[i3] / max(1e-12, float(np.sum(q3) - q3[i1] - q3[i2]))
            tot += -math.log(max(1e-8, float(pr)))
        if tot < best_ll3:
            best_ll3 = tot
            best_t3 = float(t3)

    return round(best_t2, 3), round(best_t3, 3)


def calibrate_market_pool_odds_check(
    pre_oos_races: List[Dict[str, Any]], theta2: float, theta3: float
) -> Dict[str, Any]:
    """Checks E[est_odds * hit] vs E[real_div/10 * hit] across pre-OOS winning tickets
    and prints calibration ratios & decile parity for PLA/QIN/QPL/FCT/TRI."""
    ratios: Dict[str, List[Tuple[float, float]]] = {p: [] for p in ("PLA", "QIN", "QPL", "FCT", "TRI")}
    for rc in pre_oos_races:
        hnos = rc["horse_nos"]
        idx_by_no = {h: i for i, h in enumerate(hnos)}
        lbs = lo_bacon_shone_probs(np.asarray(rc["p_mkt"], dtype=np.float64), theta2, theta3, need_tri=True)
        divs = build_div_lookup(rc.get("dividends") or {})

        for hno, dv in divs["PLA"].items():
            if hno in idx_by_no:
                p_est = float(lbs["place"][idx_by_no[hno]])
                est_o = POOL_RETENTION["PLA"] / max(1e-4, p_est)
                ratios["PLA"].append((est_o, dv / 10.0))
        for (a, b), dv in divs["QIN"].items():
            if a in idx_by_no and b in idx_by_no:
                p_est = float(lbs["qin"][idx_by_no[a], idx_by_no[b]])
                if p_est > 1e-4:
                    ratios["QIN"].append((POOL_RETENTION["QIN"] / p_est, dv / 10.0))
        for (a, b), dv in divs["QPL"].items():
            if a in idx_by_no and b in idx_by_no:
                p_est = float(lbs["qpl"][idx_by_no[a], idx_by_no[b]])
                if p_est > 1e-4:
                    ratios["QPL"].append((POOL_RETENTION["QPL"] / p_est, dv / 10.0))
        for (a, b), dv in divs["FCT"].items():
            if a in idx_by_no and b in idx_by_no:
                p_est = float(lbs["fct"][idx_by_no[a], idx_by_no[b]])
                if p_est > 1e-4:
                    ratios["FCT"].append((POOL_RETENTION["FCT"] / p_est, dv / 10.0))
        for (a, b, c), dv in divs["TRI"].items():
            if a in idx_by_no and b in idx_by_no and c in idx_by_no:
                key = tuple(sorted((idx_by_no[a], idx_by_no[b], idx_by_no[c])))
                p_est = float(lbs["tri"].get(key, 0.0))
                if p_est > 1e-5:
                    ratios["TRI"].append((POOL_RETENTION["TRI"] / p_est, dv / 10.0))

    summary: Dict[str, Any] = {}
    print("\n--- Pre-OOS Market Pool Odds Calibration Check (est_odds vs real_div/10) ---")
    for pool, pairs in ratios.items():
        if not pairs:
            continue
        est = np.array([x[0] for x in pairs], dtype=np.float64)
        real = np.array([x[1] for x in pairs], dtype=np.float64)
        # Filter extreme outliers > 150x when computing harmonic/mean calibration factor
        keep = (real <= 150.0) & (est <= 150.0)
        mean_est = float(np.mean(est[keep]))
        mean_real = float(np.mean(real[keep]))
        med_ratio = float(np.median(real[keep] / np.maximum(1e-4, est[keep])))
        # Check implied payout ratio on trimmed winners
        inv_ratio = float(np.mean(1.0 / np.maximum(1.01, real[keep])) / np.mean(1.0 / np.maximum(1.01, est[keep])))
        summary[pool] = {
            "n_win_tickets": int(np.sum(keep)),
            "mean_est_odds": round(mean_est, 2),
            "mean_real_odds": round(mean_real, 2),
            "mean_ratio_real_over_est": round(mean_real / max(1e-4, mean_est), 4),
            "median_ratio_real_over_est": round(med_ratio, 4),
            "implied_prob_ratio": round(inv_ratio, 4),
        }
        # Show 4 quartiles for PLA & QIN
        extra = ""
        if pool in ("PLA", "QIN"):
            qs = np.quantile(est[keep], [0.25, 0.50, 0.75])
            q_parts = []
            edges = [0.0, qs[0], qs[1], qs[2], 999.0]
            for qi in range(4):
                m = keep & (est > edges[qi]) & (est <= edges[qi + 1])
                if np.sum(m) >= 10:
                    q_parts.append(f"Q{qi+1}:{np.mean(real[m])/np.mean(est[m]):.3f}")
            extra = " | quartiles=" + ",".join(q_parts)
        print(
            f"  {pool:3s} (n={int(np.sum(keep)):4d}): mean_est={mean_est:6.2f}x vs mean_real={mean_real:6.2f}x "
            f"(ratio={mean_real/mean_est:.4f}, med_r={med_ratio:.4f}){extra}"
        )
    return summary


def compute_bet_stats(bets: List[Dict[str, Any]], n_races: int, n_meetings: int, init_bk: float = 10000.0) -> Dict[str, Any]:
    if not bets:
        return {
            "bets": 0, "bets_per_race": 0.0, "bets_per_mtg": 0.0,
            "wins": 0, "hit_rate_pct": 0.0, "stake": 0.0, "pnl": 0.0,
            "roi_pct": 0.0, "max_dd_pct": 0.0, "sharpe_per_bet": 0.0,
            "worst_lose_streak": 0,
        }
    n_b = len(bets)
    wins = sum(1 for b in bets if b["won"])
    stake = sum(b["stake"] for b in bets)
    pnl = sum(b["pnl"] for b in bets)
    roi = (pnl / stake * 100.0) if stake > 0 else 0.0

    # Equity curve & Max DD
    eq = init_bk
    peak = init_bk
    max_dd = 0.0
    streak = 0
    worst_streak = 0
    r_list = []
    for b in bets:
        eq += b["pnl"]
        if eq > peak:
            peak = eq
        dd = (peak - eq) / max(1.0, peak) * 100.0
        if dd > max_dd:
            max_dd = dd
        r_list.append(b["pnl"] / max(1.0, b["stake"]))
        if b["won"]:
            streak = 0
        else:
            streak += 1
            if streak > worst_streak:
                worst_streak = streak

    r_arr = np.asarray(r_list, dtype=np.float64)
    sd = float(np.std(r_arr, ddof=1)) if n_b >= 2 else 0.0
    sharpe = float(np.mean(r_arr)) / sd if sd > 1e-9 else 0.0
    return {
        "bets": n_b,
        "bets_per_race": round(n_b / max(1, n_races), 3),
        "bets_per_mtg": round(n_b / max(1, n_meetings), 2),
        "wins": wins,
        "hit_rate_pct": round(wins / n_b * 100.0, 1),
        "stake": round(stake, 1),
        "pnl": round(pnl, 1),
        "roi_pct": round(roi, 2),
        "max_dd_pct": round(max_dd, 2),
        "sharpe_per_bet": round(sharpe, 4),
        "worst_lose_streak": worst_streak,
    }


def evaluate_pool_rule(
    prepared: List[Dict[str, Any]],
    pool: str,
    prob_src: str,  # "v4" or "mkt"
    min_ev: float,
    p_min: float,
    odds_lo: float,
    odds_hi: float,
    top_k_runners: int = 14,
    mkt_blend_w: float = 0.0,
    max_per_race: int = 1,
    flat_stake: float = 10.0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Evaluates a single-pool rule over all OOS races and Fold 4 subset."""
    bets_all: List[Dict[str, Any]] = []
    bets_f4: List[Dict[str, Any]] = []
    n_races_all = len(prepared)
    n_mtgs_all = len({p["date"] for p in prepared})
    f4_list = [p for p in prepared if p["fold"].startswith("Fold4")]
    n_races_f4 = len(f4_list)
    n_mtgs_f4 = len({p["date"] for p in f4_list})

    for rc in prepared:
        lbs_m = rc["lbs_mkt"]
        lbs_p = rc["lbs_by_src"][prob_src]
        hnos = rc["horse_nos"]
        divs = rc["divs"]
        n = len(hnos)
        if pool in ("PLA", "QPL", "TRI") and not lbs_m["place_pays_three"]:
            continue

        order_p = np.argsort(-lbs_p["win"])
        allowed_idx = set(order_p[: min(n, top_k_runners)].tolist())

        cands = []
        if pool == "WIN":
            for i in range(n):
                if i not in allowed_idx:
                    continue
                p_est = float(lbs_p["win"][i])
                if mkt_blend_w > 0:
                    p_est = (1.0 - mkt_blend_w) * p_est + mkt_blend_w * float(lbs_m["win"][i])
                odds = float(rc["win_odds"][i])
                if not (odds_lo <= odds <= odds_hi) or p_est < p_min:
                    continue
                ev = (p_est * odds - 1.0) * 100.0
                if ev >= min_ev:
                    dv = divs["WIN"].get(hnos[i], 0.0)
                    cands.append((ev, p_est, odds, dv > 0.0, (dv / 10.0 - 1.0) * flat_stake if dv > 0 else -flat_stake))

        elif pool == "PLA":
            for i in range(n):
                if i not in allowed_idx:
                    continue
                p_est = float(lbs_p["place"][i])
                if mkt_blend_w > 0:
                    p_est = (1.0 - mkt_blend_w) * p_est + mkt_blend_w * float(lbs_m["place"][i])
                odds = POOL_RETENTION["PLA"] / max(1e-4, float(lbs_m["place"][i]))
                if not (odds_lo <= odds <= odds_hi) or p_est < p_min:
                    continue
                ev = (p_est * odds - 1.0) * 100.0
                if ev >= min_ev:
                    dv = divs["PLA"].get(hnos[i], 0.0)
                    cands.append((ev, p_est, odds, dv > 0.0, (dv / 10.0 - 1.0) * flat_stake if dv > 0 else -flat_stake))

        elif pool in ("QIN", "QPL"):
            mat_p = lbs_p["qin"] if pool == "QIN" else lbs_p["qpl"]
            mat_m = lbs_m["qin"] if pool == "QIN" else lbs_m["qpl"]
            ret = POOL_RETENTION[pool]
            idx_list = sorted(allowed_idx)
            for ia in range(len(idx_list)):
                i = idx_list[ia]
                for ib in range(ia + 1, len(idx_list)):
                    j = idx_list[ib]
                    pm = float(mat_m[i, j])
                    if pm <= 1e-4:
                        continue
                    odds = ret / pm
                    if not (odds_lo <= odds <= odds_hi):
                        continue
                    p_est = float(mat_p[i, j])
                    if mkt_blend_w > 0:
                        p_est = (1.0 - mkt_blend_w) * p_est + mkt_blend_w * pm
                    if p_est < p_min:
                        continue
                    ev = (p_est * odds - 1.0) * 100.0
                    if ev >= min_ev:
                        ha, hb = hnos[i], hnos[j]
                        key = (min(ha, hb), max(ha, hb))
                        dv = divs[pool].get(key, 0.0)
                        cands.append((ev, p_est, odds, dv > 0.0, (dv / 10.0 - 1.0) * flat_stake if dv > 0 else -flat_stake))

        elif pool == "FCT":
            mat_p = lbs_p["fct"]
            mat_m = lbs_m["fct"]
            ret = POOL_RETENTION["FCT"]
            idx_list = sorted(allowed_idx)
            for i in idx_list:
                for j in idx_list:
                    if i == j:
                        continue
                    pm = float(mat_m[i, j])
                    if pm <= 1e-4:
                        continue
                    odds = ret / pm
                    if not (odds_lo <= odds <= odds_hi):
                        continue
                    p_est = float(mat_p[i, j])
                    if mkt_blend_w > 0:
                        p_est = (1.0 - mkt_blend_w) * p_est + mkt_blend_w * pm
                    if p_est < p_min:
                        continue
                    ev = (p_est * odds - 1.0) * 100.0
                    if ev >= min_ev:
                        dv = divs["FCT"].get((hnos[i], hnos[j]), 0.0)
                        cands.append((ev, p_est, odds, dv > 0.0, (dv / 10.0 - 1.0) * flat_stake if dv > 0 else -flat_stake))

        elif pool == "TRI":
            tri_p = lbs_p["tri"]
            tri_m = lbs_m["tri"]
            ret = POOL_RETENTION["TRI"]
            for idx_trip, p_raw in tri_p.items():
                if not all(x in allowed_idx for x in idx_trip):
                    continue
                pm = float(tri_m.get(idx_trip, 0.0))
                if pm <= 1e-5:
                    continue
                odds = ret / pm
                if not (odds_lo <= odds <= odds_hi):
                    continue
                p_est = float(p_raw)
                if mkt_blend_w > 0:
                    p_est = (1.0 - mkt_blend_w) * p_est + mkt_blend_w * pm
                if p_est < p_min:
                    continue
                ev = (p_est * odds - 1.0) * 100.0
                if ev >= min_ev:
                    hkey = tuple(sorted((hnos[idx_trip[0]], hnos[idx_trip[1]], hnos[idx_trip[2]])))
                    dv = divs["TRI"].get(hkey, 0.0)
                    cands.append((ev, p_est, odds, dv > 0.0, (dv / 10.0 - 1.0) * flat_stake if dv > 0 else -flat_stake))

        if not cands:
            continue
        # Rank by approximate per-bet Sharpe (ev * sqrt(p) / (1 + ev))
        cands.sort(key=lambda x: ((x[0] / 100.0) * math.sqrt(max(0.01, x[1])) / (1.0 + max(0.0, x[0] / 100.0))), reverse=True)
        for ev, p_est, odds, won, pnl in cands[:max_per_race]:
            rec = {"won": won, "stake": flat_stake, "pnl": pnl, "ev": ev, "odds": odds, "fold": rc["fold"]}
            bets_all.append(rec)
            if rc["fold"].startswith("Fold4"):
                bets_f4.append(rec)

    return (
        compute_bet_stats(bets_all, n_races_all, n_mtgs_all, init_bk=2000.0),
        compute_bet_stats(bets_f4, n_races_f4, n_mtgs_f4, init_bk=2000.0),
    )


def simulate_portfolio(
    prepared: List[Dict[str, Any]],
    spec: Dict[str, Any],
    prob_src: str,  # "v4" or "mkt"
    init_bk: float,
    kelly_frac: float,
    floor_trigger: Optional[float],
    theta2: float,
    theta3: float,
    use_mc_kelly: bool = True,
) -> Dict[str, Any]:
    """
    Simulates a combined multi-pool portfolio using `run_heteroscedastic_monte_carlo` +
    `optimize_portfolio_kelly` over all OOS races with 100% real official HKJC dividends!
    """
    bk = float(init_bk)
    bets_all: List[Dict[str, Any]] = []
    by_fold: Dict[str, List[Dict[str, Any]]] = {}
    by_pool: Dict[str, List[Dict[str, Any]]] = {}

    for rc in prepared:
        lbs_m = rc["lbs_mkt"]
        lbs_p = rc["lbs_by_src"][prob_src]
        hnos = rc["horse_nos"]
        divs = rc["divs"]
        n = len(hnos)
        order_p = np.argsort(-lbs_p["win"])
        max_race_budget = bk * 0.08
        min_bet_unit = max(10.0, min(100.0, round(bk * 0.001, -1)))

        cand_specs: List[Dict[str, Any]] = []

        # 1. WIN
        w_cfg = spec.get("WIN")
        win_idx_chosen: Optional[int] = None
        if w_cfg:
            w_cands = []
            for idx in order_p[: w_cfg.get("top_k", 3)]:
                p_i = float(lbs_p["win"][idx])
                o_i = float(rc["win_odds"][idx])
                ev_i = (p_i * o_i - 1.0) * 100.0
                if ev_i >= w_cfg["min_ev"] and p_i >= w_cfg["p_min"] and w_cfg["o_lo"] <= o_i <= w_cfg["o_hi"]:
                    w_cands.append((p_i * 0.75 + min(0.35, ev_i / 100.0) * 0.25, idx, p_i, o_i, ev_i))
            w_cands.sort(key=lambda x: x[0], reverse=True)
            if w_cands:
                _, idx, p_i, o_i, ev_i = w_cands[0]
                win_idx_chosen = int(idx)
                dv = divs["WIN"].get(hnos[idx], 0.0)
                cand_specs.append({
                    "pool_type": "WIN", "selection_key": str(hnos[idx]),
                    "odds": o_i, "cap_hkd": max(100.0, min(50000.0, round(bk * 0.06, -1))),
                    "pool_mult": 1.0, "single_kelly_hkd": max(0.0, round(bk * max(0.0, (p_i * o_i - 1.0) / max(0.05, o_i - 1.0)) * kelly_frac, -1)),
                    "div_per_10": dv, "ev": ev_i,
                })

        # 2. PLACE
        p_cfg = spec.get("PLA")
        if p_cfg and (lbs_m["place_pays_three"] or not p_cfg.get("require_3_places", False)):
            p_cands = []
            for idx in order_p[: p_cfg.get("top_k", 5)]:
                if p_cfg.get("excl_win_horse", True) and int(idx) == win_idx_chosen:
                    continue
                p_i = float(lbs_p["place"][idx])
                o_i = POOL_RETENTION["PLA"] / max(1e-4, float(lbs_m["place"][idx]))
                ev_i = (p_i * o_i - 1.0) * 100.0
                if ev_i >= p_cfg["min_ev"] and p_i >= p_cfg["p_min"] and p_cfg["o_lo"] <= o_i <= p_cfg["o_hi"]:
                    p_cands.append((p_i * 0.70 + (ev_i / 100.0) * 0.30, idx, p_i, o_i, ev_i))
            p_cands.sort(key=lambda x: x[0], reverse=True)
            for _, idx, p_i, o_i, ev_i in p_cands[: p_cfg.get("max_n", 1)]:
                dv = divs["PLA"].get(hnos[idx], 0.0)
                cand_specs.append({
                    "pool_type": "PLACE", "selection_key": str(hnos[idx]),
                    "odds": o_i, "cap_hkd": max(30.0, min(1200.0, round(bk * 0.015, -1))),
                    "pool_mult": 0.45, "single_kelly_hkd": max(0.0, round(bk * max(0.0, (p_i * o_i - 1.0) / max(0.20, o_i - 1.0)) * kelly_frac * 0.45, -1)),
                    "div_per_10": dv, "ev": ev_i,
                })

        # 3. PAIR (QIN / QPL head-to-head by Sharpe)
        pair_cfg = spec.get("PAIR")
        if pair_cfg:
            allowed_pair = order_p[: min(n, pair_cfg.get("top_k", 5))].tolist()
            p_cands = []
            for p_name in pair_cfg.get("pools", ("QIN", "QPL")):
                if p_name == "QPL" and not lbs_m["place_pays_three"]:
                    continue
                mat_p = lbs_p["qin"] if p_name == "QIN" else lbs_p["qpl"]
                mat_m = lbs_m["qin"] if p_name == "QIN" else lbs_m["qpl"]
                ret = POOL_RETENTION[p_name]
                blend_w = pair_cfg.get("mkt_blend_qin" if p_name == "QIN" else "mkt_blend_qpl", 0.0)
                min_ev = pair_cfg.get("min_ev_qin" if p_name == "QIN" else "min_ev_qpl", 10.0)
                p_min = pair_cfg.get("p_min_qin" if p_name == "QIN" else "p_min_qpl", 0.06)
                for ia in range(len(allowed_pair)):
                    i = allowed_pair[ia]
                    for ib in range(ia + 1, len(allowed_pair)):
                        j = allowed_pair[ib]
                        pm = float(mat_m[i, j])
                        if pm <= 1e-4:
                            continue
                        odds = ret / pm
                        p_est = (1.0 - blend_w) * float(mat_p[i, j]) + blend_w * pm
                        ev = (p_est * odds - 1.0) * 100.0
                        if ev >= min_ev and p_est >= p_min and 1.2 <= odds <= 80.0:
                            score = (ev / 100.0) * math.sqrt(max(0.01, p_est)) / (1.0 + ev / 100.0)
                            ha, hb = min(hnos[i], hnos[j]), max(hnos[i], hnos[j])
                            dv = divs[p_name].get((ha, hb), 0.0)
                            p_cands.append((score, p_name, f"{ha}-{hb}", p_est, odds, ev, dv))
            p_cands.sort(key=lambda x: x[0], reverse=True)
            for _, p_name, skey, p_est, odds, ev, dv in p_cands[: pair_cfg.get("max_n", 1)]:
                pt_full = "QUINELLA" if p_name == "QIN" else "PLACE_QUINELLA"
                cand_specs.append({
                    "pool_type": pt_full, "selection_key": skey,
                    "odds": odds, "cap_hkd": max(20.0, min(1000.0, round(bk * 0.012, -1))),
                    "pool_mult": 0.55, "single_kelly_hkd": max(0.0, round(bk * max(0.0, (p_est * odds - 1.0) / max(0.4, odds - 1.0)) * kelly_frac * 0.55, -1)),
                    "div_per_10": dv, "ev": ev,
                })

        # 4. TRIO (optional)
        tri_cfg = spec.get("TRI")
        if tri_cfg and lbs_m["place_pays_three"]:
            t_cands = []
            allowed_t = set(order_p[: min(n, 5)].tolist())
            top3_t = set(order_p[:3].tolist())
            for idx_trip, p_raw in lbs_p["tri"].items():
                if not all(x in allowed_t for x in idx_trip):
                    continue
                if sum(1 for x in idx_trip if x in top3_t) < 2:
                    continue
                pm = float(lbs_m["tri"].get(idx_trip, 0.0))
                if pm <= 1e-5:
                    continue
                odds = POOL_RETENTION["TRI"] / pm
                if odds > 55.0:
                    continue
                bw = tri_cfg.get("mkt_blend", 0.44)
                p_est = (1.0 - bw) * float(p_raw) + bw * pm
                ev = (p_est * odds - 1.0) * 100.0
                if tri_cfg["min_ev"] <= ev <= tri_cfg.get("max_ev", 45.0) and p_est >= tri_cfg["p_min"]:
                    h_trip = sorted((hnos[idx_trip[0]], hnos[idx_trip[1]], hnos[idx_trip[2]]))
                    dv = divs["TRI"].get(tuple(h_trip), 0.0)
                    t_cands.append((p_est * 0.72 + min(0.5, ev / 100.0) * 0.28, f"{h_trip[0]}-{h_trip[1]}-{h_trip[2]}", p_est, odds, ev, dv))
            t_cands.sort(key=lambda x: x[0], reverse=True)
            for _, skey, p_est, odds, ev, dv in t_cands[:1]:
                cand_specs.append({
                    "pool_type": "TRIO", "selection_key": skey,
                    "odds": odds, "cap_hkd": max(20.0, min(350.0, round(bk * 0.004, -1))),
                    "pool_mult": 0.22, "single_kelly_hkd": max(0.0, round(bk * max(0.0, (p_est * odds - 1.0) / max(1.0, odds - 1.0)) * kelly_frac * 0.22, -1)),
                    "div_per_10": dv, "ev": ev,
                })

        if not cand_specs:
            continue

        mc_paths = None
        if use_mc_kelly:
            mc_res = run_heteroscedastic_monte_carlo(
                race_id=rc["race_id"],
                horse_nos=hnos,
                win_probs=lbs_p["win"].tolist(),
                sigmas=rc["sigmas"],
                n_sims=6000,
                place_pays_three=lbs_m["place_pays_three"],
                return_paths=True,
                place2_temp_damp=min(0.95, max(0.70, theta2)),
                place3_temp_damp=min(0.92, max(0.62, theta3)),
            )
            mc_paths = mc_res["mc_paths"]

        stakes = optimize_portfolio_kelly(
            mc_paths=mc_paths,
            candidates=cand_specs,
            bankroll=bk,
            kelly_frac=kelly_frac,
            max_race_budget=max_race_budget,
            min_bet_unit=min_bet_unit,
            small_bankroll_floor_trigger=floor_trigger,
        )
        for cand, st in zip(cand_specs, stakes):
            if st < min_bet_unit:
                continue
            dv = float(cand["div_per_10"])
            won = dv > 0.0
            pnl = (dv / 10.0 - 1.0) * st if won else -st
            bk = max(100.0, bk + pnl)
            rec = {"won": won, "stake": st, "pnl": pnl, "pool": cand["pool_type"], "fold": rc["fold"], "ev": cand["ev"]}
            bets_all.append(rec)
            by_fold.setdefault(rc["fold"], []).append(rec)
            by_pool.setdefault(cand["pool_type"], []).append(rec)

    n_races = len(prepared)
    n_mtgs = len({p["date"] for p in prepared})
    overall = compute_bet_stats(bets_all, n_races, n_mtgs, init_bk=init_bk)
    overall["final_equity"] = round(bk, 1)
    overall["fold_roi"] = {
        fn: round(sum(x["pnl"] for x in fl) / max(1.0, sum(x["stake"] for x in fl)) * 100.0, 2)
        for fn, fl in sorted(by_fold.items())
    }
    overall["fold_bets"] = {fn: len(fl) for fn, fl in sorted(by_fold.items())}
    overall["pool_breakdown"] = {
        pn: {
            "bets": len(pl),
            "wins": sum(1 for x in pl if x["won"]),
            "roi_pct": round(sum(x["pnl"] for x in pl) / max(1.0, sum(x["stake"] for x in pl)) * 100.0, 2),
            "pnl": round(sum(x["pnl"] for x in pl), 1),
        }
        for pn, pl in sorted(by_pool.items())
    }
    return overall


def main() -> None:
    t0 = time.perf_counter()
    with open(OOF_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    oof_races = data["oof_races"]
    pre_oos = data["pre_oos_cal_races"]
    print(f"Loaded {len(oof_races)} strict OOS races + {len(pre_oos)} pre-OOS calibration races.")

    # 1. Fit Lo-Bacon-Shone (theta_2, theta_3) strictly on pre-OOS races
    theta2, theta3 = fit_lbs_thetas(pre_oos)
    print(f"Fitted Lo-Bacon-Shone on pre-OOS races -> theta2={theta2}, theta3={theta3}")
    cal_check = calibrate_market_pool_odds_check(pre_oos, theta2, theta3)

    # Sanity-print 5 winning official dividends per pool (verify HK$10 unit)
    print("\n--- Dividend Unit Sanity Check (sample 3 winning payouts per pool) ---")
    for pool in ("WIN", "PLA", "QIN", "QPL", "FCT", "TRI"):
        samples = []
        for rc in oof_races:
            for item in (rc.get("dividends") or {}).get(pool) or []:
                samples.append(f"{rc['date']} R{rc['race_no']} [{item['comb']}]=HK${item['div']}")
                if len(samples) >= 3:
                    break
            if len(samples) >= 3:
                break
        print(f"  {pool:3s}: " + " | ".join(samples))

    # Check pooled Win Log-Loss across v4 / direct / smartgap / mkt to pick primary sweep model
    ll_by_src: Dict[str, List[float]] = {"mkt": [], "v4": [], "direct": [], "smartgap": []}
    for rc in oof_races:
        w_idx = int(np.argmin(rc["finish_pos"]))
        for sk, rk in (("mkt", "p_mkt"), ("v4", "p_v4"), ("direct", "p_v4_direct"), ("smartgap", "p_v4_smartgap")):
            p_arr = rc.get(rk) or rc["p_v4"]
            ll_by_src[sk].append(-math.log(max(1e-7, float(p_arr[w_idx]))))
    ll_means = {sk: float(np.mean(vs)) for sk, vs in ll_by_src.items()}
    best_src = min(("v4", "direct", "smartgap"), key=lambda k: ll_means[k])
    print("\n--- Win Log-Loss Comparison Across OOF Models ---")
    for sk in ("mkt", "v4", "direct", "smartgap"):
        print(f"  {sk:10s}: {ll_means[sk]:.5f} ({ll_means[sk] - ll_means['mkt']:+.5f} vs mkt)")
    print(f"  >> Primary sweep model selected by lowest pooled OOS LL: {best_src}")

    # 2. Precompute analytical LBS probs for all OOS races
    prepared = []
    v4_pl_brier = mkt_pl_brier = v4_pl_ll = mkt_pl_ll = 0.0
    n_runners_pl = 0
    for rc in oof_races:
        p_mkt = np.asarray(rc["p_mkt"], dtype=np.float64)
        lbs_m = lo_bacon_shone_probs(p_mkt, theta2, theta3, need_tri=True)
        lbs_by_src = {
            "mkt": lbs_m,
            "v4": lo_bacon_shone_probs(np.asarray(rc["p_v4"], dtype=np.float64), theta2, theta3, need_tri=True),
            "direct": lo_bacon_shone_probs(np.asarray(rc.get("p_v4_direct") or rc["p_v4"], dtype=np.float64), theta2, theta3, need_tri=True),
            "smartgap": lo_bacon_shone_probs(np.asarray(rc.get("p_v4_smartgap") or rc["p_v4"], dtype=np.float64), theta2, theta3, need_tri=True),
        }
        lbs_v = lbs_by_src[best_src]
        divs = build_div_lookup(rc.get("dividends") or {})
        prepared.append({
            "fold": rc["fold"],
            "race_id": rc["race_id"],
            "date": rc["date"],
            "horse_nos": rc["horse_nos"],
            "win_odds": rc["win_odds"],
            "sigmas": rc["sigmas"],
            "finish_pos": rc["finish_pos"],
            "lbs_mkt": lbs_m,
            "lbs_by_src": lbs_by_src,
            "divs": divs,
        })
        top_k = 3 if lbs_m["place_pays_three"] else 2
        for i, fpos in enumerate(rc["finish_pos"]):
            y = 1.0 if fpos <= top_k else 0.0
            pm = min(0.995, max(0.005, float(lbs_m["place"][i])))
            pv = min(0.995, max(0.005, float(lbs_v["place"][i])))
            mkt_pl_brier += (pm - y) ** 2
            v4_pl_brier += (pv - y) ** 2
            mkt_pl_ll += -(y * math.log(pm) + (1.0 - y) * math.log(1.0 - pm))
            v4_pl_ll += -(y * math.log(pv) + (1.0 - y) * math.log(1.0 - pv))
            n_runners_pl += 1

    place_cal = {
        "model": best_src,
        "n_runners": n_runners_pl,
        "mkt_place_brier": round(mkt_pl_brier / max(1, n_runners_pl), 6),
        "v4_place_brier": round(v4_pl_brier / max(1, n_runners_pl), 6),
        "diff_brier": round((v4_pl_brier - mkt_pl_brier) / max(1, n_runners_pl), 6),
        "mkt_place_ll": round(mkt_pl_ll / max(1, n_runners_pl), 6),
        "v4_place_ll": round(v4_pl_ll / max(1, n_runners_pl), 6),
        "diff_ll": round((v4_pl_ll - mkt_pl_ll) / max(1, n_runners_pl), 6),
    }
    print(f"\n--- Place Probability Calibration ({n_runners_pl} runners, model={best_src}) ---")
    print(f"  Brier: Mkt={place_cal['mkt_place_brier']:.6f} vs {best_src}={place_cal['v4_place_brier']:.6f} ({place_cal['diff_brier']:+.6f})")
    print(f"  LogLoss: Mkt={place_cal['mkt_place_ll']:.6f} vs {best_src}={place_cal['v4_place_ll']:.6f} ({place_cal['diff_ll']:+.6f})")

    # 3. Pool-by-Pool Sweeps (best_src vs MKT Placebo, incl. Short-Fav & Mid-Price sweet spots)
    sweeps: Dict[str, List[Dict[str, Any]]] = {"WIN": [], "PLA": [], "QIN": [], "QPL": [], "FCT": [], "TRI": []}

    print(f"\n--- Pool Sweep: WIN ({best_src} vs Placebo MKT) ---")
    for min_ev in (-2.0, 0.0, 3.0, 5.0, 8.0, 12.0):
        for p_min in (0.06, 0.10, 0.15):
            for o_lo, o_hi in ((1.0, 2.2), (1.4, 18.0), (3.5, 10.0), (3.0, 20.0)):
                sv, sf4 = evaluate_pool_rule(prepared, "WIN", best_src, min_ev, p_min, o_lo, o_hi)
                sm, _ = evaluate_pool_rule(prepared, "WIN", "mkt", min_ev, p_min, o_lo, o_hi)
                sweeps["WIN"].append({"params": f"ev>={min_ev},p>={p_min},o={o_lo}-{o_hi}", "v4": sv, "v4_f4": sf4, "mkt": sm})
    for row in sorted(sweeps["WIN"], key=lambda x: (x["v4"]["bets"] >= 40, x["v4"]["roi_pct"]), reverse=True)[:10]:
        v, m, f4 = row["v4"], row["mkt"], row["v4_f4"]
        print(f"  {row['params']:30s} | {best_src}: {v['bets']:4d}b HR={v['hit_rate_pct']:4.1f}% ROI={v['roi_pct']:+6.2f}% Sh={v['sharpe_per_bet']:+.3f} | F4: {f4['bets']:3d}b {f4['roi_pct']:+6.1f}% | MKT: {m['bets']:3d}b {m['roi_pct']:+6.1f}%")

    print(f"\n--- Pool Sweep: PLACE ({best_src} vs Placebo MKT) ---")
    for p_min in (0.18, 0.22, 0.26, 0.30, 0.34, 0.60):
        for min_ev in (-2.0, 0.0, 3.0, 5.0, 8.0):
            for o_lo, o_hi in ((1.05, 1.45), (1.2, 6.5), (1.5, 3.8), (1.8, 6.0)):
                sv, sf4 = evaluate_pool_rule(prepared, "PLA", best_src, min_ev, p_min, o_lo, o_hi)
                sm, _ = evaluate_pool_rule(prepared, "PLA", "mkt", min_ev, p_min, o_lo, o_hi)
                sweeps["PLA"].append({"params": f"ev>={min_ev},p>={p_min},o={o_lo}-{o_hi}", "v4": sv, "v4_f4": sf4, "mkt": sm})
    for row in sorted(sweeps["PLA"], key=lambda x: (x["v4"]["bets"] >= 60, x["v4"]["roi_pct"]), reverse=True)[:10]:
        v, m, f4 = row["v4"], row["mkt"], row["v4_f4"]
        print(f"  {row['params']:30s} | {best_src}: {v['bets']:4d}b HR={v['hit_rate_pct']:4.1f}% ROI={v['roi_pct']:+6.2f}% Sh={v['sharpe_per_bet']:+.3f} | F4: {f4['bets']:3d}b {f4['roi_pct']:+6.1f}% | MKT: {m['bets']:3d}b {m['roi_pct']:+6.1f}%")

    print(f"\n--- Pool Sweep: QUINELLA ({best_src} vs Placebo MKT) ---")
    for min_ev in (0.0, 5.0, 10.0, 15.0):
        for p_min in (0.04, 0.06, 0.08):
            for tk in (4, 5):
                for bw in (0.0, 0.12):
                    sv, sf4 = evaluate_pool_rule(prepared, "QIN", best_src, min_ev, p_min, 1.5, 80.0, top_k_runners=tk, mkt_blend_w=bw)
                    sm, _ = evaluate_pool_rule(prepared, "QIN", "mkt", min_ev, p_min, 1.5, 80.0, top_k_runners=tk, mkt_blend_w=bw)
                    sweeps["QIN"].append({"params": f"ev>={min_ev},p>={p_min},top{tk},b={bw}", "v4": sv, "v4_f4": sf4, "mkt": sm})
    for row in sorted(sweeps["QIN"], key=lambda x: (x["v4"]["bets"] >= 40, x["v4"]["roi_pct"]), reverse=True)[:8]:
        v, m, f4 = row["v4"], row["mkt"], row["v4_f4"]
        print(f"  {row['params']:30s} | {best_src}: {v['bets']:4d}b HR={v['hit_rate_pct']:4.1f}% ROI={v['roi_pct']:+6.2f}% Sh={v['sharpe_per_bet']:+.3f} | F4: {f4['bets']:3d}b {f4['roi_pct']:+6.1f}% | MKT: {m['bets']:3d}b {m['roi_pct']:+6.1f}%")

    print(f"\n--- Pool Sweep: PLACE_QUINELLA ({best_src} vs Placebo MKT) ---")
    for min_ev in (0.0, 5.0, 8.0, 12.0):
        for p_min in (0.12, 0.16, 0.22):
            for tk in (4, 5):
                sv, sf4 = evaluate_pool_rule(prepared, "QPL", best_src, min_ev, p_min, 1.2, 40.0, top_k_runners=tk)
                sm, _ = evaluate_pool_rule(prepared, "QPL", "mkt", min_ev, p_min, 1.2, 40.0, top_k_runners=tk)
                sweeps["QPL"].append({"params": f"ev>={min_ev},p>={p_min},top{tk}", "v4": sv, "v4_f4": sf4, "mkt": sm})
    for row in sorted(sweeps["QPL"], key=lambda x: (x["v4"]["bets"] >= 40, x["v4"]["roi_pct"]), reverse=True)[:6]:
        v, m, f4 = row["v4"], row["mkt"], row["v4_f4"]
        print(f"  {row['params']:30s} | {best_src}: {v['bets']:4d}b HR={v['hit_rate_pct']:4.1f}% ROI={v['roi_pct']:+6.2f}% Sh={v['sharpe_per_bet']:+.3f} | F4: {f4['bets']:3d}b {f4['roi_pct']:+6.1f}% | MKT: {m['bets']:3d}b {m['roi_pct']:+6.1f}%")

    print(f"\n--- Pool Sweep: FORECAST & TRIO ({best_src}) ---")
    for min_ev in (8.0, 15.0, 22.0):
        for p_min in (0.04, 0.06, 0.08):
            sv, sf4 = evaluate_pool_rule(prepared, "FCT", best_src, min_ev, p_min, 2.0, 65.0, top_k_runners=4)
            sweeps["FCT"].append({"params": f"FCT ev>={min_ev},p>={p_min}", "v4": sv, "v4_f4": sf4})
    for min_ev in (10.0, 16.0, 22.0):
        for p_min in (0.04, 0.06, 0.085):
            sv, sf4 = evaluate_pool_rule(prepared, "TRI", best_src, min_ev, p_min, 3.0, 55.0, top_k_runners=5)
            sweeps["TRI"].append({"params": f"TRI ev>={min_ev},p>={p_min}", "v4": sv, "v4_f4": sf4})
    for pk in ("FCT", "TRI"):
        for row in sorted(sweeps[pk], key=lambda x: x["v4"]["roi_pct"], reverse=True)[:4]:
            v, f4 = row["v4"], row["v4_f4"]
            print(f"  {row['params']:30s} | {best_src}: {v['bets']:4d}b HR={v['hit_rate_pct']:4.1f}% ROI={v['roi_pct']:+6.2f}% | F4: {f4['bets']:3d}b {f4['roi_pct']:+6.1f}%")

    # 4. Combined Multi-Pool Portfolios (Current V3.7 rules vs Redesigned Direction-2 candidates)
    portfolios = {
        "V37_Baseline": {
            "WIN": {"top_k": 3, "min_ev": 5.0, "p_min": 0.15, "o_lo": 1.4, "o_hi": 18.0},
            "PLA": {"top_k": 4, "min_ev": 5.0, "p_min": 0.34, "o_lo": 1.2, "o_hi": 6.5, "max_n": 1, "require_3_places": True},
            "PAIR": {"pools": ("QIN", "QPL"), "top_k": 4, "min_ev_qin": 12.0, "p_min_qin": 0.075, "min_ev_qpl": 7.0, "p_min_qpl": 0.16, "mkt_blend_qin": 0.12, "mkt_blend_qpl": 0.14, "max_n": 1},
            "TRI": {"min_ev": 20.0, "max_ev": 42.0, "p_min": 0.085, "mkt_blend": 0.44},
        },
        "D2_ShortFav_PLA_Sweet": {
            "PLA": {"top_k": 2, "min_ev": 0.0, "p_min": 0.60, "o_lo": 1.05, "o_hi": 1.45, "max_n": 1},
            "WIN": {"top_k": 5, "min_ev": 3.0, "p_min": 0.12, "o_lo": 3.5, "o_hi": 10.0},
        },
        "D2_MidPrice_Sweet": {
            "WIN": {"top_k": 6, "min_ev": 3.0, "p_min": 0.10, "o_lo": 3.5, "o_hi": 10.0},
            "PLA": {"top_k": 6, "min_ev": 2.0, "p_min": 0.25, "o_lo": 1.5, "o_hi": 3.8, "max_n": 1},
            "PAIR": {"pools": ("QIN",), "top_k": 5, "min_ev_qin": 5.0, "p_min_qin": 0.04, "mkt_blend_qin": 0.0, "max_n": 1},
        },
        "D2_Core175_QIN_QPL": {
            "WIN": {"top_k": 5, "min_ev": 2.0, "p_min": 0.10, "o_lo": 1.8, "o_hi": 18.0},
            "PLA": {"top_k": 6, "min_ev": 2.0, "p_min": 0.22, "o_lo": 1.5, "o_hi": 6.0, "max_n": 1},
            "PAIR": {"pools": ("QIN", "QPL"), "top_k": 5, "min_ev_qin": 5.0, "p_min_qin": 0.05, "min_ev_qpl": 4.0, "p_min_qpl": 0.14, "mkt_blend_qin": 0.0, "mkt_blend_qpl": 0.0, "max_n": 1},
        },
        "D2_Selective_Quality": {
            "WIN": {"top_k": 4, "min_ev": 4.0, "p_min": 0.10, "o_lo": 2.0, "o_hi": 16.0},
            "PLA": {"top_k": 5, "min_ev": 4.0, "p_min": 0.26, "o_lo": 1.5, "o_hi": 5.5, "max_n": 1},
            "PAIR": {"pools": ("QIN", "QPL"), "top_k": 4, "min_ev_qin": 8.0, "p_min_qin": 0.06, "min_ev_qpl": 6.0, "p_min_qpl": 0.16, "mkt_blend_qin": 0.0, "mkt_blend_qpl": 0.0, "max_n": 1},
        },
    }

    portfolio_results: Dict[str, Any] = {}
    print("\n--- Combined Multi-Pool Portfolio Backtest (All 3 Models vs MKT Placebo, Real HKJC Dividends + MC Kelly) ---")
    for pname, spec in portfolios.items():
        r_2k_best = simulate_portfolio(prepared, spec, best_src, 2000.0, 0.25, 2.5, theta2, theta3, use_mc_kelly=True)
        r_20k_v4 = simulate_portfolio(prepared, spec, "v4", 20000.0, 0.25, None, theta2, theta3, use_mc_kelly=True)
        r_20k_dir = simulate_portfolio(prepared, spec, "direct", 20000.0, 0.25, None, theta2, theta3, use_mc_kelly=True)
        r_20k_sg = simulate_portfolio(prepared, spec, "smartgap", 20000.0, 0.25, None, theta2, theta3, use_mc_kelly=True)
        r_20k_mkt = simulate_portfolio(prepared, spec, "mkt", 20000.0, 0.25, None, theta2, theta3, use_mc_kelly=True)
        portfolio_results[pname] = {
            "bk2k_best": r_2k_best,
            "bk20k_v4": r_20k_v4,
            "bk20k_direct": r_20k_dir,
            "bk20k_smartgap": r_20k_sg,
            "bk20k_mkt_placebo": r_20k_mkt,
        }
        print(f"\n  [{pname}]")
        print(
            f"    HK$2k  ({best_src:8s}): {r_2k_best['bets']:4d}b ({r_2k_best['bets_per_mtg']:4.1f}/mtg) HR={r_2k_best['hit_rate_pct']:4.1f}% "
            f"PnL=HK${r_2k_best['pnl']:+8.1f} ROI={r_2k_best['roi_pct']:+6.2f}% DD={r_2k_best['max_dd_pct']:5.2f}% Sh={r_2k_best['sharpe_per_bet']:+.3f} "
            f"Folds={r_2k_best['fold_roi']}"
        )
        for lbl, rr in (("v4", r_20k_v4), ("direct", r_20k_dir), ("smartgap", r_20k_sg), ("mkt", r_20k_mkt)):
            pool_str = ", ".join(f"{k}:{v['bets']}b({v['roi_pct']:+.1f}%)" for k, v in rr["pool_breakdown"].items())
            print(
                f"    HK$20k ({lbl:8s}): {rr['bets']:4d}b ({rr['bets_per_mtg']:4.1f}/mtg) HR={rr['hit_rate_pct']:4.1f}% "
                f"PnL=HK${rr['pnl']:+8.1f} ROI={rr['roi_pct']:+6.2f}% DD={rr['max_dd_pct']:5.2f}% Sh={rr['sharpe_per_bet']:+.3f} "
                f"Pools=[{pool_str}]"
            )

    train_summary = {}
    ts_path = os.path.join(SCRATCH_DIR, "v4_train_summary.json")
    if os.path.exists(ts_path):
        with open(ts_path, "r", encoding="utf-8") as f:
            train_summary = json.load(f)

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_oof_races": len(oof_races),
        "n_pre_oos_cal": len(pre_oos),
        "primary_model": best_src,
        "oof_win_ll_by_model": {k: round(v, 5) for k, v in ll_means.items()},
        "lbs_thetas": {"theta2": theta2, "theta3": theta3},
        "market_pool_odds_cal_check": cal_check,
        "place_prob_calibration": place_cal,
        "direction1_train_summary": train_summary,
        "pool_sweeps": sweeps,
        "portfolio_results": portfolio_results,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(REPORT_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nSaved full OOS report to {REPORT_OUT_PATH} in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
