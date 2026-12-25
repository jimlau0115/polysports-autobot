"""
Strict Zero-Leakage 4-Fold Expanding Walk-Forward Training & Evaluation for Benter V4.1.
Does NOT modify `app/` or production pretrained artifacts.

V4.1 upgrades:
  - 66 features (adds raw jockey/trainer/horse win/t3 EB, prior-market EMA,
    class-neutral track-variant speed figure, pre-Val draw prior, 90d activity)
  - Drops SetAttention (cols 24, 25) from GBDT & Stage-2
  - Removes legacy >12x longshot shrinkage (proven worse on every fold)
  - Expands Stage-2 Cal block to ~200 races with strong ridge grid (15..600)
  - Adds exact convex `DirectMarketResidualLinear` (zero Stage-2 DoF)
  - Saves `p_v4`, `p_v4_direct`, and `p_v4_smartgap` for Step 3 real-dividend backtest
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.benter3_model import (
    _softmax_1d,
    assemble_v3_runner_vectors,
    compute_import_pp_flag,
    compute_market_excess_residual,
    detect_gear_change,
    encode_going_wetness,
    lookup_sectional_par,
    make_par_key,
    scale_early_split_diff,
)
from app.hkjc_engine import (
    _extract_nlp_steward_tags,
    _parse_beaten_lengths,
    _parse_time_to_seconds,
)
from scripts.benter4_proto import (
    NUM_V4_FEATURES,
    STAGE2_COL_NAMES,
    V4_FEATURE_NAMES,
    DirectMarketResidualLinear,
    DynamicBayesianStateTrackerV4,
    FastPlackettLuceGBDT,
    PlackettLuceLinearModel,
    build_stage2_design_matrix,
    finalize_v4_race_matrix,
    fit_stage2_convex,
    make_draw_prior_key,
)

SCRATCH_DIR = "/Users/jameslau/.gemini/antigravity/brain/6bf13ea3-90f2-4815-b22a-cafeec3786e1/scratch"
CORPUS_PATH = os.path.join(SCRATCH_DIR, "hkjc_corpus_v4.json")
HORSE_HIST_PATH = os.path.join(SCRATCH_DIR, "hkjc_horse_history_v4.json")
OOF_OUT_PATH = os.path.join(SCRATCH_DIR, "v4_oof_predictions.json")
SUMMARY_OUT_PATH = os.path.join(SCRATCH_DIR, "v4_train_summary.json")


def _parse_rating_mid(rating_band: str) -> float:
    m = re.match(r"(\d+)-(\d+)", str(rating_band or ""))
    if m:
        hi, lo = int(m.group(1)), int(m.group(2))
        return (hi + lo) / 2.0
    return 52.0


def build_sectional_pars_v4(
    races: List[Dict[str, Any]], cutoff_date: str
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float], Dict[str, float]]:
    """
    Strictly BEFORE `cutoff_date`, computes:
      1. `pars`: Track×Surface×Dist×Class sectional pars + `_pop_bias`
      2. `neutral_fin_pars`: class-neutral median winner finish time per `venue|surf_tag|dist`
      3. `draw_priors`: Empirical-Bayes draw-win excess per `venue|surf_tag|dist_band|draw_bucket`
    """
    buckets: Dict[str, Dict[str, List[float]]] = {}
    coarse_buckets: Dict[str, Dict[str, List[float]]] = {}
    neutral_fins: Dict[str, List[float]] = {}
    draw_stats: Dict[str, List[float]] = {}  # [starts, wins, exp_wins]

    for rc in races:
        if rc["date"] >= cutoff_date:
            continue
        venue = str(rc.get("venue") or "ST")
        surf = str(rc.get("surface") or "草地")
        dist = int(rc.get("distance_m") or 1200)
        rcls = str(rc.get("race_class") or "")
        surf_tag = "AWT" if "全天候" in surf else "TURF"
        raw_ru = [ru for ru in (rc.get("runners") or []) if float(ru.get("win_odds") or 0) > 1.0]
        if len(raw_ru) >= 5:
            imp = [1.0 / max(1.05, float(ru["win_odds"])) for ru in raw_ru]
            si = sum(imp)
            for idx_r, ru in enumerate(raw_ru):
                dk = make_draw_prior_key(venue, surf, dist, int(ru.get("draw") or 6))
                ds = draw_stats.setdefault(dk, [0.0, 0.0, 0.0])
                ds[0] += 1.0
                ds[1] += 1.0 if int(ru.get("pos") or 99) == 1 else 0.0
                ds[2] += imp[idx_r] / si

        # Winner finish time for class-neutral par
        for ru in rc.get("runners") or []:
            if int(ru.get("pos") or 99) == 1:
                ft_s = _parse_time_to_seconds(str(ru.get("finish_time") or ""))
                if ft_s and 45.0 <= ft_s <= 170.0:
                    neutral_fins.setdefault(f"{venue}|{surf_tag}|{dist}", []).append(ft_s)
                break

        sec_map = rc.get("sectionals") or {}
        if not sec_map:
            continue
        k_fine = make_par_key(venue, surf, dist, rcls)
        k_coarse = f"{venue}|{surf_tag}|{dist}"
        k_any = f"ANY|{surf_tag}|{dist}"

        e4_vals: List[float] = []
        l4_vals: List[float] = []
        w_fin_sec: Optional[float] = None
        for ru in rc.get("runners") or []:
            if int(ru.get("pos") or 99) == 1 and w_fin_sec is None:
                ft_s = _parse_time_to_seconds(str(ru.get("finish_time") or ""))
                if ft_s and 45.0 <= ft_s <= 170.0:
                    w_fin_sec = ft_s
            if int(ru.get("pos") or 99) > 12:
                continue
            sr = sec_map.get(str(ru["horse_no"])) or {}
            splits = sr.get("splits") or []
            if splits and 10.0 <= float(splits[0]) <= 30.0:
                e4_vals.append(float(splits[0]))
            l4 = sr.get("last400")
            if l4 and 18.0 <= float(l4) <= 29.5:
                l4_vals.append(float(l4))
        if not l4_vals:
            continue
        e4_m = float(np.median(e4_vals)) if e4_vals else 24.0
        l4_m = float(np.median(l4_vals))
        for bkt, kk in ((buckets, k_fine), (coarse_buckets, k_coarse), (coarse_buckets, k_any)):
            d = bkt.setdefault(kk, {"e4": [], "l4": [], "fin": []})
            d["e4"].append(e4_m)
            d["l4"].append(l4_m)
            if w_fin_sec is not None:
                d["fin"].append(w_fin_sec)

    pars: Dict[str, Dict[str, float]] = {}
    for bkt in (coarse_buckets, buckets):
        for k, d in bkt.items():
            if len(d["l4"]) < 3:
                continue
            e4_arr = np.asarray(d["e4"], dtype=np.float64)
            l4_arr = np.asarray(d["l4"], dtype=np.float64)
            fin_arr = np.asarray(d["fin"], dtype=np.float64) if d["fin"] else np.zeros(0)
            e4_par = float(np.median(e4_arr)) if len(e4_arr) else 24.0
            l4_par = float(np.median(l4_arr))
            fin_par = float(np.median(fin_arr)) if len(fin_arr) else 0.0
            slope = 0.35
            if len(e4_arr) >= 12 and float(np.var(e4_arr)) > 0.05:
                cov = float(np.mean((e4_arr - np.mean(e4_arr)) * (l4_arr - np.mean(l4_arr))))
                slope = min(0.75, max(0.05, -cov / max(0.05, float(np.var(e4_arr)))))
            pars[k] = {
                "early400_par": round(e4_par, 3),
                "last400_par": round(l4_par, 3),
                "pace_slope": round(slope, 3),
                "finish_par": round(fin_par, 3),
            }

    l4_res_list: List[float] = []
    f4_res_list: List[float] = []
    sf_res_list: List[float] = []
    for rc in races:
        if rc["date"] >= cutoff_date:
            continue
        sec_map = rc.get("sectionals") or {}
        par_info = lookup_sectional_par(
            pars,
            str(rc.get("venue") or "ST"),
            str(rc.get("surface") or "草地"),
            int(rc.get("distance_m") or 1200),
            str(rc.get("race_class") or ""),
        )
        dist_rc = int(rc.get("distance_m") or 1200)
        rc_fins = [
            _parse_time_to_seconds(str(ru.get("finish_time") or ""))
            for ru in rc.get("runners") or []
            if int(ru.get("pos") or 99) <= 12
        ]
        rc_fins_v = [fv for fv in rc_fins if fv and 40.0 <= fv <= 180.0]
        rc_med_f = float(np.median(rc_fins_v)) if rc_fins_v else 0.0
        for ru in rc.get("runners") or []:
            ft_u = _parse_time_to_seconds(str(ru.get("finish_time") or ""))
            if rc_med_f > 20.0 and ft_u and 40.0 <= ft_u <= 180.0:
                wl = float(ru.get("weight_lbs") or 125.0)
                sf_res_list.append(
                    max(-1.25, min(1.25, ((rc_med_f - ft_u) * (1200.0 / max(800, dist_rc))) + (wl - 126.0) * 0.028))
                )
        if not sec_map:
            continue
        e4_p = float(par_info["early400_par"])
        l4_p = float(par_info["last400_par"])
        ps = float(par_info["pace_slope"])
        e4_vals = [
            float(sv["splits"][0])
            for sv in sec_map.values()
            if isinstance(sv, dict) and sv.get("splits") and 10.0 <= float(sv["splits"][0]) <= 30.0
        ]
        r_e4_med = float(np.median(e4_vals)) if e4_vals else e4_p
        adj_l4 = l4_p + ps * (e4_p - r_e4_med)
        for ru in rc.get("runners") or []:
            sr = sec_map.get(str(ru["horse_no"])) or {}
            l4 = sr.get("last400")
            splits = sr.get("splits") or []
            f4 = float(splits[0]) if splits and 10.0 <= float(splits[0]) <= 30.0 else None
            if l4 and 17.0 <= float(l4) <= 29.5:
                l4_res_list.append(max(-1.20, min(1.20, adj_l4 - float(l4))))
            if f4 is not None:
                f4_res_list.append(max(-1.20, min(1.20, scale_early_split_diff(e4_p, f4))))

    pars["_pop_bias"] = {
        "l4_bias": round(float(np.mean(l4_res_list)) if l4_res_list else 0.0, 4),
        "f4_bias": round(float(np.mean(f4_res_list)) if f4_res_list else 0.0, 4),
        "sf_bias": round(float(np.mean(sf_res_list)) if sf_res_list else 0.0, 4),
    }

    neutral_fin_pars = {
        k: round(float(np.median(v)), 3)
        for k, v in neutral_fins.items()
        if len(v) >= 3
    }
    draw_priors = {
        dk: round(max(-0.15, min(0.15, (w - ew) / (st + 40.0))), 5)
        for dk, (st, w, ew) in draw_stats.items()
    }
    return pars, neutral_fin_pars, draw_priors


def build_chronological_dataset_v4(
    races: List[Dict[str, Any]],
    horse_hist: Dict[str, Dict[str, Any]],
    sire_map: Dict[str, str],
    sectional_pars: Dict[str, Dict[str, float]],
    neutral_fin_pars: Dict[str, float],
    draw_priors: Dict[str, float],
    import_cats: Dict[str, str],
    max_date_inclusive: str = "9999-12-31",
) -> List[Dict[str, Any]]:
    tracker = DynamicBayesianStateTrackerV4()
    tracker.sectional_pars = sectional_pars
    tracker.draw_track_priors = draw_priors
    horse_last_run: Dict[str, Dict[str, Any]] = {}
    horse_recent_pos: Dict[str, List[int]] = {}
    horse_incidents: Dict[str, Dict[str, Any]] = {}

    dataset: List[Dict[str, Any]] = []
    curr_meeting_date = ""
    day_draw_bias_by_surf: Dict[str, float] = {"turf": 0.0, "awt": 0.0}
    day_pace_bias_by_surf: Dict[str, float] = {"turf": 0.0, "awt": 0.0}
    day_track_variant_by_surf: Dict[str, float] = {"turf": 0.0, "awt": 0.0}
    day_fin_deltas_by_surf: Dict[str, List[float]] = {"turf": [], "awt": []}
    day_jockey_form: Dict[str, float] = {}
    day_trainer_form: Dict[str, float] = {}

    for race in races:
        r_date = race["date"]
        if r_date > max_date_inclusive:
            break
        if r_date != curr_meeting_date:
            curr_meeting_date = r_date
            day_draw_bias_by_surf = {"turf": 0.0, "awt": 0.0}
            day_pace_bias_by_surf = {"turf": 0.0, "awt": 0.0}
            day_track_variant_by_surf = {"turf": 0.0, "awt": 0.0}
            day_fin_deltas_by_surf = {"turf": [], "awt": []}
            day_jockey_form = {}
            day_trainer_form = {}

        raw_runners = [r for r in (race.get("runners") or []) if float(r.get("win_odds") or 0) > 1.0]
        if len(raw_runners) < 5:
            continue

        raw_runners.sort(key=lambda x: int(x.get("horse_no") or 0))
        n = len(raw_runners)
        dist_m = int(race.get("distance_m") or 1200)
        venue = str(race.get("venue") or "ST")
        surface = str(race.get("surface") or "草地")
        going = str(race.get("going") or "好地")
        wetness_v = encode_going_wetness(going)
        r_cls = str(race.get("race_class") or "")
        is_hv = 1.0 if venue == "HV" else 0.0
        is_awt = 1.0 if "全天候" in surface else 0.0
        surf_tag = "awt" if is_awt > 0.5 else "turf"
        surf_key = "AWT" if is_awt > 0.5 else "TURF"
        day_draw_bias = day_draw_bias_by_surf[surf_tag]
        day_pace_bias = day_pace_bias_by_surf[surf_tag]
        day_track_variant = day_track_variant_by_surf[surf_tag]
        day_fin_deltas = day_fin_deltas_by_surf[surf_tag]
        is_narrow = 1.0 if ("C+3" in surface or "C " in surface or surface.endswith("C")) else 0.0
        mid_rating = _parse_rating_mid(race.get("rating_band", ""))

        win_odds_arr = np.array([float(r["win_odds"]) for r in raw_runners], dtype=np.float64)
        raw_imp = 1.0 / np.maximum(1.05, win_odds_arr)
        mkt_probs = raw_imp / float(np.sum(raw_imp))
        mkt_log_probs = np.log(np.clip(mkt_probs, 1e-5, 0.99))

        weights_lbs = np.array([float(r.get("weight_lbs") or 125.0) for r in raw_runners], dtype=np.float64)
        mean_w = float(np.mean(weights_lbs))
        std_w = max(2.5, float(np.std(weights_lbs)))

        pre_ratings_tmp = []
        for r in raw_runners:
            hc = str(r.get("horse_code") or "").strip()
            h_runs = horse_hist.get(hc) or {}
            run_rec = h_runs.get(r_date) or {}
            lr = horse_last_run.get(hc) or {}
            rt_now = float(run_rec["rating"]) if run_rec.get("rating") is not None else float(lr.get("rating", mid_rating))
            pre_ratings_tmp.append(rt_now)
        mean_field_rt = float(np.mean(pre_ratings_tmp))

        gate_speeds = []
        prior_infos = []
        extra_infos = []
        recent_lists = []
        ratings_actual = []
        rating_deltas = []
        days_list = []
        cen_boosts = []

        for idx_r, r in enumerate(raw_runners):
            hc = str(r.get("horse_code") or "").strip()
            rec_pos = list(horse_recent_pos.get(hc) or [])
            recent_lists.append(rec_pos)
            lr = horse_last_run.get(hc) or {}
            inc = horse_incidents.get(hc) or {}
            jk_n = str(r.get("jockey") or "").strip()
            tr_n = str(r.get("trainer") or "").strip()
            draw_i = int(r.get("draw") or 6)

            if lr.get("date"):
                try:
                    d0 = datetime.strptime(lr["date"], "%Y-%m-%d")
                    d1 = datetime.strptime(r_date, "%Y-%m-%d")
                    d_since = max(3, min(180, (d1 - d0).days))
                except Exception:
                    d_since = 21
            else:
                d_since = 0 if not rec_pos else 28
            days_list.append(d_since)

            rt_val = pre_ratings_tmp[idx_r]
            ratings_actual.append(rt_val)
            prev_rt = float(lr.get("rating", rt_val))
            rating_deltas.append(rt_val - prev_rt if lr.get("rating") is not None else 0.0)

            p_info = tracker.predict_prior(
                horse_code=hc,
                trainer=tr_n,
                jockey=jk_n,
                distance_m=dist_m,
                surface=surface,
                rating=rt_val,
                mean_field_rating=mean_field_rt,
                days_since_last=d_since,
                recent_positions=rec_pos,
                venue_code=venue,
                going=going,
                sire=str(sire_map.get(hc) or ""),
            )
            prior_infos.append(p_info)
            extra_infos.append(
                tracker.predict_v4_extras(
                    horse_code=hc,
                    trainer=tr_n,
                    jockey=jk_n,
                    venue_code=venue,
                    surface=surface,
                    distance_m=dist_m,
                    race_class=r_cls,
                    draw=draw_i,
                    race_date=r_date,
                )
            )

            style = inc.get("style") or ""
            base_gs = 82.0 if style == "LEADER" else 72.0 if style == "ON_PACE" else 50.0 if style == "CLOSER" else 62.0
            if base_gs == 62.0 and rec_pos:
                avg_rp = sum(rec_pos[:2]) / max(1, len(rec_pos[:2]))
                base_gs = 72.0 if avg_rp <= 4.0 else (51.0 if avg_rp >= 9.0 else 62.0)
            gs_cont = base_gs + float(p_info["first400_par_edge"]) * 24.0
            gate_speeds.append(max(35.0, min(98.0, gs_cont)))

            c_b = float(inc.get("censored_boost") or 0.0)
            if c_b == 0.0 and len(rec_pos) >= 2 and rec_pos[0] >= 7 and min(rec_pos[1:3]) <= 3 and draw_i <= 9:
                c_b = 0.25
            cen_boosts.append(c_b)

        gs_arr = np.asarray(gate_speeds, dtype=np.float64)
        gs_mean = float(np.mean(gs_arr))
        gs_std = max(5.0, float(np.std(gs_arr)))
        rt_arr = np.asarray(ratings_actual, dtype=np.float64)
        rt_mean = float(np.mean(rt_arr))
        rt_std = max(2.0, float(np.std(rt_arr)))

        X = np.zeros((n, NUM_V4_FEATURES), dtype=np.float64)
        cur_bws: List[float] = []
        cur_gears: List[str] = []
        for i, r in enumerate(raw_runners):
            hc = str(r.get("horse_code") or "").strip()
            h_runs = horse_hist.get(hc) or {}
            run_rec = h_runs.get(r_date) or {}
            lr = horse_last_run.get(hc) or {}
            draw = int(r.get("draw") or 6)
            draw_norm = (draw - (n + 1) / 2.0) / max(3.5, n / 2.0)
            dist_norm = (dist_m - 1400.0) / 400.0
            gs_z = (gs_arr[i] - gs_mean) / gs_std
            w_z = (weights_lbs[i] - mean_w) / std_w
            rt_z = (rt_arr[i] - rt_mean) / rt_std
            rec_pos = recent_lists[i]
            if rec_pos:
                ws = [0.78 ** j for j in range(len(rec_pos))]
                f_score = sum(w * ((7.5 - p) / 11.0) for w, p in zip(ws, rec_pos)) / max(0.01, sum(ws))
            else:
                f_score = 0.0
            pi = prior_infos[i]
            ex_i = extra_infos[i]
            style_closer_tend = (62.0 - gs_arr[i]) / 20.0

            cur_bw = float(run_rec.get("body_weight") or r.get("body_weight") or 0.0)
            prev_bw = float(lr.get("body_weight") or 0.0)
            bw_delta_z = max(-2.25, min(2.25, (cur_bw - prev_bw) / 20.0)) if (cur_bw > 700 and prev_bw > 700) else 0.0
            cur_bws.append(cur_bw)

            g_now = str(run_rec.get("gear") or "").strip()
            g_prev = lr.get("gear")
            cur_gears.append(g_now)
            gear_chg_val = detect_gear_change(g_now, str(g_prev) if g_prev is not None else None)

            jk_n = str(r.get("jockey") or "").strip()
            tr_n = str(r.get("trainer") or "").strip()
            hot_hand_val = max(-1.0, min(1.0, 0.60 * float(day_jockey_form.get(jk_n, 0.0)) + 0.40 * float(day_trainer_form.get(tr_n, 0.0))))
            imp_pp_val = compute_import_pp_flag(str(import_cats.get(hc) or ""), int(pi["starts_known"]))

            _, x_v3_i = assemble_v3_runner_vectors(
                bayes_prior=pi,
                form_score=f_score,
                trial_edge=0.0,
                odds_velocity=0.0,
                cross_pool_ratio=1.0,
                weight_diff_z=w_z,
                rating_z=rt_z,
                rating_delta=rating_deltas[i],
                draw_norm=draw_norm,
                dist_norm=dist_norm,
                is_hv=is_hv,
                is_awt=is_awt,
                is_narrow=is_narrow,
                gate_speed_z=gs_z,
                censored_boost=cen_boosts[i],
                days_since_last=days_list[i],
                day_draw_bias=day_draw_bias,
                day_pace_bias=day_pace_bias,
                style_closer_tend=style_closer_tend,
                going_wetness=wetness_v,
                gear_change=gear_chg_val,
                body_weight_delta_z=bw_delta_z,
                day_track_variant=day_track_variant,
                intraday_hot_hand=hot_hand_val,
                import_pp_flag=imp_pp_val,
                is_low_sample_newcomer=(pi["starts_known"] < 2),
            )
            X[i, :41] = x_v3_i
            X[i, 41] = ex_i["jockey_eb_mu"]
            X[i, 42] = ex_i["trainer_eb_mu"]
            X[i, 43] = ex_i["class_delta"]
            X[i, 44] = ex_i["same_cd_top3_eb"]
            X[i, 45] = ex_i["recent_margin_edge"]
            X[i, 53] = ex_i["horse_win_eb"]
            X[i, 54] = ex_i["jockey_raw_win_eb"]
            X[i, 55] = ex_i["jockey_raw_t3_eb"]
            X[i, 56] = ex_i["trainer_raw_win_eb"]
            X[i, 57] = ex_i["trainer_raw_t3_eb"]
            X[i, 58] = ex_i["horse_raw_win_eb"]
            X[i, 59] = ex_i["horse_raw_t3_eb"]
            X[i, 60] = ex_i["horse_prev_mkt_ema"]
            X[i, 62] = ex_i["abs_speed_fig"]
            X[i, 64] = ex_i["draw_track_prior"]
            X[i, 65] = ex_i["runs_in_90d_norm"]

        finalize_v4_race_matrix(X)
        ord_idx = np.argsort([int(r["pos"]) + 0.01 * i for i, r in enumerate(raw_runners)], kind="mergesort")

        dataset.append(
            {
                "race_id": race["race_id"],
                "date": r_date,
                "venue": venue,
                "race_no": int(race.get("race_no") or 1),
                "distance_m": dist_m,
                "surface": surface,
                "going": going,
                "race_class": r_cls,
                "horse_nos": [int(r["horse_no"]) for r in raw_runners],
                "win_odds": win_odds_arr.tolist(),
                "finish_pos": [int(r["pos"]) for r in raw_runners],
                "dead_heat_any": any(bool(r.get("dead_heat")) for r in raw_runners),
                "dividends": race.get("dividends") or {},
                "X": X,
                "mkt_probs": mkt_probs,
                "mkt_log_probs": mkt_log_probs,
                "ord_idx": ord_idx,
            }
        )

        # ---- Post-race sequential state updates ----
        sec_map = race.get("sectionals") or {}
        inc_map = race.get("incidents") or {}
        par_info = lookup_sectional_par(sectional_pars, venue, surface, dist_m, r_cls)
        e4_par = float(par_info["early400_par"])
        l4_par = float(par_info["last400_par"])
        pace_sl = float(par_info["pace_slope"])

        e4_list = [
            float(sv["splits"][0])
            for sv in sec_map.values()
            if isinstance(sv, dict) and sv.get("splits") and 10.0 <= float(sv["splits"][0]) <= 30.0
        ]
        race_e4_med = float(np.median(e4_list)) if e4_list else e4_par
        adj_l4_par = l4_par + pace_sl * (e4_par - race_e4_med)

        par_fin = float(par_info.get("finish_par") or 0.0)
        neutral_par_fin = float(neutral_fin_pars.get(f"{venue}|{surf_key}|{dist_m}") or par_fin or 0.0)
        w_fin_time = None
        all_fin_times: List[float] = []
        for r in raw_runners:
            ft_tmp = _parse_time_to_seconds(str(r.get("finish_time") or ""))
            if ft_tmp and 40.0 <= ft_tmp <= 180.0:
                if int(r["pos"]) == 1 and w_fin_time is None:
                    w_fin_time = ft_tmp
                if int(r["pos"]) <= 12:
                    all_fin_times.append(ft_tmp)
        if par_fin > 20.0 and w_fin_time:
            day_fin_deltas.append(max(-2.5, min(2.5, w_fin_time - par_fin)))
        day_variant_norm = float(np.median(day_fin_deltas)) if day_fin_deltas else 0.0
        race_med_fin = float(np.median(all_fin_times)) if all_fin_times else ((par_fin + day_variant_norm + 0.65) if par_fin > 20.0 else 0.0)

        outcomes = []
        w_draw = None
        w_inrun_first = None
        for i, r in enumerate(raw_runners):
            h_no = int(r["horse_no"])
            hc = str(r.get("horse_code") or "").strip()
            pos = int(r["pos"])
            if pos == 1:
                w_draw = int(r.get("draw") or 6)
                in_nums = [int(x) for x in re.findall(r"\d+", str(r.get("in_running") or ""))]
                w_inrun_first = in_nums[0] if in_nums else None

            bm = _parse_beaten_lengths(str(r.get("beaten_margin") or ""), pos)
            sec_r = sec_map.get(str(h_no)) or sec_map.get(h_no) or {}
            l4 = sec_r.get("last400")
            splits = sec_r.get("splits") or []
            f4 = float(splits[0]) if splits and 10.0 <= float(splits[0]) <= 30.0 else None

            par_diff = (adj_l4_par - float(l4)) if (l4 and 17.0 <= float(l4) <= 29.5) else None
            f400_diff = scale_early_split_diff(e4_par, f4) if (f4 is not None) else None

            in_nums = [int(x) for x in re.findall(r"\d+", str(r.get("in_running") or ""))]
            inc_txt = str(inc_map.get(str(h_no)) or inc_map.get(h_no) or "")
            nlp = _extract_nlp_steward_tags(inc_txt)
            g_loss = 0.0
            if in_nums and len(in_nums) >= 2:
                gain = in_nums[0] - pos
                if "外疊" in inc_txt or "受困" in inc_txt:
                    g_loss = 0.35
                elif gain >= 3 and (par_diff or 0.0) > 0.15:
                    g_loss = min(0.35, gain * 0.05)

            r_fin_s = _parse_time_to_seconds(str(r.get("finish_time") or ""))
            var_sf = None
            abs_sf = None
            w_lbs = float(r.get("weight_lbs") or 125.0)
            if race_med_fin > 20.0 and r_fin_s and r_fin_s > 20.0:
                var_sf = ((race_med_fin - r_fin_s) * (1200.0 / max(800, dist_m))) - 0.18 * day_variant_norm + (w_lbs - 126.0) * 0.028
            if neutral_par_fin > 20.0 and r_fin_s and r_fin_s > 20.0:
                abs_sf = ((neutral_par_fin + day_variant_norm - r_fin_s) * (1200.0 / max(800, dist_m))) + (w_lbs - 126.0) * 0.028

            outcomes.append(
                {
                    "horse_code": hc,
                    "trainer": str(r.get("trainer") or ""),
                    "jockey": str(r.get("jockey") or ""),
                    "sire": str(sire_map.get(hc) or ""),
                    "finish_pos": pos,
                    "field_size": n,
                    "beaten_lengths": bm,
                    "mkt_win_prob": float(mkt_probs[i]),
                    "par_last400_diff": par_diff,
                    "first400_par_diff": f400_diff,
                    "ground_loss_score": g_loss,
                    "censored_boost": nlp["boost"],
                    "variant_speed_fig": var_sf,
                    "abs_speed_fig": abs_sf,
                    "rating": ratings_actual[i],
                }
            )

            if hc:
                rp = horse_recent_pos.setdefault(hc, [])
                rp.insert(0, pos)
                del rp[6:]
                horse_last_run[hc] = {"date": r_date, "rating": ratings_actual[i], "body_weight": cur_bws[i], "gear": cur_gears[i]}
                first_call = in_nums[0] if in_nums else None
                st_inferred = (
                    "LEADER" if (first_call and first_call <= 2)
                    else "ON_PACE" if (first_call and first_call <= 5)
                    else "CLOSER" if (first_call and first_call >= 9)
                    else "MIDFIELD"
                )
                horse_incidents[hc] = {"censored_boost": nlp["boost"], "style": st_inferred}

            perf_res = compute_market_excess_residual(pos, n, float(mkt_probs[i]))
            jk_u = str(r.get("jockey") or "").strip()
            tr_u = str(r.get("trainer") or "").strip()
            if jk_u:
                day_jockey_form[jk_u] = max(-0.45, min(0.45, 0.70 * float(day_jockey_form.get(jk_u, 0.0)) + 0.30 * perf_res))
            if tr_u:
                day_trainer_form[tr_u] = max(-0.45, min(0.45, 0.70 * float(day_trainer_form.get(tr_u, 0.0)) + 0.30 * perf_res))

        tracker.update_race(
            {"date": r_date, "venue_code": venue, "distance_m": dist_m, "surface": surface, "going": going, "race_class": r_cls},
            outcomes,
        )

        if par_fin > 20.0 and w_fin_time:
            day_track_variant_by_surf[surf_tag] = max(-1.5, min(1.5, 0.65 * day_track_variant_by_surf[surf_tag] + 0.35 * max(-2.2, min(2.2, w_fin_time - par_fin))))
        if w_draw is not None and (dist_m != 1000 or venue == "HV"):
            sig_d = 0.12 if w_draw >= 9 else (-0.10 if w_draw <= 3 else 0.0)
            day_draw_bias_by_surf[surf_tag] = max(-0.22, min(0.22, 0.85 * day_draw_bias_by_surf[surf_tag] + 0.15 * sig_d))
        if w_inrun_first is not None:
            sig_p = 0.12 if w_inrun_first >= 7 else (-0.12 if w_inrun_first <= 2 else 0.0)
            day_pace_bias_by_surf[surf_tag] = max(-0.22, min(0.22, 0.85 * day_pace_bias_by_surf[surf_tag] + 0.15 * sig_p))

    return dataset


def define_walk_forward_folds(races: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """4 consecutive expanding walk-forward folds with ~110 Val-ES and ~200 Cal races."""
    dates = sorted({r["date"] for r in races})
    d_set = [r["date"] for r in races]

    def _count(d0: str, d1: str) -> int:
        return sum(1 for x in d_set if d0 <= x <= d1)

    def _shift(iso: str, days: int) -> str:
        return (datetime.strptime(iso, "%Y-%m-%d").date() + timedelta(days=days)).isoformat()

    max_date = dates[-1]
    raw_test_blocks = [
        ("Fold1_2025Q4", "2025-10-01", "2025-12-31"),
        ("Fold2_2026Q1", "2026-01-01", "2026-03-31"),
        ("Fold3_2026Q2", "2026-04-01", "2026-07-20"),
        ("Fold4_2026Q4", "2026-10-01", max_date),
    ]

    folds: List[Dict[str, str]] = []
    for name, t_start, t_end in raw_test_blocks:
        if _count(t_start, t_end) < 50:
            continue
        cal_hi = _shift(t_start, -8)
        elig_cal = sorted([d for d in dates if d <= cal_hi], reverse=True)
        cal_cnt = 0
        cal_lo = cal_hi
        for d in elig_cal:
            cal_cnt += _count(d, d)
            cal_lo = d
            if cal_cnt >= 200:
                break

        val_hi = _shift(cal_lo, -8)
        elig_val = sorted([d for d in dates if d <= val_hi], reverse=True)
        val_cnt = 0
        val_lo = val_hi
        for d in elig_val:
            val_cnt += _count(d, d)
            val_lo = d
            if val_cnt >= 110:
                break

        tr_hi = _shift(val_lo, -8)
        folds.append({
            "name": name,
            "train_end": tr_hi,
            "val_start": val_lo,
            "val_end": val_hi,
            "cal_start": cal_lo,
            "cal_end": cal_hi,
            "test_start": t_start,
            "test_end": t_end,
        })
    return folds


def paired_bootstrap_ci(diffs: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> Dict[str, float]:
    n = len(diffs)
    if n < 2:
        return {"mean": 0.0, "se": 0.0, "t_stat": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_one_sided": 1.0}
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1))
    se_d = sd_d / math.sqrt(n)
    t_stat = mean_d / max(1e-12, se_d)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[b] = float(np.mean(diffs[idx]))
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    p_one = float(np.mean(boot_means >= 0.0))
    return {
        "mean": round(mean_d, 6),
        "se": round(se_d, 6),
        "t_stat": round(t_stat, 3),
        "ci_lo": round(float(ci_lo), 6),
        "ci_hi": round(float(ci_hi), 6),
        "p_one_sided": round(p_one, 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        races = json.load(f)["races"]
    races.sort(key=lambda r: (r["date"], int(r["race_no"])))
    with open(HORSE_HIST_PATH, "r", encoding="utf-8") as f:
        hh = json.load(f)
    horse_hist = hh.get("runs_by_horse") or {}
    sire_map = hh.get("sires") or {}
    import_cats = hh.get("import_cats") or {}

    print(f"Loaded {len(races)} races, {len(horse_hist)} horses, {len(sire_map)} sires, {len(import_cats)} import_cats.")
    folds = define_walk_forward_folds(races)
    print(f"Configured {len(folds)} strict V4.1 purged walk-forward folds (Val~110, Cal~200):")
    for fd in folds:
        print(" ", fd)

    warmup_skip = 120
    pooled_mkt_ll: List[float] = []
    pooled_lin_ll: List[float] = []
    pooled_gbdt_ll: List[float] = []
    pooled_models: Dict[str, List[float]] = {
        "mkt_only": [],
        "mkt_flb_piecewise": [],
        "direct_resid_lin": [],
        "mkt_plus_fund_lin": [],
        "mkt_plus_fund_gbdt": [],
        "mkt_plus_res_gbdt": [],
        "full_v41_stage2": [],
    }
    agg_gbdt_gain: Dict[int, float] = {}
    agg_direct_w: Dict[str, List[float]] = {}
    fold_summaries: List[Dict[str, Any]] = []
    oof_records: List[Dict[str, Any]] = []

    for f_idx, fd in enumerate(folds):
        ft0 = time.perf_counter()
        print("\n" + "=" * 82)
        print(f"FOLD {f_idx + 1}: {fd['name']} | Train<={fd['train_end']} | Val {fd['val_start']}..{fd['val_end']} | Cal {fd['cal_start']}..{fd['cal_end']} | Test {fd['test_start']}..{fd['test_end']}")

        sec_pars, neutral_fin_pars, draw_priors = build_sectional_pars_v4(races, cutoff_date=fd["val_start"])
        dataset = build_chronological_dataset_v4(
            races, horse_hist, sire_map, sec_pars, neutral_fin_pars, draw_priors, import_cats,
            max_date_inclusive=fd["test_end"],
        )

        train_items = [d for d in dataset[warmup_skip:] if d["date"] <= fd["train_end"]]
        val_items = [d for d in dataset if fd["val_start"] <= d["date"] <= fd["val_end"]]
        cal_items = [d for d in dataset if fd["cal_start"] <= d["date"] <= fd["cal_end"]]
        test_items = [d for d in dataset if fd["test_start"] <= d["date"] <= fd["test_end"]]
        print(f"  Sizes -> Train={len(train_items)}, Val-ES={len(val_items)}, Cal={len(cal_items)}, OOS-Test={len(test_items)}")

        # 1. Stage-1 Pure Fundamental Linear PL Ridge
        lin_tr = [(d["X"], d["ord_idx"]) for d in train_items]
        lin_va = [(d["X"], d["ord_idx"]) for d in val_items]
        best_l2 = 150.0
        best_lin_ll = float("inf")
        best_lin: Optional[PlackettLuceLinearModel] = None
        for l2_cand in (10.0, 40.0, 150.0, 500.0, 1500.0):
            m_lin = PlackettLuceLinearModel()
            m_lin.fit(lin_tr, l2=l2_cand, top_k=3)
            v_ll = m_lin.eval_win_ll(lin_va)
            if v_ll < best_lin_ll:
                best_lin_ll = v_ll
                best_l2 = l2_cand
                best_lin = m_lin
        assert best_lin is not None
        print(f"  Fund Linear Ridge: best_l2={best_l2} | Val_Fund_LL={best_lin_ll:.5f} | top5={best_lin.top_features(V4_FEATURE_NAMES, 5)}")

        # 2. Stage-1 Pure Fundamental FastPlackettLuceGBDT (NO SetAttention)
        gbdt = FastPlackettLuceGBDT()
        gbdt_fit = gbdt.fit(
            [(d["X"], d["mkt_log_probs"], d["ord_idx"]) for d in train_items],
            val_races=[(d["X"], d["mkt_log_probs"], d["ord_idx"]) for d in val_items],
            n_trees=180,
            max_depth=3,
            learning_rate=0.045,
            l2_reg=55.0,
            min_child_hess=20.0,
            subsample=0.80,
            colsample=0.75,
            max_bins=24,
            beta_mkt=0.0,
            early_stop_rounds=22,
            seed=42 + f_idx,
        )
        print(f"  Fund GBDT: {gbdt_fit}")
        for fi, gn in gbdt.feature_gain.items():
            agg_gbdt_gain[fi] = agg_gbdt_gain.get(fi, 0.0) + gn

        # 3. DirectMarketResidualLinear (zero Stage-2 DoF!)
        best_lam_w = 1500.0
        best_dir_ll = float("inf")
        best_dir: Optional[DirectMarketResidualLinear] = None
        for lw in (200.0, 600.0, 1500.0, 4000.0, 10000.0):
            dm = DirectMarketResidualLinear()
            dm.fit(train_items, lam_w=lw, lam_mkt=25.0, lam_flb=25.0)
            v_ll = dm.eval_win_ll(val_items)
            if v_ll < best_dir_ll:
                best_dir_ll = v_ll
                best_lam_w = lw
                best_dir = dm
        assert best_dir is not None
        dw_named = best_dir.named_weights(V4_FEATURE_NAMES)
        for kn, kv in dw_named.items():
            agg_direct_w.setdefault(kn, []).append(kv)
        pos_top = sorted(dw_named.items(), key=lambda x: -x[1])[:4]
        neg_top = sorted(dw_named.items(), key=lambda x: x[1])[:4]
        print(f"  DirectResidLin: best_lam_w={best_lam_w} | Val_LL={best_dir_ll:.5f} | +:{[(k, round(v,4)) for k,v in pos_top]} | -:{[(k, round(v,4)) for k,v in neg_top]}")

        # 4. Stage-1B Market-Residual GBDT (stronger reg, beta_mkt=1.0)
        res_gbdt = FastPlackettLuceGBDT()
        res_fit = res_gbdt.fit(
            [(d["X"], d["mkt_log_probs"], d["ord_idx"]) for d in train_items],
            val_races=[(d["X"], d["mkt_log_probs"], d["ord_idx"]) for d in val_items],
            n_trees=60,
            max_depth=2,
            learning_rate=0.04,
            l2_reg=250.0,
            min_child_hess=35.0,
            subsample=0.80,
            colsample=0.75,
            max_bins=24,
            beta_mkt=1.0,
            early_stop_rounds=14,
            seed=142 + f_idx,
        )
        print(f"  Residual GBDT (beta_mkt=1.0, l2=250): {res_fit}")

        # 5. Stabilized Stage-2 combiner on ~200-race Cal fold
        def _design_for(item: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            fl = best_lin.predict(item["X"])
            fg = gbdt.predict_residual(item["X"])
            fg = fg - float(np.mean(fg))
            rd = best_dir.predict_residual(item["X"], item["mkt_log_probs"], item["win_odds"])
            rg = res_gbdt.predict_residual(item["X"]) if res_gbdt.trees else np.zeros_like(fg)
            rg = rg - float(np.mean(rg))
            Z = build_stage2_design_matrix(item["mkt_log_probs"], item["win_odds"], fl, fg, rd, rg)
            return Z, fl, fg, rd

        cal_blocks = []
        for item in cal_items:
            Z_c, _, _, _ = _design_for(item)
            cal_blocks.append((Z_c, int(item["ord_idx"][0])))

        lam_grid = (15.0, 40.0, 100.0, 250.0, 600.0)
        w_full, best_lam, cv_ll = fit_stage2_convex(cal_blocks, lam_grid=lam_grid)
        print(
            f"  Stage-2 Full (lam={best_lam}, CV_LL={cv_ll:.5f}): "
            + ", ".join(f"{nm}={val:+.4f}" for nm, val in zip(STAGE2_COL_NAMES, w_full))
        )

        # Sub-models on exact same cal fold
        w_flb, _, _ = fit_stage2_convex(cal_blocks, lam_grid=lam_grid, active_mask=np.array([True, True, True, False, False, False, False]))
        w_mlin, _, _ = fit_stage2_convex(cal_blocks, lam_grid=lam_grid, active_mask=np.array([True, False, False, True, False, False, False]))
        w_mgb, _, _ = fit_stage2_convex(cal_blocks, lam_grid=lam_grid, active_mask=np.array([True, False, False, False, True, False, False]))
        w_mres, _, _ = fit_stage2_convex(cal_blocks, lam_grid=lam_grid, active_mask=np.array([True, False, False, False, False, False, True]))

        # 6. Strict OOS evaluation
        f_mkt, f_lin, f_gb, f_dir, f_sg, f_full = [], [], [], [], [], []
        mkt_t1 = full_t1 = dir_t1 = sg_t1 = 0
        for item in test_items:
            Z_t, fl, fg, rd = _design_for(item)
            w_idx = int(item["ord_idx"][0])
            p_mkt = item["mkt_probs"]
            p_lin = _softmax_1d(fl)
            p_gb = _softmax_1d(fg)
            p_flb = _softmax_1d(Z_t @ w_flb)
            p_dir = _softmax_1d(best_dir.predict_logits(item["X"], item["mkt_log_probs"], item["win_odds"]))
            p_mlin = _softmax_1d(Z_t @ w_mlin)
            p_sg = _softmax_1d(Z_t @ w_mgb)
            p_mres = _softmax_1d(Z_t @ w_mres)
            p_full = _softmax_1d(Z_t @ w_full)

            ll_m = -math.log(max(1e-7, float(p_mkt[w_idx])))
            ll_d = -math.log(max(1e-7, float(p_dir[w_idx])))
            ll_sg = -math.log(max(1e-7, float(p_sg[w_idx])))
            ll_fu = -math.log(max(1e-7, float(p_full[w_idx])))

            f_mkt.append(ll_m)
            f_lin.append(-math.log(max(1e-7, float(p_lin[w_idx]))))
            f_gb.append(-math.log(max(1e-7, float(p_gb[w_idx]))))
            f_dir.append(ll_d)
            f_sg.append(ll_sg)
            f_full.append(ll_fu)

            pooled_models["mkt_only"].append(ll_m)
            pooled_models["mkt_flb_piecewise"].append(-math.log(max(1e-7, float(p_flb[w_idx]))))
            pooled_models["direct_resid_lin"].append(ll_d)
            pooled_models["mkt_plus_fund_lin"].append(-math.log(max(1e-7, float(p_mlin[w_idx]))))
            pooled_models["mkt_plus_fund_gbdt"].append(ll_sg)
            pooled_models["mkt_plus_res_gbdt"].append(-math.log(max(1e-7, float(p_mres[w_idx]))))
            pooled_models["full_v41_stage2"].append(ll_fu)

            if int(np.argmax(p_mkt)) == w_idx:
                mkt_t1 += 1
            if int(np.argmax(p_full)) == w_idx:
                full_t1 += 1
            if int(np.argmax(p_dir)) == w_idx:
                dir_t1 += 1
            if int(np.argmax(p_sg)) == w_idx:
                sg_t1 += 1

            oof_records.append({
                "fold": fd["name"],
                "race_id": item["race_id"],
                "date": item["date"],
                "venue": item["venue"],
                "race_no": item["race_no"],
                "distance_m": item["distance_m"],
                "surface": item["surface"],
                "going": item["going"],
                "horse_nos": item["horse_nos"],
                "win_odds": [round(float(x), 2) for x in item["win_odds"]],
                "p_mkt": [round(float(x), 6) for x in p_mkt],
                "p_v4": [round(float(x), 6) for x in p_full],
                "p_v4_direct": [round(float(x), 6) for x in p_dir],
                "p_v4_smartgap": [round(float(x), 6) for x in p_sg],
                "p_fund_lin": [round(float(x), 6) for x in p_lin],
                "p_fund_gbdt": [round(float(x), 6) for x in p_gb],
                "sigmas": [round(float(x), 4) for x in item["X"][:, 3]],
                "finish_pos": item["finish_pos"],
                "dead_heat_any": item["dead_heat_any"],
                "dividends": item["dividends"],
            })

        pooled_mkt_ll.extend(f_mkt)
        pooled_lin_ll.extend(f_lin)
        pooled_gbdt_ll.extend(f_gb)

        n_t = len(test_items)
        fsum = {
            "fold": fd["name"],
            "n_test": n_t,
            "n_train": len(train_items),
            "n_val": len(val_items),
            "n_cal": len(cal_items),
            "mkt_ll": round(float(np.mean(f_mkt)), 5),
            "fund_lin_ll": round(float(np.mean(f_lin)), 5),
            "fund_gbdt_ll": round(float(np.mean(f_gb)), 5),
            "direct_ll": round(float(np.mean(f_dir)), 5),
            "smartgap_ll": round(float(np.mean(f_sg)), 5),
            "full_ll": round(float(np.mean(f_full)), 5),
            "diff_direct": round(float(np.mean(np.array(f_dir) - np.array(f_mkt))), 5),
            "diff_smartgap": round(float(np.mean(np.array(f_sg) - np.array(f_mkt))), 5),
            "diff_full": round(float(np.mean(np.array(f_full) - np.array(f_mkt))), 5),
            "t1_mkt_dir_sg_full": f"{mkt_t1}/{dir_t1}/{sg_t1}/{full_t1}",
            "stage2_weights": {nm: round(float(val), 4) for nm, val in zip(STAGE2_COL_NAMES, w_full)},
            "smartgap_weights": {"mkt": round(float(w_mgb[0]), 4), "fund_gbdt": round(float(w_mgb[4]), 4)},
            "stage2_lam": best_lam,
            "direct_lam_w": best_lam_w,
            "lin_l2": best_l2,
            "gbdt_trees": gbdt_fit["best_trees"],
            "res_trees": res_fit["best_trees"],
            "elapsed_s": round(time.perf_counter() - ft0, 1),
        }
        fold_summaries.append(fsum)
        print(
            f"  >> OOS [{fd['name']}] n={n_t} | FundLin={fsum['fund_lin_ll']:.5f} | FundGB={fsum['fund_gbdt_ll']:.5f} "
            f"| Mkt={fsum['mkt_ll']:.5f} | Dir={fsum['direct_ll']:.5f} ({fsum['diff_direct']:+.5f}) "
            f"| SG={fsum['smartgap_ll']:.5f} ({fsum['diff_smartgap']:+.5f}) "
            f"| Full={fsum['full_ll']:.5f} ({fsum['diff_full']:+.5f}) | T1={fsum['t1_mkt_dir_sg_full']} ({fsum['elapsed_s']}s)"
        )

    m_arr = np.asarray(pooled_mkt_ll, dtype=np.float64)
    ablation_summary: Dict[str, Any] = {}
    print("\n" + "#" * 82)
    print(f"POOLED V4.1 STRICT OOS SUMMARY ({len(m_arr)} races across {len(folds)} folds):")
    print(f"  Fund Linear LL  : {float(np.mean(pooled_lin_ll)):.5f}")
    print(f"  Fund GBDT LL    : {float(np.mean(pooled_gbdt_ll)):.5f}")
    for ak, vals in pooled_models.items():
        va = np.asarray(vals, dtype=np.float64)
        boot = paired_bootstrap_ci(va - m_arr) if ak != "mkt_only" else None
        ablation_summary[ak] = {
            "ll": round(float(np.mean(va)), 5),
            "diff_vs_mkt": round(float(np.mean(va - m_arr)), 5),
            "boot": boot,
        }
        if boot:
            print(
                f"  {ak:20s}: LL={np.mean(va):.5f} (diff={boot['mean']:+.5f}, t={boot['t_stat']:+.2f}, "
                f"95%CI=[{boot['ci_lo']:+.5f}, {boot['ci_hi']:+.5f}], p_one={boot['p_one_sided']:.4f})"
            )
        else:
            print(f"  {ak:20s}: LL={np.mean(va):.5f} (baseline)")

    mean_dw = {k: round(float(np.mean(v)), 5) for k, v in agg_direct_w.items()}
    top_pos_dir = sorted(mean_dw.items(), key=lambda x: -x[1])[:10]
    top_neg_dir = sorted(mean_dw.items(), key=lambda x: x[1])[:10]
    top_gbdt = sorted([(V4_FEATURE_NAMES[k], round(v, 2)) for k, v in agg_gbdt_gain.items()], key=lambda x: -x[1])[:15]
    print(f"  DirectResidLin Top-10 (+): {top_pos_dir}")
    print(f"  DirectResidLin Top-10 (-): {top_neg_dir}")
    print(f"  Top-15 Fund GBDT Gain    : {top_gbdt}")
    print(f"  Total elapsed: {time.perf_counter() - t0:.1f}s")
    print("#" * 82)

    first_test_start = folds[0]["test_start"]
    pre_oos_cal = []
    for r in races:
        if r["date"] >= first_test_start:
            continue
        raw_ru = [x for x in (r.get("runners") or []) if float(x.get("win_odds") or 0) > 1.0]
        if len(raw_ru) < 5:
            continue
        raw_ru.sort(key=lambda x: int(x.get("horse_no") or 0))
        odds_l = [float(x["win_odds"]) for x in raw_ru]
        imp = [1.0 / max(1.05, o) for o in odds_l]
        si = sum(imp)
        pre_oos_cal.append({
            "race_id": r["race_id"],
            "date": r["date"],
            "horse_nos": [int(x["horse_no"]) for x in raw_ru],
            "p_mkt": [round(x / si, 6) for x in imp],
            "finish_pos": [int(x["pos"]) for x in raw_ru],
            "dividends": r.get("dividends") or {},
        })

    with open(OOF_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"folds": fold_summaries, "oof_races": oof_records, "pre_oos_cal_races": pre_oos_cal},
            f,
            ensure_ascii=False,
        )
    summary_payload = {
        "version": "4.1",
        "n_corpus_races": len(races),
        "n_oof_races": len(m_arr),
        "fund_lin_ll": round(float(np.mean(pooled_lin_ll)), 5),
        "fund_gbdt_ll": round(float(np.mean(pooled_gbdt_ll)), 5),
        "ablations": ablation_summary,
        "folds": fold_summaries,
        "direct_top_pos": top_pos_dir,
        "direct_top_neg": top_neg_dir,
        "top_gbdt_gain": top_gbdt,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(SUMMARY_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)
    print(f"Saved OOF predictions to {OOF_OUT_PATH} ({os.path.getsize(OOF_OUT_PATH)/1024/1024:.2f} MB)")
    print(f"Saved train summary to {SUMMARY_OUT_PATH}")


if __name__ == "__main__":
    main()
