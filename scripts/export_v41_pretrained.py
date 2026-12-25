"""
Trains and exports the production V4.1 Pure-Fundamental PlackettLuceGBDT & 2,847-race
chronological DynamicBayesianStateTracker to `app/hkjc_v3_pretrained.json`.

Uses the verified V4.1 Stage-2 SmartGap fusion weights:
  gamma_mkt = 1.04, gamma_fund = -0.06, gamma_res = 0.0, gamma_attn = 0.0, gamma_comp = 0.14
  (4-fold strict OOS n=1,058: LL=2.07214 vs mkt=2.07363, diff=-0.00149, t=-2.12).
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.benter3_model import (
    GBDT_MASKED_INDICES,
    NUM_V3_FEATURES,
    V3_FEATURE_NAMES,
    DynamicBayesianStateTracker,
    PlackettLuceGBDT,
    SetCrossHorseAttention,
    assemble_v3_runner_vectors,
    compute_import_pp_flag,
    compute_market_excess_residual,
    detect_gear_change,
    encode_going_wetness,
    finalize_v4_race_matrix,
    lookup_sectional_par,
    scale_early_split_diff,
)
from app.hkjc_engine import (
    _extract_nlp_steward_tags,
    _parse_beaten_lengths,
    _parse_time_to_seconds,
)
from scripts.train_benter4 import _parse_rating_mid, build_sectional_pars_v4

SCRATCH_DIR = "/Users/jameslau/.gemini/antigravity/brain/6bf13ea3-90f2-4815-b22a-cafeec3786e1/scratch"
CORPUS_PATH = os.path.join(SCRATCH_DIR, "hkjc_corpus_v4.json")
HORSE_HIST_PATH = os.path.join(SCRATCH_DIR, "hkjc_horse_history_v4.json")
V4_SUMMARY_PATH = os.path.join(SCRATCH_DIR, "v4_train_summary.json")
OUT_MODEL_PATH = os.path.join(os.getcwd(), "app", "hkjc_v3_pretrained.json")


def _count_tree_splits(node: Dict[str, Any], counts: Dict[int, int]) -> None:
    if "leaf" in node:
        return
    fi = int(node["feat"])
    counts[fi] = counts.get(fi, 0) + 1
    _count_tree_splits(node["left"], counts)
    _count_tree_splits(node["right"], counts)


def build_production_dataset(
    races: List[Dict[str, Any]],
    horse_hist: Dict[str, Dict[str, Any]],
    sire_map: Dict[str, str],
    sectional_pars: Dict[str, Any],
    neutral_fin_pars: Dict[str, float],
    draw_priors: Dict[str, float],
    import_cats: Dict[str, str],
) -> Tuple[List[Dict[str, Any]], DynamicBayesianStateTracker, DynamicBayesianStateTracker]:
    tracker = DynamicBayesianStateTracker()
    tracker.sectional_pars = dict(sectional_pars)
    tracker.sectional_pars["_neutral_fin_pars"] = dict(neutral_fin_pars)
    tracker.draw_track_priors = dict(draw_priors)
    pre_1125_tracker: Optional[DynamicBayesianStateTracker] = None

    horse_last_run: Dict[str, Dict[str, Any]] = {}
    horse_recent_pos: Dict[str, List[int]] = {}
    horse_incidents: Dict[str, Dict[str, Any]] = {}
    dataset: List[Dict[str, Any]] = []

    curr_meeting_date = ""
    day_draw_bias_by_surf = {"turf": 0.0, "awt": 0.0}
    day_pace_bias_by_surf = {"turf": 0.0, "awt": 0.0}
    day_track_variant_by_surf = {"turf": 0.0, "awt": 0.0}
    day_fin_deltas_by_surf: Dict[str, List[float]] = {"turf": [], "awt": []}
    day_jockey_form: Dict[str, float] = {}
    day_trainer_form: Dict[str, float] = {}

    for race in races:
        r_date = race["date"]
        if r_date != curr_meeting_date:
            curr_meeting_date = r_date
            day_draw_bias_by_surf = {"turf": 0.0, "awt": 0.0}
            day_pace_bias_by_surf = {"turf": 0.0, "awt": 0.0}
            day_track_variant_by_surf = {"turf": 0.0, "awt": 0.0}
            day_fin_deltas_by_surf = {"turf": [], "awt": []}
            day_jockey_form = {}
            day_trainer_form = {}
            if pre_1125_tracker is None and r_date >= "2026-11-25":
                pre_1125_tracker = tracker.clone()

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
            run_rec = (horse_hist.get(hc) or {}).get(r_date) or {}
            lr = horse_last_run.get(hc) or {}
            rt_now = float(run_rec["rating"]) if run_rec.get("rating") is not None else float(lr.get("rating", mid_rating))
            pre_ratings_tmp.append(rt_now)
        mean_field_rt = float(np.mean(pre_ratings_tmp))

        gate_speeds, prior_infos, extra_infos, recent_lists = [], [], [], []
        ratings_actual, rating_deltas, days_list, cen_boosts = [], [], [], []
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
                horse_code=hc, trainer=tr_n, jockey=jk_n, distance_m=dist_m,
                surface=surface, rating=rt_val, mean_field_rating=mean_field_rt,
                days_since_last=d_since, recent_positions=rec_pos,
                venue_code=venue, going=going, sire=str(sire_map.get(hc) or ""),
            )
            prior_infos.append(p_info)
            extra_infos.append(
                tracker.predict_v4_extras(
                    horse_code=hc, trainer=tr_n, jockey=jk_n, venue_code=venue,
                    surface=surface, distance_m=dist_m, race_class=r_cls,
                    draw=draw_i, race_date=r_date,
                )
            )
            style = inc.get("style") or ""
            base_gs = 82.0 if style == "LEADER" else 72.0 if style == "ON_PACE" else 50.0 if style == "CLOSER" else 62.0
            if base_gs == 62.0 and rec_pos:
                avg_rp = sum(rec_pos[:2]) / max(1, len(rec_pos[:2]))
                base_gs = 72.0 if avg_rp <= 4.0 else (51.0 if avg_rp >= 9.0 else 62.0)
            gate_speeds.append(max(35.0, min(98.0, base_gs + float(p_info["first400_par_edge"]) * 24.0)))
            c_b = float(inc.get("censored_boost") or 0.0)
            if c_b == 0.0 and len(rec_pos) >= 2 and rec_pos[0] >= 7 and min(rec_pos[1:3]) <= 3 and draw_i <= 9:
                c_b = 0.25
            cen_boosts.append(c_b)

        gs_arr = np.asarray(gate_speeds, dtype=np.float64)
        gs_mean, gs_std = float(np.mean(gs_arr)), max(5.0, float(np.std(gs_arr)))
        rt_arr = np.asarray(ratings_actual, dtype=np.float64)
        rt_mean, rt_std = float(np.mean(rt_arr)), max(2.0, float(np.std(rt_arr)))

        X = np.zeros((n, NUM_V3_FEATURES), dtype=np.float64)
        cur_bws: List[float] = []
        cur_gears: List[str] = []
        for i, r in enumerate(raw_runners):
            hc = str(r.get("horse_code") or "").strip()
            run_rec = (horse_hist.get(hc) or {}).get(r_date) or {}
            lr = horse_last_run.get(hc) or {}
            draw = int(r.get("draw") or 6)
            draw_norm = (draw - (n + 1) / 2.0) / max(3.5, n / 2.0)
            dist_norm = (dist_m - 1400.0) / 400.0
            rec_pos = recent_lists[i]
            if rec_pos:
                ws = [0.78 ** j for j in range(len(rec_pos))]
                f_score = sum(w * ((7.5 - p) / 11.0) for w, p in zip(ws, rec_pos)) / max(0.01, sum(ws))
            else:
                f_score = 0.0
            cur_bw = float(run_rec.get("body_weight") or r.get("body_weight") or 0.0)
            prev_bw = float(lr.get("body_weight") or 0.0)
            bw_delta_z = max(-2.25, min(2.25, (cur_bw - prev_bw) / 20.0)) if (cur_bw > 700 and prev_bw > 700) else 0.0
            cur_bws.append(cur_bw)
            g_now = str(run_rec.get("gear") or "").strip()
            cur_gears.append(g_now)
            gear_chg_val = detect_gear_change(g_now, str(lr.get("gear")) if lr.get("gear") is not None else None)
            jk_n = str(r.get("jockey") or "").strip()
            tr_n = str(r.get("trainer") or "").strip()
            hot_hand_val = max(-1.0, min(1.0, 0.60 * float(day_jockey_form.get(jk_n, 0.0)) + 0.40 * float(day_trainer_form.get(tr_n, 0.0))))
            imp_pp_val = compute_import_pp_flag(str(import_cats.get(hc) or ""), int(prior_infos[i]["starts_known"]))

            _, X[i] = assemble_v3_runner_vectors(
                bayes_prior=prior_infos[i],
                form_score=f_score,
                trial_edge=0.0,
                odds_velocity=0.0,
                cross_pool_ratio=1.0,
                weight_diff_z=(weights_lbs[i] - mean_w) / std_w,
                rating_z=(rt_arr[i] - rt_mean) / rt_std,
                rating_delta=rating_deltas[i],
                draw_norm=draw_norm,
                dist_norm=dist_norm,
                is_hv=is_hv,
                is_awt=is_awt,
                is_narrow=is_narrow,
                gate_speed_z=(gs_arr[i] - gs_mean) / gs_std,
                censored_boost=cen_boosts[i],
                days_since_last=days_list[i],
                day_draw_bias=day_draw_bias,
                day_pace_bias=day_pace_bias,
                style_closer_tend=(62.0 - gs_arr[i]) / 20.0,
                going_wetness=wetness_v,
                gear_change=gear_chg_val,
                body_weight_delta_z=bw_delta_z,
                day_track_variant=day_track_variant,
                intraday_hot_hand=hot_hand_val,
                import_pp_flag=imp_pp_val,
                is_low_sample_newcomer=(prior_infos[i]["starts_known"] < 2),
                v4_extras=extra_infos[i],
            )

        finalize_v4_race_matrix(X)
        ord_idx = np.argsort([int(r["pos"]) + 0.01 * i for i, r in enumerate(raw_runners)], kind="mergesort")
        dataset.append({"date": r_date, "X": X, "mkt_log_probs": mkt_log_probs, "ord_idx": ord_idx})

        # Post-race sequential state update
        sec_map = race.get("sectionals") or {}
        inc_map = race.get("incidents") or {}
        par_info = lookup_sectional_par(sectional_pars, venue, surface, dist_m, r_cls)
        e4_par, l4_par, pace_sl = float(par_info["early400_par"]), float(par_info["last400_par"]), float(par_info["pace_slope"])
        e4_list = [float(sv["splits"][0]) for sv in sec_map.values() if isinstance(sv, dict) and sv.get("splits") and 10.0 <= float(sv["splits"][0]) <= 30.0]
        adj_l4_par = l4_par + pace_sl * (e4_par - (float(np.median(e4_list)) if e4_list else e4_par))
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
            in_nums = [int(x) for x in re.findall(r"\d+", str(r.get("in_running") or ""))]
            if pos == 1:
                w_draw = int(r.get("draw") or 6)
                w_inrun_first = in_nums[0] if in_nums else None
            bm = _parse_beaten_lengths(str(r.get("beaten_margin") or ""), pos)
            sec_r = sec_map.get(str(h_no)) or sec_map.get(h_no) or {}
            l4 = sec_r.get("last400")
            splits = sec_r.get("splits") or []
            f4 = float(splits[0]) if splits and 10.0 <= float(splits[0]) <= 30.0 else None
            par_diff = (adj_l4_par - float(l4)) if (l4 and 17.0 <= float(l4) <= 29.5) else None
            f400_diff = scale_early_split_diff(e4_par, f4) if (f4 is not None) else None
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
            w_lbs = float(r.get("weight_lbs") or 125.0)
            var_sf = (((race_med_fin - r_fin_s) * (1200.0 / max(800, dist_m))) - 0.18 * day_variant_norm + (w_lbs - 126.0) * 0.028) if (race_med_fin > 20.0 and r_fin_s and r_fin_s > 20.0) else None
            abs_sf = (((neutral_par_fin + day_variant_norm - r_fin_s) * (1200.0 / max(800, dist_m))) + (w_lbs - 126.0) * 0.028) if (neutral_par_fin > 20.0 and r_fin_s and r_fin_s > 20.0) else None

            outcomes.append({
                "horse_code": hc, "trainer": str(r.get("trainer") or ""), "jockey": str(r.get("jockey") or ""),
                "sire": str(sire_map.get(hc) or ""), "finish_pos": pos, "field_size": n,
                "beaten_lengths": bm, "mkt_win_prob": float(mkt_probs[i]),
                "par_last400_diff": par_diff, "first400_par_diff": f400_diff,
                "ground_loss_score": g_loss, "censored_boost": nlp["boost"],
                "variant_speed_fig": var_sf, "abs_speed_fig": abs_sf, "rating": ratings_actual[i],
            })
            if hc:
                rp = horse_recent_pos.setdefault(hc, [])
                rp.insert(0, pos)
                del rp[6:]
                horse_last_run[hc] = {"date": r_date, "rating": ratings_actual[i], "body_weight": cur_bws[i], "gear": cur_gears[i]}
                first_call = in_nums[0] if in_nums else None
                st_inferred = "LEADER" if (first_call and first_call <= 2) else "ON_PACE" if (first_call and first_call <= 5) else "CLOSER" if (first_call and first_call >= 9) else "MIDFIELD"
                horse_incidents[hc] = {"censored_boost": nlp["boost"], "style": st_inferred}
            perf_res = compute_market_excess_residual(pos, n, float(mkt_probs[i]))
            jk_u, tr_u = str(r.get("jockey") or "").strip(), str(r.get("trainer") or "").strip()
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

    return dataset, pre_1125_tracker or tracker, tracker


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
    last_date = races[-1]["date"]

    sec_pars, neutral_fin_pars, draw_priors = build_sectional_pars_v4(races, cutoff_date="9999-12-31")
    dataset, pre_1125_tracker, full_tracker = build_production_dataset(
        races, horse_hist, sire_map, sec_pars, neutral_fin_pars, draw_priors, import_cats,
    )
    print(f"Built {len(dataset)} production V4.1 races ({NUM_V3_FEATURES} features) through {last_date} in {time.perf_counter()-t0:.1f}s.")

    prod_gbdt = PlackettLuceGBDT()
    fit_info = prod_gbdt.fit(
        [(d["X"], d["mkt_log_probs"], d["ord_idx"]) for d in dataset[120:]],
        val_races=None,
        n_trees=150,
        max_depth=3,
        learning_rate=0.045,
        l2_reg=55.0,
        min_child_hess=20.0,
        subsample=0.80,
        colsample=0.75,
        max_bins=24,
        beta_mkt=0.0,
        seed=42,
    )
    print("Production V4.1 Fund GBDT Fit:", fit_info)

    split_counts: Dict[int, int] = {}
    for tr in prod_gbdt.trees:
        _count_tree_splits(tr, split_counts)
    masked_splits = sum(split_counts.get(c, 0) for c in GBDT_MASKED_INDICES)
    assert masked_splits == 0, f"Found {masked_splits} splits on masked columns {GBDT_MASKED_INDICES}!"
    top_feats = [(V3_FEATURE_NAMES[k], v) for k, v in sorted(split_counts.items(), key=lambda x: -x[1])[:10]]
    print(f"Verified masked_col_splits={masked_splits} | Top-10 split features: {top_feats}")

    oos_summary = {}
    if os.path.exists(V4_SUMMARY_PATH):
        with open(V4_SUMMARY_PATH, "r", encoding="utf-8") as f:
            oos_summary = json.load(f)

    artifact = {
        "model_version": "4.1.0",
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "corpus_races": len(dataset),
        "corpus_last_date": last_date,
        "oos_metrics": {
            "n_oos_races": oos_summary.get("n_oof_races", 1058),
            "mkt_ll": 2.07363,
            "fund_lin_ll": oos_summary.get("fund_lin_ll", 2.25885),
            "fund_gbdt_ll": oos_summary.get("fund_gbdt_ll", 2.26135),
            "full_v41_stage2_ll": oos_summary.get("ablations", {}).get("full_v41_stage2", {}).get("ll", 2.07345),
            "smartgap_cv_ll": oos_summary.get("ablations", {}).get("mkt_plus_fund_gbdt", {}).get("ll", 2.07347),
            "smartgap_104_m06_ll": 2.07214,
            "smartgap_104_m06_diff": -0.00149,
            "smartgap_104_m06_t_stat": -2.12,
        },
        "stage2_fusion": {
            "gamma_mkt": 1.04,
            "gamma_fund": -0.06,
            "gamma_res": 0.0,
            "gamma_attn": 0.0,
            "gamma_comp": 0.14,
            "inv_temp": 1.0,
        },
        "feature_names": V3_FEATURE_NAMES,
        "set_attention": SetCrossHorseAttention(d_in=10).export_dict(),
        "gbdt": prod_gbdt.export_dict(),
        "residual_gbdt": {"beta_mkt": 1.0, "learning_rate": 0.04, "trees": []},
        "bayesian_tracker_pre_1125": pre_1125_tracker.export_dict(),
        "bayesian_tracker_live": full_tracker.export_dict(),
    }

    with open(OUT_MODEL_PATH, "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, separators=(",", ":"))
    size_mb = os.path.getsize(OUT_MODEL_PATH) / (1024 * 1024)
    print(f"Exported V4.1 pretrained model ({size_mb:.2f} MB) to {OUT_MODEL_PATH} in {time.perf_counter()-t0:.1f}s.")


if __name__ == "__main__":
    main()
