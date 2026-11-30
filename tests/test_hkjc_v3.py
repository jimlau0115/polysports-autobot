"""
Permanent regression test suite for HKJC Quant V3.7 (`app/benter3_model.py` + `app/hkjc_engine.py`).
Covers feature contract, restart DB overlay recovery, scratching overround invariance,
surface isolation, Monte Carlo dual-place damping, full-cov Kelly, rolling retrain & reset cleanup.
"""

import json
import math
import os
import tempfile
import time
import unittest

import numpy as np

from app.benter3_model import (
    NUM_V3_FEATURES,
    V3_FEATURE_NAMES,
    OnlineMicrostructureHead,
    assemble_v3_runner_vectors,
    compute_import_pp_flag,
    compute_market_excess_residual,
    detect_gear_change,
    optimize_portfolio_kelly,
    run_heteroscedastic_monte_carlo,
    scale_early_split_diff,
)
from app.database import Database
from app.hkjc_engine import DEFAULT_MODEL_STATE, HkjcQuantEngine


class TestHkjcQuantV3(unittest.TestCase):
    def test_shared_feature_contract_and_debut_days(self):
        self.assertEqual(NUM_V3_FEATURES, 41)
        self.assertEqual(len(V3_FEATURE_NAMES), 41)
        self.assertAlmostEqual(scale_early_split_diff(13.5, 13.0), 0.5 * 24.0 / 13.5, places=6)
        self.assertAlmostEqual(scale_early_split_diff(24.0, 23.5), 0.5, places=6)

        # Ensure '自購新馬' does NOT match substring '自購馬'
        self.assertEqual(compute_import_pp_flag("自購新馬", 0), -0.5)
        self.assertEqual(compute_import_pp_flag("自購馬", 1), 1.0)
        self.assertEqual(compute_import_pp_flag("PP", 2), 1.0)
        self.assertEqual(compute_import_pp_flag("PP", 4), 0.0)

        self.assertEqual(detect_gear_change("B1"), 1.0)
        self.assertEqual(detect_gear_change("B-"), 1.0)
        self.assertEqual(detect_gear_change("TT", "B/TT"), 1.0)
        self.assertEqual(detect_gear_change("B", "B"), 0.0)

        bp = {"bayes_mu": 0.2, "bayes_sigma": 0.9, "starts_known": 0, "variant_speed_fig": 0.15}
        tok, vec = assemble_v3_runner_vectors(
            bayes_prior=bp, form_score=0.0, trial_edge=0.1, odds_velocity=0.0,
            cross_pool_ratio=1.0, weight_diff_z=0.0, rating_z=0.0, rating_delta=0.0,
            draw_norm=0.0, dist_norm=0.0, is_hv=0.0, is_awt=0.0, is_narrow=0.0,
            gate_speed_z=0.0, censored_boost=0.0, days_since_last=0,
            day_draw_bias=0.0, day_pace_bias=0.0, style_closer_tend=0.0,
            going_wetness=0.0, gear_change=1.0, body_weight_delta_z=0.0,
            day_track_variant=0.0, intraday_hot_hand=0.0, import_pp_flag=-0.5,
            is_low_sample_newcomer=True,
        )
        self.assertEqual(tok.shape, (10,))
        self.assertEqual(vec.shape, (41,))
        # Debut days_since_last == 0 must encode -1.0, never coerce 0 -> 28!
        self.assertAlmostEqual(float(vec[21]), -1.0, places=5)
        self.assertAlmostEqual(float(vec[37]), 0.15, places=5)
        self.assertAlmostEqual(float(vec[40]), -0.5, places=5)
        self.assertAlmostEqual(compute_market_excess_residual(1, 12, 0.2), ((13 / 2 - 1) / 6.0) - (0.2 - 1 / 12) * 2.5, places=6)

    def test_post_1129_restart_persistence_with_dict_speed_figs(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(os.path.join(tmp, "restart.db"))
            eng = HkjcQuantEngine(db)
            eng.bayes_tracker.horses["K001"] = {"mu_base": 0.55, "sigma": 0.72, "starts": 4}
            eng.bayes_tracker.horse_speed_figs["K001"] = [
                {"v": 0.42, "s": "TURF", "b": "SPRINT"},
                0.15,  # Mixed legacy float + dict format
            ]
            eng.bayes_tracker.tj_stats["蔡約翰|潘頓"] = {"starts": 5.0, "wins": 2.0, "top3": 4.0, "exp_wins": 1.1, "exp_top3": 2.6}
            eng.bayes_tracker.sire_stats["Deep Field"] = {"starts": 10.0, "top3": 4.0, "exp_top3": 2.8}
            eng._persist_bayes_state_to_db(["K001"], ["蔡約翰|潘頓"], ["Deep Field"], "2026-12-02")

            eng._v3_micro_head.n_updates = 7
            with db._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                    ("hkjc_v3_micro_head", json.dumps(eng._v3_micro_head.export_dict()), "2026-12-02T12:00:00Z"),
                )

            eng2 = HkjcQuantEngine(db)
            eng2._select_bayes_tracker_for_date("2026-12-02")
            self.assertIn("K001", eng2.bayes_tracker.horses)
            self.assertIsInstance(eng2.bayes_tracker.horse_speed_figs["K001"][0], dict)
            self.assertEqual(eng2._v3_micro_head.n_updates, 7)
            # Zero-leakage pre-1129 check must ignore 2026-12-02 entries
            eng2._select_bayes_tracker_for_date("2026-11-29")
            self.assertNotIn("K001", eng2.bayes_tracker.horses)

    def test_scratching_overround_invariance_across_all_pools(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(os.path.join(tmp, "vel.db"))
            eng = HkjcQuantEngine(db)
            rid = "HKJC-2026-12-02-HV-R1"
            t0, t1 = time.time() - 300, time.time() - 60
            s0 = {
                "win": {"1": 2.0, "2": 5.0, "3": 8.0, "4": 12.0},
                "pla": {"1": 1.3, "2": 2.0, "3": 2.8, "4": 3.5},
                "qin": {"1": 0.45, "2": 0.25, "3": 0.15, "4": 0.10},
                "qpl": {"1": 0.50, "2": 0.30, "3": 0.20, "4": 0.12},
            }
            s1 = {
                "win": {"2": 3.0, "3": 4.8, "4": 7.2},
                "pla": {"2": 1.4, "3": 1.96, "4": 2.45},
                "qin": {"2": 0.50, "3": 0.30, "4": 0.20},
                "qpl": {"2": 0.60, "3": 0.40, "4": 0.24},
            }
            with db._connect() as conn:
                conn.execute("INSERT INTO hkjc_odds_snapshots (race_id, ts_epoch, mins_to_post, snapshot_json) VALUES (?, ?, ?, ?)", (rid, t0, 10.0, json.dumps(s0)))
                conn.execute("INSERT INTO hkjc_odds_snapshots (race_id, ts_epoch, mins_to_post, snapshot_json) VALUES (?, ?, ?, ?)", (rid, t1, 5.0, json.dumps(s1)))
            vel = eng._get_odds_velocity_map(rid, {2: 3.0, 3: 4.8, 4: 7.2})
            self.assertTrue(all(abs(v) < 1e-3 for v in vel.values()), f"Expected ~0 velocity, got {vel}")

    def test_surface_isolation_mc_kelly_retrain_and_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(os.path.join(tmp, "core.db"))
            with db._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                    ("hkjc_model_state", json.dumps({"version": "3.6.20", "generation": 20, "races_learned": 20}), "2026-11-29T00:00:00Z"),
                )
            eng = HkjcQuantEngine(db)
            self.assertEqual(eng.get_model_state()["version"], "3.7.20")
            self.assertGreater(len(eng._v3_res_gbdt.trees), 0)

            # Separate theta_2 and theta_3 entropy
            mc_a = run_heteroscedastic_monte_carlo("MC_T", [1, 2, 3, 4, 5, 6, 7, 8], [0.35, 0.22, 0.15, 0.10, 0.07, 0.05, 0.04, 0.02], [1.0] * 8, place2_temp_damp=0.84, place3_temp_damp=0.84)
            mc_b = run_heteroscedastic_monte_carlo("MC_T", [1, 2, 3, 4, 5, 6, 7, 8], [0.35, 0.22, 0.15, 0.10, 0.07, 0.05, 0.04, 0.02], [1.0] * 8, place2_temp_damp=0.84, place3_temp_damp=0.62)
            self.assertEqual(mc_a["second_probs"], mc_b["second_probs"])
            self.assertLess(mc_b["third_probs"][0], mc_a["third_probs"][0])

            # Full-covariance Kelly
            mc_k = run_heteroscedastic_monte_carlo("MC_K", [1, 2, 3, 4, 5, 6, 7, 8], [0.35, 0.22, 0.15, 0.10, 0.07, 0.05, 0.04, 0.02], [1.0] * 8, return_paths=True)
            stakes = optimize_portfolio_kelly(
                mc_k["mc_paths"],
                [
                    {"pool_type": "WIN", "selection_key": "1", "odds": 3.4, "cap_hkd": 6000, "pool_mult": 1.0},
                    {"pool_type": "FORECAST", "selection_key": "1>2", "odds": 12.0, "cap_hkd": 600, "pool_mult": 0.35},
                ],
                bankroll=100000.0, kelly_frac=0.25, max_race_budget=8000.0,
            )
            self.assertEqual(len(stakes), 2)
            self.assertGreater(stakes[0], 0)
            self.assertLessEqual(sum(stakes), 8000.0)

            # Turf vs AWT isolation
            ms = eng.get_model_state()
            ms["day_track_variant_turf"] = -0.75
            ms["day_track_variant_awt"] = +0.90
            eng._save_model_state(ms)
            sample_race = {
                "race_no": 1, "race_id": "HKJC-2026-12-02-ST-R1", "venue_code": "ST",
                "surface": "全天候跑道", "going": "好地", "distance_m": 1200, "race_class": "第四班",
                "runners": [
                    {"horse_no": i + 1, "horse_code": f"T{i}", "horse_name_ch": f"馬{i}", "jockey": "潘頓", "trainer": "蔡約翰",
                     "draw": i + 1, "weight_lbs": 126, "allowance_lbs": 0, "rating": 55, "rating_delta": 0,
                     "body_weight": 1100, "body_weight_delta": 0, "recent_positions": [2, 3, 4], "form_score": 0.4,
                     "best_time_sec": 69.0, "best_time_str": "1.09.00", "days_since_last": 0, "gear_info": "B",
                     "style_code": "ON_PACE", "gate_speed": 75, "sigma_hetero": 0.9, "censored_boost": 0.0,
                     "trial_edge": 0.0, "intent_score": 0.1, "intent_label": "常規", "market_win_odds": 3.5 + i * 2,
                     "market_place_odds": 1.6 + i * 0.4, "win_odds_drop_pct": 0.0, "pla_odds_drop_pct": 0.0,
                     "qin_marginal_prob": 0.1, "odds_velocity": 0.0, "import_type": "PP"}
                    for i in range(6)
                ],
            }
            eng._evaluate_race_models(sample_race, eng.get_model_state(), eng.get_config())
            self.assertAlmostEqual(float(sample_race["_X_v3"][0, 35]), 0.90, places=5)
            # Verify days_since_last == 0 passed faithfully into X_v3[:, 21]
            self.assertAlmostEqual(float(sample_race["_X_v3"][0, 21]), -1.0, places=5)
            sample_race["surface"] = "草地 A 賽道"
            eng._evaluate_race_models(sample_race, eng.get_model_state(), eng.get_config())
            self.assertAlmostEqual(float(sample_race["_X_v3"][0, 35]), -0.75, places=5)

            # Rolling retrain & full reset cleanup
            rng = np.random.default_rng(7)
            with db._connect() as conn:
                for d_i in range(6):
                    dt = f"2026-12-{10 + d_i:02d}"
                    for r_no in range(1, 9):
                        rid = f"HKJC-{dt}-ST-R{r_no}"
                        for h_no in range(1, 9):
                            feat = rng.normal(0, 0.3, NUM_V3_FEATURES)
                            feat[0] = feat[1] = 0.0
                            feat[2] = -0.2 * h_no
                            conn.execute(
                                "INSERT INTO hkjc_prerace_feature_archive (race_id, meeting_date, race_no, horse_no, horse_code, features_json, mkt_log_prob, win_odds_t5, outcome_pos, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                (rid, dt, r_no, h_no, f"H{h_no}", json.dumps(feat.tolist()), math.log(max(0.02, 0.25 - 0.02 * h_no)), 4.0 + h_no, h_no, dt),
                            )
            base_trees = len(eng._v3_gbdt.trees)
            self.assertTrue(eng.maybe_rolling_retrain_v3())
            self.assertEqual(len(eng._v3_gbdt.trees), base_trees)

            eng._v3_micro_head.update_race(sample_race["_X_v3"], np.zeros(6), np.array([1, 2, 3, 4, 5, 0]))
            eng.reset_meeting(reset_model_weights=True)
            self.assertEqual(eng._v3_rolled_races_cnt, 0)
            self.assertEqual(eng._v3_micro_head.n_updates, 0)
            self.assertEqual(eng.get_model_state()["version"], DEFAULT_MODEL_STATE["version"])

            eng.meeting_info["is_local_hk"] = False
            self.assertEqual(eng.auto_place_paper_bets_for_open_races(force_manual=False), [])


if __name__ == "__main__":
    unittest.main()
