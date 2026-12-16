"""
Permanent regression test suite for HKJC Quant V3.7 (`app/benter3_model.py` + `app/hkjc_engine.py`).
Covers feature contract, restart DB overlay recovery, scratching overround invariance,
surface isolation, Monte Carlo dual-place damping, full-cov Kelly, rolling retrain & reset cleanup.
"""

from datetime import datetime, timedelta, timezone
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
from app.hkjc_engine import (
    DEFAULT_MODEL_STATE,
    HkjcQuantEngine,
    _is_valid_in_running_str,
    _parse_local_results_perf_table,
)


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

    def test_t5_zero_bet_lock_blocks_post_lock_and_post_time_phantom_bets(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(os.path.join(tmp, "lock_guard.db"))
            eng = HkjcQuantEngine(db)
            eng.meeting_info = {
                "date": "2026-12-09",
                "venue_code": "HV",
                "is_local_hk": True,
            }

            def _make_race(rid: str, rno: int, mins_offset: float, hkjc_status: str = "DECLARED"):
                post_iso = (datetime.now(timezone.utc) + timedelta(minutes=mins_offset)).isoformat()
                race_obj = {
                    "race_id": rid,
                    "race_no": rno,
                    "race_name": f"測試讓賽 R{rno}",
                    "scheduled_time": "21:10",
                    "post_time_iso": post_iso,
                    "venue_code": "HV",
                    "surface": "草地 B 賽道",
                    "going": "好地",
                    "distance_m": 1200,
                    "race_class": "第四班",
                    "status": "BETTING_OPEN",
                    "hkjc_status": hkjc_status,
                    "has_live_odds": True,
                    "runners": [
                        {
                            "horse_no": i + 1,
                            "horse_code": f"L{rno}_{i}",
                            "horse_name": f"Runner {i + 1}",
                            "horse_name_ch": f"測試馬{i + 1}",
                            "jockey": "潘頓" if i == 0 else f"騎師{i}",
                            "trainer": "蔡約翰" if i == 0 else f"練馬師{i}",
                            "draw": i + 1,
                            "weight_lbs": 126,
                            "allowance_lbs": 0,
                            "rating": 55,
                            "rating_delta": 0,
                            "body_weight": 1100,
                            "body_weight_delta": 0,
                            "recent_positions": [2, 3, 4],
                            "form_score": 0.4,
                            "best_time_sec": 69.5,
                            "best_time_str": "1.09.50",
                            "days_since_last": 14,
                            "gear_info": "B",
                            "style_code": "ON_PACE",
                            "style_label": "守好位",
                            "gate_speed": 75,
                            "sigma_hetero": 0.9,
                            "censored_boost": 0.0,
                            "trial_edge": 0.0,
                            "intent_score": 0.1,
                            "intent_label": "常規",
                            "market_win_odds": 4.5 + i * 2.5,
                            "market_place_odds": 1.7 + i * 0.4,
                            "win_odds_drop_pct": 0.0,
                            "pla_odds_drop_pct": 0.0,
                            "qin_marginal_prob": 0.1,
                            "odds_velocity": 0.0,
                            "import_type": "PP",
                        }
                        for i in range(7)
                    ],
                }
                eng._evaluate_race_models(race_obj, eng.get_model_state(), eng.get_config())
                race_obj["runners"][0]["benter2_prob"] = 0.35
                race_obj["runners"][0]["market_win_odds"] = 4.5
                race_obj["runners"][0]["predicted_closing_odds"] = 4.5
                race_obj["runners"][0]["win_ev_pct"] = 57.5
                race_obj["runners"][0]["rec_win_stake_hkd"] = 500.0
                return race_obj

            # 1. Zero-bet T-2.5m lock test: PRE_RACE_FINAL_LOCK exists with 0 bets -> must never backfill later
            r_locked = _make_race("HKJC-2026-12-09-HV-R6", 6, mins_offset=2.0, hkjc_status="DECLARED")
            eng.races = [r_locked]
            with db._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO hkjc_telegram_logs (
                        race_id, race_no, msg_type, status, message_text, error_detail, created_at
                    ) VALUES (?, ?, 'PRE_RACE_FINAL_LOCK', 'SENT', '本場無達標正期望值注項（建議觀望）', '', ?)
                    """,
                    (r_locked["race_id"], r_locked["race_no"], "2026-12-09T13:05:00Z"),
                )
            self.assertEqual(eng.auto_place_paper_bets_for_open_races(), [])
            self.assertEqual(eng._place_auto_bets_for_single_race(r_locked), [])

            # 1b. Outside T-2.5m window (e.g. 3.5m before post) must still wait and place nothing
            r_early = _make_race("HKJC-2026-12-09-HV-R6B", 6, mins_offset=3.5, hkjc_status="DECLARED")
            eng.races = [r_early]
            self.assertEqual(eng.auto_place_paper_bets_for_open_races(), [])

            # 2. Post-time / closed-pool / interim-result guard test
            r_past = _make_race("HKJC-2026-12-09-HV-R7", 7, mins_offset=-2.0, hkjc_status="OPEN")
            eng.races = [r_past]
            self.assertEqual(eng.auto_place_paper_bets_for_open_races(), [])

            r_closed = _make_race("HKJC-2026-12-09-HV-R8", 8, mins_offset=2.0, hkjc_status="CLOSED")
            eng.races = [r_closed]
            self.assertEqual(eng.auto_place_paper_bets_for_open_races(force_manual=False), [])
            self.assertEqual(eng.auto_place_paper_bets_for_open_races(force_manual=True), [])

            r_interim_pos = _make_race("HKJC-2026-12-09-HV-R9", 9, mins_offset=2.0, hkjc_status="OPEN")
            r_interim_pos["runners"][0]["_actual_final_pos"] = 1
            eng.races = [r_interim_pos]
            self.assertEqual(eng.auto_place_paper_bets_for_open_races(), [])

            # 3. Zero-bet settlement must not fabricate bets post-race
            r_settle = _make_race("HKJC-2026-12-09-HV-R10", 10, mins_offset=-5.0, hkjc_status="RESULT")
            for idx, ru in enumerate(r_settle["runners"]):
                ru["_actual_final_pos"] = idx + 1
            r_settle["_official_divs_raw"] = {"WIN": [{"winComb": "1", "div": "45.0"}]}
            eng.races = [r_settle]
            res = eng.settle_race_and_evolve(r_settle["race_id"], defer_retrain=True)
            self.assertEqual(res["settled_bets"], [])
            with db._connect() as conn:
                cnt = conn.execute(
                    "SELECT COUNT(*) AS c FROM hkjc_paper_bets WHERE race_id = ?",
                    (r_settle["race_id"],),
                ).fetchone()["c"]
            self.assertEqual(cnt, 0)

            # 4. Valid open race inside T-2.5m window places once and stays single-locked afterward
            r_open = _make_race("HKJC-2026-12-09-HV-R11", 11, mins_offset=2.0, hkjc_status="DECLARED")
            eng.races = [r_open]
            placed = eng.auto_place_paper_bets_for_open_races()
            self.assertGreaterEqual(len(placed), 1)
            self.assertEqual(placed[0]["trigger_source"], "AUTO_KELLY")
            self.assertEqual(eng.auto_place_paper_bets_for_open_races(), [])

            # 5. Verify one-time migration upgrades legacy 5.0m saved config to 2.5m
            with db._connect() as conn:
                conn.execute("DELETE FROM settings WHERE key = 'hkjc_migrated_late_win_2p5m_v1'")
                cfg_legacy = eng.get_config()
                cfg_legacy["late_betting_window_minutes"] = 5.0
                conn.execute(
                    "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                    ("hkjc_config", json.dumps(cfg_legacy), "2026-12-16T00:00:00Z"),
                )
            eng_mig = HkjcQuantEngine(db)
            self.assertAlmostEqual(float(eng_mig.get_config()["late_betting_window_minutes"]), 2.5, places=5)

    def test_local_results_11col_and_12col_parser_and_cleanup(self):
        self.assertTrue(_is_valid_in_running_str("6 7 1"))
        self.assertFalse(_is_valid_in_running_str("1:10.48"))
        self.assertFalse(_is_valid_in_running_str("69.50"))

        html_11 = """
        <table><tbody class="f_fs12">
          <tr>
            <td>1</td><td>1</td><td>領航多福 (L201)</td><td>艾道拿</td><td>鄭俊偉</td>
            <td>135</td><td>1055</td><td>7</td><td>---</td><td>1:10.48</td><td>3.3</td>
          </tr>
        </tbody></table>
        """
        p11 = _parse_local_results_perf_table(html_11)
        self.assertEqual(p11[1]["in_running"], "")
        self.assertEqual(p11[1]["finish_time"], "1:10.48")
        self.assertEqual(p11[1]["final_win_odds"], "3.3")
        self.assertEqual(p11[1]["beaten_margin"], "---")

        html_12 = """
        <table><tbody class="f_fs12">
          <tr>
            <td>1</td><td>1</td><td>領航多福 (L201)</td><td>艾道拿</td><td>鄭俊偉</td>
            <td>135</td><td>1055</td><td>7</td><td>---</td><td>6 7 1</td><td>1:10.48</td><td>3.3</td>
          </tr>
        </tbody></table>
        """
        p12 = _parse_local_results_perf_table(html_12)
        self.assertEqual(p12[1]["in_running"], "6 7 1")
        self.assertEqual(p12[1]["finish_time"], "1:10.48")
        self.assertEqual(p12[1]["final_win_odds"], "3.3")

        with tempfile.TemporaryDirectory() as tmp:
            db = Database(os.path.join(tmp, "cleanup.db"))
            eng0 = HkjcQuantEngine(db)
            with db._connect() as conn:
                conn.execute("DELETE FROM settings WHERE key = 'hkjc_migrated_lr_inrunning_v1'")
                conn.execute(
                    """
                    INSERT OR REPLACE INTO hkjc_horse_incidents (
                        horse_code, horse_name, last_race_date, last_race_no,
                        incident_text, nlp_label, censored_boost, in_running_style, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    ("H999", "舊污染馬", "2026-12-06", 1, "直路嚴重受困", "BLOCKED", 0.25, "LEADER", "2026-12-06T09:00:00Z"),
                )

            eng1 = HkjcQuantEngine(db)
            with db._connect() as conn:
                row1 = conn.execute("SELECT in_running_style, censored_boost FROM hkjc_horse_incidents WHERE horse_code = 'H999'").fetchone()
            self.assertEqual(row1["in_running_style"], "")
            self.assertAlmostEqual(float(row1["censored_boost"]), 0.25, places=5)

            # Verify one-time idempotence: subsequent updates are preserved across restarts
            with db._connect() as conn:
                conn.execute("UPDATE hkjc_horse_incidents SET in_running_style = 'CLOSER' WHERE horse_code = 'H999'")
            _ = HkjcQuantEngine(db)
            with db._connect() as conn:
                row2 = conn.execute("SELECT in_running_style FROM hkjc_horse_incidents WHERE horse_code = 'H999'").fetchone()
            self.assertEqual(row2["in_running_style"], "CLOSER")

            # Verify backfill repairs poisoned settled payload when 12-col lr_cache arrives
            race_obj = {"race_id": "HKJC-2026-12-09-HV-R1", "race_no": 1, "runners": [{"horse_no": 1, "horse_code": "L201"}]}
            settled_payload = {
                "full_order": [{"position": 1, "horse_no": 1, "horse_name_ch": "領航多福", "in_running": "1:10.48", "finish_time_sec": "3.3", "actual_style": "LEADER"}]
            }
            lr_cache = {
                "perf_by_no": {"1": {"position": 1, "in_running": "9 8 1", "finish_time": "1:10.48", "beaten_margin": "---"}},
                "incidents_by_no": {},
                "sectional_times": ["23.5", "22.9", "24.08"],
            }
            eng1._backfill_settled_race_from_lr_cache(race_obj, settled_payload, lr_cache)
            self.assertEqual(settled_payload["full_order"][0]["in_running"], "9 8 1")
            self.assertEqual(settled_payload["full_order"][0]["finish_time_sec"], "1:10.48")
            self.assertEqual(settled_payload["full_order"][0]["actual_style"], "CLOSER")

    def test_shadow_three_tracks_placement_settlement_and_analytics_gate(self):
        # 1. Small-bankroll floor promotion vs default 0.0 vs large bankroll proportional Kelly
        mc_flr = run_heteroscedastic_monte_carlo(
            "MC_FLR",
            list(range(1, 9)),
            [0.133, 0.247, 0.18, 0.14, 0.10, 0.08, 0.07, 0.05],
            [1.0] * 8,
            return_paths=True,
        )
        cand_flr = [{"pool_type": "WIN", "selection_key": "1", "odds": 8.0, "cap_hkd": 300.0, "pool_mult": 1.0}]
        st_default = optimize_portfolio_kelly(mc_flr["mc_paths"], cand_flr, bankroll=2000.0, kelly_frac=0.25, max_race_budget=160.0)
        st_promoted = optimize_portfolio_kelly(mc_flr["mc_paths"], cand_flr, bankroll=2000.0, kelly_frac=0.25, max_race_budget=160.0, small_bankroll_floor_trigger=2.5)
        st_large = optimize_portfolio_kelly(mc_flr["mc_paths"], cand_flr, bankroll=20000.0, kelly_frac=0.25, max_race_budget=1600.0, small_bankroll_floor_trigger=2.5)
        self.assertEqual(st_default[0], 0.0)
        self.assertEqual(st_promoted[0], 10.0)
        self.assertGreaterEqual(st_large[0], 40.0)

        with tempfile.TemporaryDirectory() as tmp:
            db = Database(os.path.join(tmp, "shadow.db"))
            eng = HkjcQuantEngine(db)
            eng.update_bankroll_hkd(2000.0)
            eng.meeting_info = {"date": "2026-12-09", "venue_code": "HV", "is_local_hk": True}

            post_iso = (datetime.now(timezone.utc) + timedelta(minutes=2.0)).isoformat()
            race = {
                "race_id": "HKJC-2026-12-09-HV-R1",
                "race_no": 1,
                "race_name": "Shadow 測試讓賽",
                "scheduled_time": "19:15",
                "post_time_iso": post_iso,
                "venue_code": "HV",
                "surface": "草地 B 賽道",
                "going": "好地",
                "distance_m": 1200,
                "race_class": "第四班",
                "status": "BETTING_OPEN",
                "hkjc_status": "DECLARED",
                "has_live_odds": True,
                "runners": [
                    {
                        "horse_no": i + 1,
                        "horse_code": f"S{i}",
                        "horse_name": f"ShadowRunner {i + 1}",
                        "horse_name_ch": f"影子馬{i + 1}",
                        "jockey": "潘頓" if i == 0 else f"騎師{i}",
                        "trainer": "蔡約翰" if i == 0 else f"練馬師{i}",
                        "draw": i + 1,
                        "weight_lbs": 126,
                        "allowance_lbs": 0,
                        "rating": 55,
                        "rating_delta": 0,
                        "body_weight": 1100,
                        "body_weight_delta": 0,
                        "recent_positions": [1, 2, 3],
                        "form_score": 0.5,
                        "best_time_sec": 69.5,
                        "best_time_str": "1.09.50",
                        "days_since_last": 14,
                        "gear_info": "B",
                        "style_code": "ON_PACE",
                        "style_label": "守好位",
                        "gate_speed": 75,
                        "sigma_hetero": 0.9,
                        "censored_boost": 0.0,
                        "trial_edge": 0.0,
                        "intent_score": 0.1,
                        "intent_label": "常規",
                        "market_win_odds": 3.5 + i * 2.5,
                        "market_place_odds": 1.6 + i * 0.4,
                        "win_odds_drop_pct": 0.0,
                        "pla_odds_drop_pct": 0.0,
                        "qin_marginal_prob": 0.1,
                        "odds_velocity": 0.0,
                        "import_type": "PP",
                    }
                    for i in range(7)
                ],
                "_qin_odds_map": {"1-2": 14.0},
                "_qpl_odds_map": {"1-2": 3.1},
            }
            eng._evaluate_race_models(race, eng.get_model_state(), eng.get_config())
            # Force clear WIN small-edge candidate (triggers floor on S1/S2/S3) and QIN > QPL pair value for S3
            race["runners"][0]["benter2_prob"] = 0.24
            race["runners"][0]["market_win_odds"] = 4.6
            race["runners"][0]["predicted_closing_odds"] = 4.6
            race["runners"][0]["win_ev_pct"] = 10.4
            race["_qin_prob_map"]["1-2"] = 0.105
            race["_qin_odds_map"]["1-2"] = 14.0
            race["_qpl_prob_map"]["1-2"] = 0.36
            race["_qpl_odds_map"]["1-2"] = 3.05

            eng.races = [race]
            inserted = eng._place_shadow_bets_for_single_race(race, eng.get_config())
            self.assertGreaterEqual(inserted, 3)

            with db._connect() as conn:
                paper_cnt = conn.execute("SELECT COUNT(*) AS c FROM hkjc_paper_bets").fetchone()["c"]
                s3_ex = [
                    r["pool_type"]
                    for r in conn.execute(
                        "SELECT pool_type FROM hkjc_shadow_bets WHERE strategy_id = 'S3_CORE175_EV_PAIR' AND pool_type IN ('QUINELLA', 'PLACE_QUINELLA')"
                    ).fetchall()
                ]
            self.assertEqual(paper_cnt, 0)
            self.assertIn("QUINELLA", s3_ex)

            for idx, ru in enumerate(race["runners"]):
                ru["_actual_final_pos"] = idx + 1
            race["_official_divs_raw"] = {
                "WIN": [{"winComb": "1", "div": "46.0"}],
                "QIN": [{"winComb": "1,2", "div": "140.0"}],
            }
            eng.settle_race_and_evolve(race["race_id"], defer_retrain=True)

            st = eng.get_state()
            an = st["analytics"]
            self.assertGreaterEqual(an["clean_races_since_fix"], 1)
            self.assertEqual(an["gate"]["target_races"], 50)
            self.assertEqual(an["gate"]["target_bets"], 25)
            self.assertEqual(an["gate"]["max_dd_pct"], 25.0)
            self.assertEqual(len(an["shadow_tracks"]), 3)
            self.assertTrue(all(t["settled_bets"] >= 1 for t in an["shadow_tracks"]))
            self.assertEqual(len(an["pool_breakdown"]), 6)

    def test_telegram_pre_race_message_includes_top3_win_probs_and_ev(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(os.path.join(tmp, "tg_top3.db"))
            eng = HkjcQuantEngine(db)
            eng.meeting_info = {"date": "2026-12-16", "venue_code": "HV", "is_local_hk": True}
            race = {
                "race_id": "HKJC-2026-12-16-HV-R4",
                "race_no": 4,
                "race_name": "跑馬地測試讓賽",
                "runners": [
                    {"horse_no": 3, "horse_name_ch": "飛快駿駒", "benter2_prob": 0.142, "market_win_odds": 6.5, "win_ev_pct": -7.7},
                    {"horse_no": 7, "horse_name_ch": "金鑽之王", "benter2_prob": 0.284, "market_win_odds": 3.8, "win_ev_pct": 7.9},
                    {"horse_no": 12, "horse_name_ch": "冷門黑馬", "benter2_prob": 0.055, "market_win_odds": 22.0, "win_ev_pct": 21.0},
                    {"horse_no": 1, "horse_name_ch": "穩陣領放", "benter2_prob": 0.198, "market_win_odds": 4.5, "win_ev_pct": -10.9},
                ],
            }
            msg = eng.format_race_strategy_telegram_message(race)
            self.assertIn("🏆 模型勝率 Top 3 (Benter 3.7)：", msg)
            self.assertIn("1. #7 金鑽之王 — 勝率 28.4%（賠率 3.8x｜EV +7.9%）", msg)
            self.assertIn("2. #1 穩陣領放 — 勝率 19.8%（賠率 4.5x｜EV -10.9%）", msg)
            self.assertIn("3. #3 飛快駿駒 — 勝率 14.2%（賠率 6.5x｜EV -7.7%）", msg)
            self.assertNotIn("#12 冷門黑馬", msg)


if __name__ == "__main__":
    unittest.main()
