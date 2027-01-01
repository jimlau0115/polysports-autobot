import json
import os
import socket
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import aiohttp
from aiohttp.test_utils import AioHTTPTestCase

from app.database import Database
from app.hkjc_engine import HkjcQuantEngine, _release_memory
from app.trading_engine import TradingEngine
from server import create_app


def _make_sample_race(race_id: str, race_no: int, mins_offset: float, win_odds_base: float = 3.5):
    post_iso = (datetime.now(timezone.utc) + timedelta(minutes=mins_offset)).isoformat()
    return {
        "race_id": race_id,
        "race_no": race_no,
        "race_name": f"測試讓賽 R{race_no}",
        "scheduled_time": "14:00",
        "post_time_iso": post_iso,
        "venue_code": "ST",
        "surface": "草地 A 賽道",
        "going": "好地",
        "distance_m": 1200,
        "race_class": "第四班",
        "status": "BETTING_OPEN",
        "hkjc_status": "DECLARED",
        "has_live_odds": True,
        "minutes_to_post": mins_offset,
        "runners": [
            {
                "horse_no": i + 1,
                "horse_code": f"C{race_no}_{i}",
                "horse_name": f"Horse {i + 1}",
                "horse_name_ch": f"測試駒{i + 1}",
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
                "market_win_odds": win_odds_base + i * 2.0,
                "market_place_odds": 1.6 + i * 0.4,
                "win_odds_drop_pct": 0.0,
                "pla_odds_drop_pct": 0.0,
                "qin_marginal_prob": 0.1,
                "odds_velocity": 0.0,
                "import_type": "PP",
            }
            for i in range(7)
        ],
        "_qin_odds_map": {"1-2": 8.5},
        "_qpl_odds_map": {"1-2": 2.9},
    }


class TestHkjcCostOptimization(unittest.TestCase):
    def test_incremental_recompute_cache_hit_and_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(os.path.join(tmp, "inc_cache.db"))
            eng = HkjcQuantEngine(db)
            eng.meeting_info = {"date": "2027-01-01", "venue_code": "ST", "is_local_hk": True}
            r1 = _make_sample_race("HKJC-2027-01-01-ST-R1", 1, 200.0)
            r2 = _make_sample_race("HKJC-2027-01-01-ST-R2", 2, 230.0)
            eng.races = [r1, r2]

            with patch("app.hkjc_engine.run_heteroscedastic_monte_carlo") as m_mc:
                from app.benter3_model import run_heteroscedastic_monte_carlo as real_mc
                m_mc.side_effect = real_mc

                eng._recompute_all_races()
                self.assertEqual(m_mc.call_count, 2)
                self.assertTrue(eng._last_recompute_changed)

                # Unchanged inputs -> 0 Monte Carlo calls!
                eng._recompute_all_races()
                self.assertEqual(m_mc.call_count, 2)
                self.assertFalse(eng._last_recompute_changed)

                # Change one odd in R1 -> only R1 recomputes
                eng.races[0]["runners"][0]["market_win_odds"] = 4.2
                eng._recompute_all_races()
                self.assertEqual(m_mc.call_count, 3)
                self.assertTrue(eng._last_recompute_changed)

                # Bankroll update invalidates cache cleanly
                eng.update_bankroll_hkd(50000.0)
                self.assertEqual(m_mc.call_count, 5)

            _release_memory()

    def test_adaptive_loop_intervals(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(os.path.join(tmp, "loop_int.db"))
            eng = HkjcQuantEngine(db)
            eng.races = []
            self.assertEqual(eng.recommended_loop_interval_sec(), 15)

            # Far (>3h) -> 120s
            eng.races = [_make_sample_race("HKJC-2027-01-01-ST-R1", 1, 400.0)]
            self.assertEqual(eng.recommended_loop_interval_sec(), 120)

            # Within 3h -> 30s
            eng.races = [_make_sample_race("HKJC-2027-01-01-ST-R1", 1, 90.0)]
            self.assertEqual(eng.recommended_loop_interval_sec(), 30)

            # Live/imminent window [-45m, +15m] -> 5s
            eng.races = [_make_sample_race("HKJC-2027-01-01-ST-R1", 1, 10.0)]
            self.assertEqual(eng.recommended_loop_interval_sec(), 5)

            # All settled -> 120s
            eng.races[0]["status"] = "SETTLED"
            self.assertEqual(eng.recommended_loop_interval_sec(), 120)

    def test_trading_engine_skips_state_build_when_no_ws_clients(self):
        import asyncio

        with tempfile.TemporaryDirectory() as tmp:
            db = Database(os.path.join(tmp, "te_skip.db"))
            te = TradingEngine(db, has_ws_clients_cb=lambda: False)
            te.hkjc.maybe_auto_progress = AsyncMock(return_value=False)

            with patch.object(te, "get_full_state", wraps=te.get_full_state) as m_state:
                res = asyncio.run(te.run_single_scan(force_state=False))
                self.assertIsNone(res)
                m_state.assert_not_called()

                res2 = asyncio.run(te.run_single_scan(force_state=True))
                self.assertIsInstance(res2, dict)
                self.assertIn("hkjc", res2)
                m_state.assert_called_once()


class TestHkjcSlimServer(AioHTTPTestCase):
    async def get_application(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        import app.config as cfg_mod
        import app.database as db_mod
        db_path = os.path.join(self._tmp_dir.name, "srv_test.db")
        self._orig_cfg_db = cfg_mod.DB_PATH
        self._orig_db_default = db_mod.Database.__init__.__defaults__
        cfg_mod.DB_PATH = db_mod.DB_PATH = type(cfg_mod.DB_PATH)(db_path)
        app = create_app()
        # Prevent startup from calling live HKJC network
        app.on_startup.clear()
        return app

    async def test_health_and_hkjc_state_endpoints(self):
        resp = await self.client.get("/api/health")
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("loop_interval_sec", data)

        resp2 = await self.client.get("/api/hkjc/state")
        self.assertEqual(resp2.status, 200)
        data2 = await resp2.json()
        self.assertTrue(data2["ok"])
        self.assertIn("hkjc", data2)
        self.assertIn("double_trio", data2["hkjc"])


class TestHkjcDoubleTrio(unittest.TestCase):
    def test_jackpot_dt_selection_persistence_and_message_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(os.path.join(tmp, "dt_select.db"))
            eng = HkjcQuantEngine(db)
            eng.meeting_info = {
                "date": "2027-01-01",
                "venue_code": "ST",
                "venue_name": "沙田",
                "is_local_hk": True,
            }
            eng.races = [
                _make_sample_race("HKJC-2027-01-01-ST-R2", 2, 120.0),
                _make_sample_race("HKJC-2027-01-01-ST-R3", 3, 150.0),
                _make_sample_race("HKJC-2027-01-01-ST-R10", 10, 360.0),
                _make_sample_race("HKJC-2027-01-01-ST-R11", 11, 395.0),
            ]
            eng.double_trio_pools = [
                {
                    "pool_id": "MTG_20270101_0001DT2",
                    "dt_no": 1,
                    "leg_races": [2, 3],
                    "status": "START_SELL",
                    "sell_status": "START_SELL",
                    "investment_hkd": 204140.0,
                    "jackpot_hkd": 0.0,
                    "estimated_dividend_hkd": 1000000.0,
                },
                {
                    "pool_id": "MTG_20270101_0001DT10",
                    "dt_no": 5,
                    "leg_races": [10, 11],
                    "status": "START_SELL",
                    "sell_status": "START_SELL",
                    "investment_hkd": 376821.0,
                    "jackpot_hkd": 1500000.0,
                    "estimated_dividend_hkd": 7000000.0,
                },
            ]

            eng._recompute_all_races()
            dt = eng.double_trio
            self.assertIsNotNone(dt)
            self.assertEqual(dt["pool_id"], "MTG_20270101_0001DT10")
            self.assertEqual(dt["dt_no"], 5)
            self.assertEqual(dt["leg_races"], [10, 11])
            self.assertEqual(dt["jackpot_hkd"], 1500000.0)
            self.assertEqual(dt["status"], "OBSERVING")
            self.assertLessEqual(dt["core_ticket"]["total_combos"], 25)
            self.assertLessEqual(dt["balanced_ticket"]["total_combos"], 60)
            self.assertEqual(len(dt["legs_detail"]), 2)

            with db._connect() as conn:
                row = conn.execute(
                    "SELECT dt_no, jackpot_hkd, status FROM hkjc_double_trio_predictions WHERE pool_id = ?",
                    ("MTG_20270101_0001DT10",),
                ).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row["dt_no"], 5)
            self.assertEqual(row["jackpot_hkd"], 1500000.0)
            self.assertEqual(row["status"], "PREDICTING")

            msg = eng.format_double_trio_telegram_message(dt)
            self.assertIn("第5口孖T", msg)
            self.assertIn("第10場", msg)
            self.assertIn("第11場", msg)
            self.assertIn("多寶", msg)

    def test_maybe_auto_progress_locks_and_pushes_jackpot_dt_at_t3m_once(self):
        import asyncio

        with tempfile.TemporaryDirectory() as tmp:
            db = Database(os.path.join(tmp, "dt_t3m.db"))
            eng = HkjcQuantEngine(db)
            eng.meeting_info = {
                "date": "2027-01-01",
                "venue_code": "ST",
                "venue_name": "沙田",
                "is_local_hk": True,
            }
            eng.update_telegram_config({"enabled": True, "auto_push_pre_race": True})

            r2 = _make_sample_race("HKJC-2027-01-01-ST-R2", 2, 2.9)
            r3 = _make_sample_race("HKJC-2027-01-01-ST-R3", 3, 35.0)
            r10 = _make_sample_race("HKJC-2027-01-01-ST-R10", 10, 2.9)
            r11 = _make_sample_race("HKJC-2027-01-01-ST-R11", 11, 38.0)
            eng.races = [r2, r3, r10, r11]
            eng.double_trio_pools = [
                {
                    "pool_id": "MTG_20270101_0001DT2",
                    "dt_no": 1,
                    "leg_races": [2, 3],
                    "status": "START_SELL",
                    "sell_status": "START_SELL",
                    "investment_hkd": 200000.0,
                    "jackpot_hkd": 0.0,
                    "estimated_dividend_hkd": 1000000.0,
                },
                {
                    "pool_id": "MTG_20270101_0001DT10",
                    "dt_no": 5,
                    "leg_races": [10, 11],
                    "status": "START_SELL",
                    "sell_status": "START_SELL",
                    "investment_hkd": 376821.0,
                    "jackpot_hkd": 1500000.0,
                    "estimated_dividend_hkd": 7000000.0,
                },
            ]
            eng._recompute_all_races()
            eng._last_gql_sync_mono = 1e12  # prevent network sync during test

            sent_calls = []

            async def fake_send(text: str, race_id: str = "", race_no: int = 0, msg_type: str = "PRE_RACE_STRATEGY"):
                sent_calls.append({"race_id": race_id, "race_no": race_no, "msg_type": msg_type, "text": text})
                with db._connect() as conn:
                    conn.execute(
                        "INSERT INTO hkjc_telegram_logs (race_id, race_no, msg_type, status, message_text, error_detail, created_at) VALUES (?, ?, ?, 'SENT', ?, '', '2027-01-01T09:12:00Z')",
                        (race_id, race_no, msg_type, text),
                    )
                return {"sent": True, "status": "SENT"}

            with patch.object(eng, "sync_live_hkjc_data", AsyncMock()), \
                 patch.object(eng, "send_telegram_message", side_effect=fake_send):
                changed1 = asyncio.run(eng.maybe_auto_progress())
                self.assertTrue(changed1)
                dt_calls = [c for c in sent_calls if c["msg_type"] == "DOUBLE_TRIO_LOCK"]
                self.assertEqual(len(dt_calls), 1)
                self.assertEqual(dt_calls[0]["race_id"], "MTG_20270101_0001DT10")
                self.assertEqual(dt_calls[0]["race_no"], 10)
                self.assertIn("第5口孖T", dt_calls[0]["text"])
                self.assertEqual(eng.double_trio["status"], "LOCKED_AT_T3")

                # Second tick must deduplicate and NOT push again
                asyncio.run(eng.maybe_auto_progress())
                dt_calls_after = [c for c in sent_calls if c["msg_type"] == "DOUBLE_TRIO_LOCK"]
                self.assertEqual(len(dt_calls_after), 1)


class _FakeResponse:
    def __init__(self, status: int, data: dict):
        self.status = status
        self._data = data

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def json(self, content_type=None):
        return self._data


class TestHkjcTelegramResilience(unittest.TestCase):
    def test_transient_connection_reset_retries_over_ipv4_and_succeeds(self):
        import asyncio

        with tempfile.TemporaryDirectory() as tmp:
            db = Database(os.path.join(tmp, "tg_retry.db"))
            eng = HkjcQuantEngine(db)
            eng.update_telegram_config(
                {"enabled": True, "bot_token": "123456:ABCDEF1234567890", "chat_id": "-100123456789"}
            )

            connector_calls = []
            post_attempts = {"count": 0}

            def fake_connector(**kwargs):
                connector_calls.append(kwargs)
                return object()

            class FakeSession:
                def __init__(self, *args, **kwargs):
                    pass

                async def __aenter__(self):
                    return self

                async def __aexit__(self, exc_type, exc, tb):
                    return False

                def post(self, url, json=None):
                    post_attempts["count"] += 1
                    idx = post_attempts["count"]
                    if idx == 1:
                        raise ConnectionResetError("Connection reset by peer")
                    if idx == 2:
                        raise aiohttp.ClientOSError(54, "Connection reset by peer")
                    return _FakeResponse(200, {"ok": True, "result": {"message_id": 999}})

            with patch("app.hkjc_engine.TELEGRAM_RETRY_BASE_DELAY_SEC", 0.0), \
                 patch("app.hkjc_engine.aiohttp.TCPConnector", side_effect=fake_connector), \
                 patch("app.hkjc_engine.aiohttp.ClientSession", FakeSession):
                res = asyncio.run(
                    eng.send_telegram_message(
                        "Test post race message",
                        race_id="HKJC-2027-01-01-ST-R2",
                        race_no=2,
                        msg_type="POST_RACE_REPORT",
                    )
                )

            self.assertTrue(res["sent"])
            self.assertEqual(res["status"], "SENT")
            self.assertEqual(post_attempts["count"], 3)
            self.assertEqual(len(connector_calls), 3)
            for kw in connector_calls:
                self.assertEqual(kw.get("family"), socket.AF_INET)
                self.assertTrue(kw.get("force_close"))

            with db._connect() as conn:
                rows = conn.execute(
                    "SELECT status FROM hkjc_telegram_logs WHERE race_id = 'HKJC-2027-01-01-ST-R2'"
                ).fetchall()
            self.assertEqual([r["status"] for r in rows], ["SENT"])

    def test_permanent_http_400_chat_not_found_does_not_retry_as_transient(self):
        import asyncio

        with tempfile.TemporaryDirectory() as tmp:
            db = Database(os.path.join(tmp, "tg_400.db"))
            eng = HkjcQuantEngine(db)
            eng.update_telegram_config(
                {"enabled": True, "bot_token": "123456:ABCDEF1234567890", "chat_id": "-100123456789"}
            )

            counts = {"post": 0, "get_updates": 0, "get_me": 0}

            class FakeSession:
                def __init__(self, *args, **kwargs):
                    pass

                async def __aenter__(self):
                    return self

                async def __aexit__(self, exc_type, exc, tb):
                    return False

                def post(self, url, json=None):
                    counts["post"] += 1
                    return _FakeResponse(400, {"ok": False, "description": "Bad Request: chat not found"})

                def get(self, url):
                    if "getUpdates" in url:
                        counts["get_updates"] += 1
                        return _FakeResponse(200, {"ok": True, "result": []})
                    counts["get_me"] += 1
                    return _FakeResponse(200, {"ok": True, "result": {"username": "TestQuantBot"}})

            with patch("app.hkjc_engine.TELEGRAM_RETRY_BASE_DELAY_SEC", 0.0), \
                 patch("app.hkjc_engine.aiohttp.TCPConnector", return_value=object()), \
                 patch("app.hkjc_engine.aiohttp.ClientSession", FakeSession):
                res = asyncio.run(
                    eng.send_telegram_message(
                        "Test msg",
                        race_id="HKJC-2027-01-01-ST-R2",
                        race_no=2,
                        msg_type="POST_RACE_REPORT",
                    )
                )

            self.assertFalse(res["sent"])
            self.assertEqual(res["status"], "ERROR")
            self.assertEqual(counts["post"], 1)
            self.assertEqual(counts["get_updates"], 1)
            self.assertEqual(counts["get_me"], 1)
            self.assertIn("@TestQuantBot", res["message"])

            with db._connect() as conn:
                rows = conn.execute("SELECT status FROM hkjc_telegram_logs").fetchall()
            self.assertEqual([r["status"] for r in rows], ["ERROR"])

    def test_maybe_auto_progress_retries_recent_post_race_error_and_skips_stale_or_capped(self):
        import asyncio

        def _make_settled_race(race_id: str, race_no: int):
            r = _make_sample_race(race_id, race_no, -30.0 * race_no)
            r["status"] = "SETTLED"
            r["hkjc_status"] = "RESULT"
            r["settlement"] = {
                "race_id": race_id,
                "race_no": race_no,
                "race_name": r["race_name"],
                "winner_no": 1,
                "second_no": 2,
                "third_no": 3,
                "dividends": {
                    "WIN": {"dividend_per_10": 35.0},
                    "QUINELLA": {"combination": "1-2", "dividend_per_10": 85.0},
                    "TRIO": {"combination": "1-2-3", "dividend_per_10": 210.0},
                },
                "full_order": [
                    {"horse_no": 1, "horse_name_ch": "測試駒1", "market_win_odds": 3.5},
                    {"horse_no": 2, "horse_name_ch": "測試駒2", "market_win_odds": 5.5},
                    {"horse_no": 3, "horse_name_ch": "測試駒3", "market_win_odds": 7.5},
                ],
                "comparison": {"old_version": "4.1.0", "new_version": "4.1.1", "winner_rank_benter2": 1},
            }
            return r

        with tempfile.TemporaryDirectory() as tmp:
            db = Database(os.path.join(tmp, "tg_post_retry.db"))
            eng = HkjcQuantEngine(db)
            eng.meeting_info = {
                "date": "2027-01-01",
                "venue_code": "ST",
                "venue_name": "沙田",
                "is_local_hk": True,
            }
            eng.update_telegram_config(
                {"enabled": True, "auto_push_post_race": True, "bot_token": "123456:ABCDEF1234567890", "chat_id": "-100123456789"}
            )
            r1 = _make_settled_race("HKJC-2027-01-01-ST-R1", 1)
            r2 = _make_settled_race("HKJC-2027-01-01-ST-R2", 2)
            r3 = _make_settled_race("HKJC-2027-01-01-ST-R3", 3)
            eng.races = [r1, r2, r3]
            eng._last_gql_sync_mono = 1e12

            now_dt = datetime.now(timezone.utc)
            recent_iso = (now_dt - timedelta(minutes=10)).isoformat()
            stale_iso = (now_dt - timedelta(hours=8)).isoformat()
            with db._connect() as conn:
                # R1: 1 recent error -> should retry
                conn.execute(
                    "INSERT INTO hkjc_telegram_logs (race_id, race_no, msg_type, status, message_text, error_detail, created_at) VALUES (?, 1, 'POST_RACE_REPORT', 'ERROR', 'msg', 'reset', ?)",
                    (r1["race_id"], recent_iso),
                )
                # R2: 1 stale error (>6h) -> should NOT retry
                conn.execute(
                    "INSERT INTO hkjc_telegram_logs (race_id, race_no, msg_type, status, message_text, error_detail, created_at) VALUES (?, 2, 'POST_RACE_REPORT', 'ERROR', 'msg', 'reset', ?)",
                    (r2["race_id"], stale_iso),
                )
                # R3: 8 recent errors (>=8 cap) -> should NOT retry
                for _ in range(8):
                    conn.execute(
                        "INSERT INTO hkjc_telegram_logs (race_id, race_no, msg_type, status, message_text, error_detail, created_at) VALUES (?, 3, 'POST_RACE_REPORT', 'ERROR', 'msg', 'reset', ?)",
                        (r3["race_id"], recent_iso),
                    )

            eng._tg_retry_after_mono[f"POST:{r1['race_id']}"] = time.monotonic() + 10.0
            self.assertEqual(eng.recommended_loop_interval_sec(), 15)
            eng._tg_retry_after_mono.clear()

            sent_calls = []

            async def fake_send(text: str, race_id: str = "", race_no: int = 0, msg_type: str = "PRE_RACE_STRATEGY"):
                sent_calls.append({"race_id": race_id, "race_no": race_no, "msg_type": msg_type, "text": text})
                with db._connect() as conn:
                    conn.execute(
                        "INSERT INTO hkjc_telegram_logs (race_id, race_no, msg_type, status, message_text, error_detail, created_at) VALUES (?, ?, ?, 'SENT', ?, '', ?)",
                        (race_id, race_no, msg_type, text, datetime.now(timezone.utc).isoformat()),
                    )
                return {"sent": True, "status": "SENT"}

            with patch.object(eng, "sync_live_hkjc_data", AsyncMock()), \
                 patch.object(eng, "send_telegram_message", side_effect=fake_send):
                changed1 = asyncio.run(eng.maybe_auto_progress())
                self.assertTrue(changed1)
                self.assertEqual(len(sent_calls), 1)
                self.assertEqual(sent_calls[0]["race_id"], r1["race_id"])
                self.assertEqual(sent_calls[0]["msg_type"], "POST_RACE_REPORT")
                self.assertEqual(eng.recommended_loop_interval_sec(), 120)

                # Second tick must NOT re-send R1
                asyncio.run(eng.maybe_auto_progress())
                self.assertEqual(len(sent_calls), 1)
