#!/usr/bin/env python3
"""
Offline Backtest & Multi-Day Shadow Strategy Evaluation Script for HKJC Quant V3.7.

Reads local SQLite DB (read-only, never mutates `--db`) and/or a live `/api/hkjc/state` endpoint,
prints multi-day per-pool performance, Benter 2.0 vs 1.0 calibration metrics, clean-window Shadow track
results (if present), and non-destructive temp-DB simulations at HK$2,000 and HK$20,000 bankrolls
for Primary V3.7 vs S1_FLOOR10 vs S2_KELLY35 vs S3_CORE175_EV_PAIR.

Usage:
  .venv/bin/python scripts/backtest_shadow_v37.py --db data/polysports.db
  .venv/bin/python scripts/backtest_shadow_v37.py --db data/polysports.db --live-url https://polysports-bot-production.up.railway.app
"""

import argparse
import copy
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import urllib.request
from collections import defaultdict
from typing import Any, Dict, List, Optional

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app.database import Database  # noqa: E402
from app.hkjc_engine import (  # noqa: E402
    DEFAULT_HKJC_CONFIG,
    SHADOW_STRATEGY_SPECS,
    HkjcQuantEngine,
    _evaluate_bet_payout,
)


POOL_LABELS = {
    "WIN": "獨贏 WIN",
    "PLACE": "位置 PLA",
    "PLACE_QUINELLA": "位置Q QPL",
    "QUINELLA": "連贏 QIN",
    "FORECAST": "二重彩 FCT",
    "TRIO": "單T TRI",
}


def _fmt_metrics_line(name: str, m: Dict[str, Any]) -> str:
    return (
        f"  {name:<24} | bets={m['settled_bets']:>3} (won={m['won_bets']:>2}, {m['win_rate_pct']:>5.1f}%)"
        f" | stake=HK${m['total_stake_hkd']:>8,.0f} | pnl=HK${m['net_pnl_hkd']:>+8,.1f}"
        f" | ROI={m['roi_pct']:>+6.1f}% | MaxDD={m['max_dd_pct']:>5.1f}% | Sharpe={m['sharpe_per_bet']:>+6.3f}"
    )


def _inspect_sqlite_readonly(db_path: str, bankroll_check: float) -> None:
    if not os.path.exists(db_path):
        print(f"[SKIP] SQLite DB not found: {db_path}")
        return

    uri = f"file:{os.path.abspath(db_path)}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    tables = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

    print(f"=== Offline SQLite Review: {db_path} ===")
    paper_rows = (
        [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM hkjc_paper_bets ORDER BY COALESCE(settled_at, created_at) ASC, id ASC"
            ).fetchall()
        ]
        if "hkjc_paper_bets" in tables
        else []
    )
    race_results = (
        [dict(r) for r in conn.execute("SELECT * FROM hkjc_race_results ORDER BY settled_at ASC").fetchall()]
        if "hkjc_race_results" in tables
        else []
    )
    evo_rows = (
        [dict(r) for r in conn.execute("SELECT * FROM hkjc_model_evolutions ORDER BY id ASC").fetchall()]
        if "hkjc_model_evolutions" in tables
        else []
    )

    cfg_row = conn.execute("SELECT value FROM settings WHERE key='hkjc_config'").fetchone() if "settings" in tables else None
    cfg_init_bk = float((json.loads(cfg_row["value"]) if cfg_row else {}).get("initial_bankroll_hkd", 2000.0))

    print(f"Settled races in DB: {len(race_results)} | Primary paper bets: {len(paper_rows)} | Evolutions: {len(evo_rows)}")
    if paper_rows:
        overall = HkjcQuantEngine._compute_bet_series_metrics(paper_rows, cfg_init_bk)
        print(_fmt_metrics_line("Primary Overall (DB)", overall))
        by_pool: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for b in paper_rows:
            by_pool[str(b.get("pool_type") or "")].append(b)
        print("  Per-Pool Breakdown:")
        for pt in ("WIN", "PLACE", "PLACE_QUINELLA", "QUINELLA", "FORECAST", "TRIO"):
            rows = by_pool.get(pt) or []
            if rows:
                pm = HkjcQuantEngine._compute_bet_series_metrics(rows, cfg_init_bk)
                print(
                    f"    - {POOL_LABELS.get(pt, pt):<12}: {pm['won_bets']}/{pm['settled_bets']} won ({pm['win_rate_pct']:>5.1f}%)"
                    f" | stake=HK${pm['total_stake_hkd']:>7,.0f} | pnl=HK${pm['net_pnl_hkd']:>+8,.1f} | ROI={pm['roi_pct']:>+6.1f}%"
                )

    if evo_rows:
        ll1 = sum(float(e.get("benter1_log_loss") or 0.0) for e in evo_rows) / len(evo_rows)
        ll2 = sum(float(e.get("benter2_log_loss") or 0.0) for e in evo_rows) / len(evo_rows)
        print(f"Calibration ({len(evo_rows)} evos): Benter 2.0 avg LL = {ll2:.4f} vs Benter 1.0 = {ll1:.4f} (edge {ll1 - ll2:+.4f})")

    if "hkjc_shadow_bets" in tables:
        sh_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM hkjc_shadow_bets ORDER BY COALESCE(settled_at, created_at) ASC, id ASC"
            ).fetchall()
        ]
        if sh_rows:
            print(f"\nExisting Shadow Bets in DB ({len(sh_rows)} rows):")
            for spec in SHADOW_STRATEGY_SPECS:
                sid = spec["strategy_id"]
                s_rows = [r for r in sh_rows if r.get("strategy_id") == sid]
                sm = HkjcQuantEngine._compute_bet_series_metrics(s_rows, bankroll_check)
                print(_fmt_metrics_line(spec["label"], sm))

    conn.close()

    # Non-destructive isolated temp-DB replay of cached meeting snapshot at target bankrolls
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = os.path.join(tmpdir, "replay.db")
        shutil.copyfile(db_path, tmp_db)
        eng = HkjcQuantEngine(Database(tmp_db))
        if eng.races:
            m_dt = eng.meeting_info.get("date", "?")
            m_vc = eng.meeting_info.get("venue_code", "?")
            print(f"\n=== Isolated Temp-DB Replay on Cached Meeting {m_dt} {m_vc} ({len(eng.races)} races) ===")
            base_cfg = eng.get_config()
            for bk in sorted({float(bankroll_check), 20000.0}):
                print(f"\n  Bankroll Scenario: HK${bk:,.0f}")
                # Reset shadow table cleanly per scenario inside temp DB
                with eng.db._connect() as tconn:
                    tconn.execute("DELETE FROM hkjc_paper_bets")
                    tconn.execute("DELETE FROM hkjc_shadow_bets")

                sim_cfg = {**base_cfg, "initial_bankroll_hkd": bk}
                tracks = [("Primary V3.7", None)] + [(s["label"], s) for s in SHADOW_STRATEGY_SPECS]
                for t_label, spec in tracks:
                    t_bets = 0
                    t_stake = 0.0
                    settled_sim: List[Dict[str, Any]] = []
                    for r in eng.races:
                        if not r.get("has_live_odds"):
                            continue
                        r_eval = copy.deepcopy(r)
                        picks = eng._select_and_size_portfolio_bets(r_eval, sim_cfg, bk, shadow_spec=spec)
                        for p in picks:
                            t_bets += 1
                            st = float(p.get("stake_hkd") or 0.0)
                            t_stake += st
                            if r_eval.get("status") == "SETTLED" and r_eval.get("settlement"):
                                s_info = r_eval["settlement"]
                                active_nos = {int(ru["horse_no"]) for ru in (r_eval.get("runners") or [])}
                                outcome = {
                                    "winner_no": s_info["winner_no"],
                                    "second_no": s_info["second_no"],
                                    "third_no": s_info["third_no"],
                                    "dividends": s_info["dividends"],
                                }
                                ev = _evaluate_bet_payout(p["pool_type"], p["selection_key"], st, active_nos, outcome)
                                settled_sim.append({**ev, "stake_hkd": st})
                    if settled_sim:
                        sm = HkjcQuantEngine._compute_bet_series_metrics(settled_sim, bk)
                        print(_fmt_metrics_line(t_label, sm))
                    else:
                        print(f"  {t_label:<24} | candidates triggered={t_bets:>2} bets | proposed stake=HK${t_stake:>8,.0f} (pre-result snapshot)")


def _inspect_live_api(live_url: str, bankroll_check: float) -> None:
    url = live_url.rstrip("/") + "/api/hkjc/state"
    print(f"\n=== Live Production State & Walk-Forward Check: {url} ===")
    req = urllib.request.Request(url, headers={"User-Agent": "HKJC-Quant-Backtest/3.7"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    hkjc = payload.get("hkjc", payload)
    an = hkjc.get("analytics") or {}
    if an:
        gate = an.get("gate") or {}
        cal = an.get("calibration") or {}
        print(
            f"Clean Races: {an.get('clean_races_since_fix', 0)}/{gate.get('target_races', 50)} "
            f"| All-time settled races: {an.get('total_settled_races_all_time', 0)} "
            f"| Model v{hkjc.get('model_state', {}).get('version', '?')}"
        )
        print(
            f"Calibration ({cal.get('races_learned', 0)} races): "
            f"B2 LL={cal.get('avg_ll_benter2', 0):.4f} vs B1 LL={cal.get('avg_ll_benter1', 0):.4f} "
            f"| Top1={cal.get('top1_rate_pct', 0):.1f}% | Top3={cal.get('top3_rate_pct', 0):.1f}%"
        )
        print(_fmt_metrics_line("Primary Clean Window", an.get("primary_clean_window") or {}))
        for tr in an.get("shadow_tracks") or []:
            print(_fmt_metrics_line(tr["label"], tr) + f" | {tr.get('status_label', '')}")

    # Replay settled meeting races from live state without mutating server or local DB
    races = [r for r in (hkjc.get("races") or []) if r.get("status") == "SETTLED" and r.get("settlement")]
    if not races:
        return
    with tempfile.TemporaryDirectory() as tmpdir:
        eng = HkjcQuantEngine(Database(os.path.join(tmpdir, "live_sim.db")))
        cfg = hkjc.get("config") or dict(DEFAULT_HKJC_CONFIG)
        for bk in sorted({float(bankroll_check), 20000.0}):
            print(f"\n  Live Settled Meeting Replay ({hkjc.get('meeting_info', {}).get('date', '')}, {len(races)} races) @ HK${bk:,.0f}:")
            tracks = [("Primary V3.7", None)] + [(s["label"], s) for s in SHADOW_STRATEGY_SPECS]
            for t_label, spec in tracks:
                sim_rows: List[Dict[str, Any]] = []
                for r in races:
                    r_cp = copy.deepcopy(r)
                    r_cp["status"] = "BETTING_OPEN"
                    picks = eng._select_and_size_portfolio_bets(r_cp, cfg, bk, shadow_spec=spec)
                    s_info = r["settlement"]
                    active_nos = {int(ru["horse_no"]) for ru in (r.get("runners") or [])}
                    outcome = {
                        "winner_no": s_info["winner_no"],
                        "second_no": s_info["second_no"],
                        "third_no": s_info["third_no"],
                        "dividends": s_info["dividends"],
                    }
                    for p in picks:
                        st = float(p.get("stake_hkd") or 0.0)
                        ev = _evaluate_bet_payout(p["pool_type"], p["selection_key"], st, active_nos, outcome)
                        sim_rows.append({**ev, "stake_hkd": st})
                sm = HkjcQuantEngine._compute_bet_series_metrics(sim_rows, bk)
                print(_fmt_metrics_line(t_label, sm))


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline Walk-Forward Backtest & Shadow Review for HKJC Quant V3.7")
    parser.add_argument("--db", default="data/polysports.db", help="Path to SQLite database (read-only)")
    parser.add_argument("--live-url", default="", help="Optional base URL of live instance for /api/hkjc/state check")
    parser.add_argument("--bankroll", type=float, default=2000.0, help="Primary bankroll HKD to evaluate alongside HK$20,000")
    args = parser.parse_args()

    _inspect_sqlite_readonly(args.db, args.bankroll)
    if args.live_url:
        _inspect_live_api(args.live_url, args.bankroll)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
