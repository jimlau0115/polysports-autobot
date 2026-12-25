"""
Incremental Multi-Season HKJC Corpus & Horse Career Collector (Direction 1 Data).

Merges existing `hkjc_corpus_v3.json` (1,101 races: 2025-09-07 .. 2026-11-29) with:
  - 2023/24 season: 2023-09-01 .. 2024-07-19
  - 2024/25 season: 2024-09-01 .. 2025-07-19
  - Early 2025/26 gap: 2025-09-01 .. 2025-09-06
  - Recent 2026/27: 2026-11-30 .. 2026-12-24

Also incrementally expands `hkjc_horse_history_v3.json` -> `hkjc_horse_history_v4.json`
for any horse code missing from v3 OR appearing in meetings >= 2026-11-30.

Saves large JSON datasets into the brain scratch directory so git stays clean.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from datetime import date, timedelta
from html import unescape
from typing import Any, Dict, List, Optional, Set, Tuple

import aiohttp
from bs4 import BeautifulSoup

SCRATCH_DIR = "/Users/jameslau/.gemini/antigravity/brain/6bf13ea3-90f2-4815-b22a-cafeec3786e1/scratch"
V3_CORPUS_PATH = os.path.join(SCRATCH_DIR, "hkjc_corpus_v3.json")
V4_CORPUS_PATH = os.path.join(SCRATCH_DIR, "hkjc_corpus_v4.json")
V3_HORSE_HIST_PATH = os.path.join(SCRATCH_DIR, "hkjc_horse_history_v3.json")
V4_HORSE_HIST_PATH = os.path.join(SCRATCH_DIR, "hkjc_horse_history_v4.json")

UA = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept-Language": "zh-HK,zh;q=0.9,en;q=0.8",
}

BLOCKS: List[Tuple[str, date, date]] = [
    ("2026_recent", date(2026, 11, 30), date(2026, 12, 24)),
    ("2025_gap", date(2025, 9, 1), date(2025, 9, 6)),
    ("2024_25", date(2024, 9, 1), date(2025, 7, 19)),
    ("2023_24", date(2023, 9, 1), date(2024, 7, 19)),
]


def strip_html(raw: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", raw or ""))).strip()


def _is_valid_in_running_str(s: str) -> bool:
    val = str(s or "").strip()
    return bool(val and ":" not in val and "." not in val and re.fullmatch(r"\d+(?:\s+\d+)*", val))


def parse_local_result_html(html: str, iso_date: str, race_no: int) -> Optional[Dict[str, Any]]:
    # Confirm local HK meeting (ST or HV)
    m_v = re.search(r"賽事日期:\s*\d{2}/\d{2}/\d{4}\s*(?:&nbsp;|\s)*(沙田|跑馬地)", html)
    if not m_v:
        return None
    venue_ch = m_v.group(1)
    venue = "ST" if venue_ch == "沙田" else "HV"

    race_nos = sorted({int(x) for x in re.findall(r"RaceNo=(\d+)", html)})

    race_class = ""
    distance_m = 1200
    rating_band = ""
    going = "好地"
    surface = "草地"
    prize_hkd = 1170000
    race_sec_times: List[float] = []

    for tb in re.findall(r"<table[^>]*>(.*?)</table>", html, re.S):
        clean = strip_html(tb)
        if ("米" in clean and (
            "第一班" in clean or "第二班" in clean or "第三班" in clean or "第四班" in clean
            or "第五班" in clean or "新馬" in clean or "讓賽" in clean or "盃" in clean or "錦標" in clean
        )) and len(clean) < 900:
            m_cls = re.search(r"(第一班|第二班|第三班|第四班|第五班|新馬賽|一級賽|二級賽|三級賽|四歲|打吡)", clean)
            if m_cls:
                race_class = m_cls.group(1)
            m_dist = re.search(r"(\d{3,4})\s*米", clean)
            if m_dist:
                distance_m = int(m_dist.group(1))
            m_rb = re.search(r"\((\d+-\d+)\)", clean)
            if m_rb:
                rating_band = m_rb.group(1)
            m_go = re.search(r"場地狀況\s*:\s*([^\s]+)", clean)
            if m_go:
                going = m_go.group(1)
            m_surf = re.search(r"賽道\s*:\s*([^H]+?)(?:HK\$|時間|$)", clean)
            if m_surf:
                surface = m_surf.group(1).strip()
            m_pr = re.search(r"HK\$\s*([\d,]+)", clean)
            if m_pr:
                prize_hkd = int(m_pr.group(1).replace(",", ""))
            m_sec = re.search(r"分段時間\s*:\s*(.*)$", clean)
            if m_sec:
                race_sec_times = [float(x) for x in re.findall(r"\b\d{1,2}\.\d{2}\b", m_sec.group(1))]
            break

    # Defensive 11-col / 12-col performance table parser (matches _parse_local_results_perf_table)
    runners: List[Dict[str, Any]] = []
    for tb in re.findall(r"<table[^>]*>(.*?)</table>", html, re.S):
        clean_tb = strip_html(tb)
        if "名次" in clean_tb and "馬號" in clean_tb and "獨贏" in clean_tb and "檔位" in clean_tb:
            for rw in re.findall(r"<tr[^>]*>(.*?)</tr>", tb, re.S):
                cols = [strip_html(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", rw, re.S)]
                if len(cols) >= 11 and cols[1].isdigit():
                    pos_raw = cols[0].strip()
                    m_pos = re.search(r"\d+", pos_raw)
                    if not m_pos:
                        continue
                    pos = int(m_pos.group(0))
                    h_no = int(cols[1])
                    h_raw = cols[2]
                    m_hc = re.search(r"\(([A-Z]\d{3})\)", h_raw)
                    h_code = m_hc.group(1) if m_hc else ""
                    h_name = re.sub(r"\([A-Z]\d{3}\)", "", h_raw).strip()

                    tail = cols[9:]
                    fin_idx = next(
                        (idx for idx, c in enumerate(tail) if re.fullmatch(r"\d+:\d{2}\.\d{2}", c.strip())),
                        None,
                    )
                    in_running = ""
                    finish_time = ""
                    odds_val: Optional[float] = None
                    if fin_idx is not None:
                        finish_time = tail[fin_idx].strip()
                        if fin_idx > 0 and _is_valid_in_running_str(tail[fin_idx - 1]):
                            in_running = tail[fin_idx - 1].strip()
                        if fin_idx + 1 < len(tail):
                            m_od = re.fullmatch(r"\d+(?:\.\d+)?", tail[fin_idx + 1].strip())
                            if m_od:
                                odds_val = float(m_od.group(0))
                    elif len(cols) >= 12:
                        in_running = cols[9].strip() if _is_valid_in_running_str(cols[9]) else ""
                        finish_time = cols[10].strip()
                        m_od = re.search(r"\d+(?:\.\d+)?", cols[11])
                        if m_od:
                            odds_val = float(m_od.group(0))
                    elif len(cols) == 11:
                        finish_time = cols[9].strip()
                        m_od = re.search(r"\d+(?:\.\d+)?", cols[10])
                        if m_od:
                            odds_val = float(m_od.group(0))

                    if not odds_val or odds_val <= 1.0:
                        continue
                    runners.append(
                        {
                            "pos": pos,
                            "pos_raw": pos_raw,
                            "dead_heat": "平頭" in pos_raw or "DH" in pos_raw.upper(),
                            "horse_no": h_no,
                            "horse_code": h_code,
                            "horse_name": h_name,
                            "jockey": cols[3].strip(),
                            "trainer": cols[4].strip(),
                            "weight_lbs": int(re.search(r"\d+", cols[5]).group(0)) if re.search(r"\d+", cols[5]) else 125,
                            "body_weight": int(re.search(r"\d+", cols[6]).group(0)) if re.search(r"\d+", cols[6]) else 1100,
                            "draw": int(re.search(r"\d+", cols[7]).group(0)) if re.search(r"\d+", cols[7]) else 6,
                            "beaten_margin": cols[8].strip(),
                            "in_running": in_running,
                            "finish_time": finish_time,
                            "win_odds": odds_val,
                        }
                    )
            break

    if len(runners) < 5:
        return None

    incidents: Dict[int, str] = {}
    dividends: Dict[str, List[Dict[str, Any]]] = {}
    pool_cn_map = {
        "獨贏": "WIN", "位置": "PLA", "連贏": "QIN", "位置Q": "QPL",
        "二重彩": "FCT", "單T": "TRI", "三重彩": "TCE",
    }
    for tb in re.findall(r"<table[^>]*>(.*?)</table>", html, re.S):
        if "競賽事件" in tb:
            for rw in re.findall(r"<tr[^>]*>(.*?)</tr>", tb, re.S)[1:]:
                cols = [strip_html(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", rw, re.S)]
                if len(cols) >= 4 and cols[1].isdigit():
                    incidents[int(cols[1])] = cols[3]
        elif "派彩" in tb and "獨贏" in tb:
            curr_pool = ""
            for rw in re.findall(r"<tr[^>]*>(.*?)</tr>", tb, re.S):
                cols = [strip_html(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", rw, re.S)]
                if len(cols) == 3 and cols[0] in pool_cn_map:
                    curr_pool = pool_cn_map[cols[0]]
                    d_v = re.sub(r"[^\d.]", "", cols[2])
                    if d_v:
                        dividends.setdefault(curr_pool, []).append({"comb": cols[1], "div": float(d_v)})
                elif len(cols) == 2 and curr_pool and re.search(r"\d", cols[0]):
                    d_v = re.sub(r"[^\d.]", "", cols[1])
                    if d_v:
                        dividends.setdefault(curr_pool, []).append({"comb": cols[0], "div": float(d_v)})
                elif len(cols) == 3 and cols[0] not in pool_cn_map and cols[0] != "彩池":
                    curr_pool = ""

    return {
        "date": iso_date,
        "venue": venue,
        "race_no": race_no,
        "race_id": f"HKJC-{iso_date}-{venue}-R{race_no}",
        "race_class": race_class,
        "distance_m": distance_m,
        "rating_band": rating_band,
        "going": going,
        "surface": surface,
        "prize_hkd": prize_hkd,
        "race_sec_times": race_sec_times,
        "runners": runners,
        "incidents": {str(k): v for k, v in incidents.items()},
        "dividends": dividends,
        "_avail_race_nos": race_nos,
    }


def parse_sectional_html(html: str) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    par_times: List[float] = []
    m_par = re.search(r"分段時間\s*:([^\n<]+)", strip_html(html))
    if m_par:
        par_times = [float(x) for x in re.findall(r"\b\d{2}\.\d{2}\b", m_par.group(1))]
    for rw in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S):
        cols = [strip_html(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", rw, re.S)]
        if len(cols) >= 5 and re.match(r"^\d+$", cols[0]) and re.match(r"^\d+$", cols[1]):
            h_no = int(cols[1])
            full_splits = []
            for c in cols[3:-1]:
                nums = [float(x) for x in re.findall(r"\b\d{1,2}\.\d{2}\b", c)]
                if nums:
                    full_splits.append(nums[0])
            last_sub = [float(x) for x in re.findall(r"\b\d{1,2}\.\d{2}\b", cols[-2])] if len(cols) >= 5 else []
            par_400s = [x for x in par_times if 18.0 <= x <= 29.5]
            last400_cand = [x for x in full_splits if 18.0 <= x <= 29.5]
            out[h_no] = {
                "splits": full_splits,
                "last400": last400_cand[-1] if last400_cand else (full_splits[-1] if full_splits else None),
                "last200_pair": last_sub[-2:] if len(last_sub) >= 3 else [],
                "par_last400": par_400s[-1] if par_400s else None,
            }
    return out


def parse_horse_page(html: str, horse_code: str) -> Dict[str, Any]:
    clean_all = strip_html(html)
    sire = ""
    import_cat = ""
    m_sire = re.search(r"父系\s*:\s*([^\s/]+(?:\s+[^\s/:]+){0,3}?)\s*(?:母系|進口類別|出生地|$)", clean_all)
    if m_sire:
        sire = m_sire.group(1).strip()
    m_imp = re.search(r"進口類別\s*:\s*(PPG|PP|ISG|GR|自購新馬|自購馬)", clean_all)
    if m_imp:
        import_cat = m_imp.group(1).strip()

    runs: Dict[str, Dict[str, Any]] = {}
    soup = BeautifulSoup(html, "html.parser")
    for tbl in soup.find_all("table"):
        trs = tbl.find_all("tr")
        col_idx: Dict[str, int] = {}
        found_hdr = False
        for rw in trs:
            cols = [strip_html(c.get_text(" ", strip=True)) for c in rw.find_all(["th", "td"])]
            if not found_hdr:
                if "日期" in cols and "評分" in cols and "騎師" in cols:
                    for idx_c, h_txt in enumerate(cols):
                        h_clean = h_txt.replace(" ", "")
                        if "日期" in h_clean:
                            col_idx["date"] = idx_c
                        elif h_clean == "評分":
                            col_idx["rating"] = idx_c
                        elif "配備" in h_clean:
                            col_idx["gear"] = idx_c
                        elif "排位體重" in h_clean:
                            col_idx["body_weight"] = idx_c
                        elif "場地狀況" in h_clean:
                            col_idx["going"] = idx_c
                        elif "途程" in h_clean:
                            col_idx["dist"] = idx_c
                    found_hdr = True
                continue
            d_i = col_idx.get("date", -1)
            if d_i >= 0 and len(cols) > d_i:
                m_d4 = re.match(r"^(\d{2})/(\d{2})/(\d{4})$", cols[d_i])
                m_d2 = re.match(r"^(\d{2})/(\d{2})/(\d{2})$", cols[d_i])
                if m_d4:
                    dd, mm, yyyy = m_d4.groups()
                    iso_date = f"{yyyy}-{mm}-{dd}"
                elif m_d2:
                    dd, mm, yy = m_d2.groups()
                    iso_date = f"20{yy}-{mm}-{dd}"
                else:
                    continue
                r_i = col_idx.get("rating", -1)
                g_i = col_idx.get("gear", -1)
                b_i = col_idx.get("body_weight", -1)
                rt_val = int(cols[r_i]) if (r_i >= 0 and len(cols) > r_i and cols[r_i].isdigit()) else None
                bw_val = int(cols[b_i]) if (b_i >= 0 and len(cols) > b_i and cols[b_i].isdigit()) else None
                gear_val = cols[g_i].strip() if (g_i >= 0 and len(cols) > g_i and cols[g_i].strip() != "--") else ""
                runs[iso_date] = {
                    "date": iso_date,
                    "rating": rt_val,
                    "gear": gear_val,
                    "body_weight": bw_val,
                }
        if runs:
            break
    return {"horse_code": horse_code, "sire": sire, "import_cat": import_cat, "runs": runs}


async def fetch_text(session: aiohttp.ClientSession, sem: asyncio.Semaphore, url: str) -> Optional[str]:
    async with sem:
        for attempt in range(3):
            try:
                async with session.get(url, timeout=16) as r:
                    if r.status == 200:
                        return await r.text()
                    if r.status in (403, 429, 500, 502, 503, 504):
                        await asyncio.sleep(0.4 * (attempt + 1))
                        continue
                    return None
            except Exception:
                await asyncio.sleep(0.4 * (attempt + 1))
        return None


def iter_dates(d0: date, d1: date) -> List[date]:
    out: List[date] = []
    cur = d0
    while cur <= d1:
        out.append(cur)
        cur += timedelta(days=1)
    return out


def save_corpus(races_by_key: Dict[Tuple[str, int], Dict[str, Any]]) -> List[Dict[str, Any]]:
    races = list(races_by_key.values())
    races.sort(key=lambda r: (r["date"], int(r["race_no"])))
    meetings = len({r["date"] for r in races})
    with open(V4_CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump({"meetings": meetings, "races": races}, f, ensure_ascii=False)
    return races


def season_label(iso_date: str) -> str:
    y, m = int(iso_date[:4]), int(iso_date[5:7])
    start_y = y if m >= 9 else y - 1
    return f"{start_y}/{str(start_y + 1)[-2:]}"


def print_summary(races: List[Dict[str, Any]], runs_by_horse: Dict[str, Any], sires: Dict[str, str], imp_cats: Dict[str, str]) -> None:
    if not races:
        print("ERROR: 0 races in corpus!")
        return
    dates = sorted({r["date"] for r in races})
    by_season: Dict[str, int] = {}
    sec_ok = 0
    inrun_ok = 0
    total_runners = 0
    div_counts = {p: 0 for p in ("WIN", "PLA", "QIN", "QPL", "FCT", "TRI", "TCE")}
    all_codes: Set[str] = set()
    for r in races:
        sl = season_label(r["date"])
        by_season[sl] = by_season.get(sl, 0) + 1
        if r.get("sectionals"):
            sec_ok += 1
        divs = r.get("dividends") or {}
        for p in div_counts:
            if divs.get(p):
                div_counts[p] += 1
        for ru in r.get("runners") or []:
            total_runners += 1
            if _is_valid_in_running_str(str(ru.get("in_running") or "")):
                inrun_ok += 1
            hc = str(ru.get("horse_code") or "").strip()
            if hc:
                all_codes.add(hc)

    n = len(races)
    covered_codes = sum(1 for hc in all_codes if hc in runs_by_horse)
    print("=" * 72)
    print(f"HKJC CORPUS V4 SUMMARY: {n} races | {len(dates)} meetings | {dates[0]} .. {dates[-1]}")
    print(f"  Per season: {dict(sorted(by_season.items()))}")
    print(f"  Sectional coverage: {sec_ok}/{n} ({sec_ok / n * 100:.1f}%)")
    print(f"  Valid in_running coverage: {inrun_ok}/{total_runners} runners ({inrun_ok / max(1, total_runners) * 100:.1f}%)")
    div_str = ", ".join(f"{p}={div_counts[p]}/{n} ({div_counts[p] / n * 100:.1f}%)" for p in ("WIN", "PLA", "QIN", "QPL", "FCT", "TRI"))
    print(f"  Official dividends: {div_str}")
    print(f"  Horse history coverage: {covered_codes}/{len(all_codes)} ({covered_codes / max(1, len(all_codes)) * 100:.1f}%) | total archived horses={len(runs_by_horse)} | sires={len(sires)} | import_cats={len(imp_cats)}")
    print("=" * 72)


async def main() -> None:
    t0 = time.perf_counter()
    races_by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if os.path.exists(V4_CORPUS_PATH):
        with open(V4_CORPUS_PATH, "r", encoding="utf-8") as f:
            c_prev = json.load(f)
        for r in c_prev.get("races") or []:
            races_by_key[(r["date"], int(r["race_no"]))] = r
        print(f"Resumed {len(races_by_key)} races from existing {V4_CORPUS_PATH}")
    elif os.path.exists(V3_CORPUS_PATH):
        with open(V3_CORPUS_PATH, "r", encoding="utf-8") as f:
            c_v3 = json.load(f)
        for r in c_v3.get("races") or []:
            races_by_key[(r["date"], int(r["race_no"]))] = r
        print(f"Seeded {len(races_by_key)} races from {V3_CORPUS_PATH}")

    existing_dates = {k[0] for k in races_by_key.keys()}
    sem_res = asyncio.Semaphore(14)
    connector = aiohttp.TCPConnector(limit=24)

    async with aiohttp.ClientSession(headers=UA, connector=connector) as session:
        for block_name, d_start, d_end in BLOCKS:
            probe_days = [d for d in iter_dates(d_start, d_end) if d.isoformat() not in existing_dates]
            if not probe_days:
                print(f"[{block_name}] All dates already present, skipping.")
                continue
            bt0 = time.perf_counter()
            print(f"[{block_name}] Probing {len(probe_days)} calendar dates ({d_start} .. {d_end})...", flush=True)

            async def probe_one(dt: date):
                iso = dt.isoformat()
                slash = dt.strftime("%Y/%m/%d")
                ddmmyyyy = dt.strftime("%d/%m/%Y")
                url = f"https://racing.hkjc.com/racing/information/Chinese/Racing/LocalResults.aspx?RaceDate={slash}&RaceNo=1"
                html = await fetch_text(session, sem_res, url)
                if not html or "賽事日期:" not in html:
                    return None
                parsed = parse_local_result_html(html, iso, 1)
                return (ddmmyyyy, iso, slash, parsed) if parsed else None

            probed = await asyncio.gather(*[probe_one(d) for d in probe_days])
            meetings = [p for p in probed if p is not None]
            meetings.sort(key=lambda x: x[1])
            print(f"[{block_name}] Found {len(meetings)} local HK meetings in {time.perf_counter() - bt0:.1f}s.", flush=True)

            async def fetch_meeting(ddmmyyyy: str, iso: str, slash: str, r1: Dict[str, Any]):
                venue = r1["venue"]
                avail = sorted(set(r1.get("_avail_race_nos") or [1]))
                sec1_u = f"https://racing.hkjc.com/racing/information/Chinese/Racing/DisplaySectionalTime.aspx?RaceDate={ddmmyyyy}&RaceNo=1"
                sec1_html = await fetch_text(session, sem_res, sec1_u)
                if sec1_html:
                    r1["sectionals"] = parse_sectional_html(sec1_html)
                r1.pop("_avail_race_nos", None)
                m_races = [r1]

                async def fetch_race(rn: int):
                    res_u = f"https://racing.hkjc.com/racing/information/Chinese/Racing/LocalResults.aspx?RaceDate={slash}&Racecourse={venue}&RaceNo={rn}"
                    sec_u = f"https://racing.hkjc.com/racing/information/Chinese/Racing/DisplaySectionalTime.aspx?RaceDate={ddmmyyyy}&RaceNo={rn}"
                    h_res, h_sec = await asyncio.gather(
                        fetch_text(session, sem_res, res_u),
                        fetch_text(session, sem_res, sec_u),
                    )
                    if not h_res:
                        return None
                    pr = parse_local_result_html(h_res, iso, rn)
                    if not pr:
                        return None
                    pr.pop("_avail_race_nos", None)
                    if h_sec:
                        pr["sectionals"] = parse_sectional_html(h_sec)
                    return pr

                rest = await asyncio.gather(*[fetch_race(rn) for rn in avail if rn != 1])
                for pr in rest:
                    if pr:
                        m_races.append(pr)
                return m_races

            batches = await asyncio.gather(*[fetch_meeting(*m) for m in meetings])
            added = 0
            for mr in batches:
                for rc in mr:
                    key = (rc["date"], int(rc["race_no"]))
                    if key not in races_by_key:
                        added += 1
                    races_by_key[key] = rc
                    existing_dates.add(rc["date"])
            all_saved = save_corpus(races_by_key)
            print(f"[{block_name}] Added {added} races (checkpoint total: {len(all_saved)} races) in {time.perf_counter() - bt0:.1f}s.", flush=True)

        races = save_corpus(races_by_key)

        # ---- Incremental Horse Career & Sire/Import Archive ----
        runs_by_horse: Dict[str, Dict[str, Any]] = {}
        sires: Dict[str, str] = {}
        import_cats: Dict[str, str] = {}
        hist_src = V4_HORSE_HIST_PATH if os.path.exists(V4_HORSE_HIST_PATH) else V3_HORSE_HIST_PATH
        if os.path.exists(hist_src):
            with open(hist_src, "r", encoding="utf-8") as f:
                hh = json.load(f)
            runs_by_horse = dict(hh.get("runs_by_horse") or {})
            sires = dict(hh.get("sires") or {})
            import_cats = dict(hh.get("import_cats") or {})
            print(f"Loaded {len(runs_by_horse)} horses from {hist_src}", flush=True)

        all_codes = sorted({
            str(ru.get("horse_code") or "").strip()
            for r in races
            for ru in r.get("runners") or []
            if ru.get("horse_code")
        })
        dec_codes = {
            str(ru.get("horse_code") or "").strip()
            for r in races
            if r["date"] >= "2026-11-30"
            for ru in r.get("runners") or []
            if ru.get("horse_code")
        }
        delta_codes = sorted({hc for hc in all_codes if (hc not in runs_by_horse) or (hc in dec_codes)})
        print(f"Fetching Horse.aspx for {len(delta_codes)} delta horses (missing={sum(1 for c in all_codes if c not in runs_by_horse)}, dec2026={len(dec_codes)})...", flush=True)

        if delta_codes:
            sem_h = asyncio.Semaphore(16)
            ht0 = time.perf_counter()

            async def fetch_horse(hc: str):
                url = f"https://racing.hkjc.com/racing/information/Chinese/Horse/Horse.aspx?HorseNo={hc}&Option=ShowAll"
                html = await fetch_text(session, sem_h, url)
                if not html:
                    return None
                return parse_horse_page(html, hc)

            # Process in chunks of 300 with checkpoint saves
            ok_cnt = 0
            for idx in range(0, len(delta_codes), 300):
                chunk = delta_codes[idx : idx + 300]
                res_chunk = await asyncio.gather(*[fetch_horse(hc) for hc in chunk])
                for item in res_chunk:
                    if item and item["runs"]:
                        ok_cnt += 1
                        hc = item["horse_code"]
                        merged = dict(runs_by_horse.get(hc) or {})
                        merged.update(item["runs"])
                        runs_by_horse[hc] = merged
                        if item.get("sire"):
                            sires[hc] = item["sire"]
                        if item.get("import_cat"):
                            import_cats[hc] = item["import_cat"]
                print(f"  Horse chunk {min(idx + 300, len(delta_codes))}/{len(delta_codes)} done (ok={ok_cnt})", flush=True)
                with open(V4_HORSE_HIST_PATH, "w", encoding="utf-8") as f:
                    json.dump({"runs_by_horse": runs_by_horse, "sires": sires, "import_cats": import_cats}, f, ensure_ascii=False)
            print(f"Finished horse archive delta ({ok_cnt}/{len(delta_codes)}) in {time.perf_counter() - ht0:.1f}s.", flush=True)
        elif not os.path.exists(V4_HORSE_HIST_PATH):
            with open(V4_HORSE_HIST_PATH, "w", encoding="utf-8") as f:
                json.dump({"runs_by_horse": runs_by_horse, "sires": sires, "import_cats": import_cats}, f, ensure_ascii=False)

    print_summary(races, runs_by_horse, sires, import_cats)
    print(f"Total elapsed: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    asyncio.run(main())
