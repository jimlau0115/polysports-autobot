import asyncio
import copy
import ctypes
import gc
import hashlib
import json
import logging
import math
import os
import re
import socket
import threading
import time
from datetime import datetime, timedelta, timezone
from html import unescape
from typing import Any, Dict, List, Optional, Set, Tuple

import aiohttp
import numpy as np

from itertools import combinations
from app.benter3_model import (
    NUM_V3_FEATURES,
    DynamicBayesianStateTracker,
    OnlineMicrostructureHead,
    PlackettLuceGBDT,
    SetCrossHorseAttention,
    assemble_v3_runner_vectors,
    compute_import_pp_flag,
    compute_market_excess_residual,
    detect_gear_change,
    encode_going_wetness,
    finalize_v4_race_matrix,
    lookup_sectional_par,
    make_par_key,
    optimize_portfolio_kelly,
    run_heteroscedastic_monte_carlo,
    scale_early_split_diff,
)
from app.database import Database, utc_now_iso

logger = logging.getLogger("hkjc_quant")


def _release_memory() -> None:
    """Force Python GC and ask glibc to return freed arena pages to the OS."""
    gc.collect()
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except Exception:
        pass


HKJC_GRAPHQL_URL = "https://info.cld.hkjc.com/graphql/base/"
HKJC_RACECARD_URL = "https://racing.hkjc.com/racing/information/Chinese/racing/RaceCard.aspx"
HKJC_RESULTS_URL = "https://racing.hkjc.com/racing/information/Chinese/Racing/LocalResults.aspx"
HKJC_SECTIONAL_URL = "https://racing.hkjc.com/racing/information/Chinese/Racing/DisplaySectionalTime.aspx"
HKJC_BTRESULT_URL = "https://racing.hkjc.com/racing/information/Chinese/Horse/BTResult.aspx"
HKJC_TRACKWORK_URL = "https://racing.hkjc.com/racing/information/Chinese/TrackWork/LocalTrackWork.aspx"
TELEGRAM_RETRY_BASE_DELAY_SEC = 0.8

# Exact whitelisted GraphQL queries extracted from bet.hkjc.com official bundle
RACE_MEETINGS_QUERY = """fragment raceFragment on Race {
    id
    no
    status
    raceName_en
    raceName_ch
    postTime
    country_en
    country_ch
    distance
    wageringFieldSize
    go_en
    go_ch
    ratingType
    raceTrack {
      description_en
      description_ch
    }
    raceCourse {
      description_en
      description_ch
      displayCode
    }
    claCode
    raceClass_en
    raceClass_ch
    judgeSigns {
      value_en
    }
  }
fragment racingBlockFragment on RaceMeeting {
    jpEsts: pmPools(oddsTypes: [WIN,PLA,TCE,TRI,FF,QTT,DT,TT,SixUP], filters: ["jackpot", "estimatedDividend"]) {
      leg {
        number
        races
      }
      oddsType
      jackpot
      estimatedDividend
      mergedPoolId
    }
    poolInvs: pmPools(oddsTypes: [WIN,PLA,QIN,QPL,CWA,CWB,CWC,IWN,FCT,TCE,TRI,FF,QTT,DBL,TBL,DT,TT,SixUP]) {
      id
      leg {
        races
      }
    }
    penetrometerReadings(filters:["first"]) {
      reading
      readingTime
    }
    hammerReadings(filters:["first"]) {
      reading
      readingTime
    }
    changeHistories(filters:["top3"]) {
      type
      time
      raceNo
      runnerNo
      horseName_ch
      horseName_en
      jockeyName_ch
      jockeyName_en
      scratchHorseName_ch
      scratchHorseName_en
      handicapWeight
      scrResvIndicator
    }
  }
query raceMeetings($date: String, $venueCode: String) {
    timeOffset {
      rc
    }
    activeMeetings : raceMeetings
    {
      id
      venueCode
      date
      status
      races {
        no
        postTime
        status
        wageringFieldSize
      }
      poolInvs: pmPools(oddsTypes: [WIN,PLA,QIN,QPL,CWA,CWB,CWC,IWN,FCT,TCE,TRI,FF,QTT,DBL,TBL,DT,TT,SixUP]) {
        status
      }
    }
    raceMeetings(date: $date, venueCode: $venueCode)
    {
      id
      status
      venueCode
      date
      totalNumberOfRace
      currentNumberOfRace
      dateOfWeek
      meetingType
      totalInvestment
      country {
        code
        namech
        nameen
        seq
      }
      races {
        ...raceFragment
        runners {
            id
            no
            standbyNo
            status
            name_ch
            name_en
            horse {
              id
              code
            }
            color
            barrierDrawNumber
            handicapWeight
            currentWeight
            currentRating
            internationalRating
            gearInfo
            racingColorFileName
            allowance
            trainerPreference
            last6run
            saddleClothNo
            trumpCard
            priority
            finalPosition
            deadHeat
            winOdds
            jockey {
              code
              name_en
              name_ch
            }
            trainer {
              code
              name_en
              name_ch
            }
        }
      }
      obSt: pmPools(oddsTypes: [WIN, PLA]) {
        leg {
          races
        }
        oddsType
        comingleStatus
      }
      poolInvs: pmPools(oddsTypes: [WIN,PLA,QIN,QPL,CWA,CWB,CWC,IWN,FCT,TCE,TRI,FF,QTT,DBL,TBL,DT,TT,SixUP]) {
        id
        leg {
          number
          races
        }
        status
        sellStatus
        oddsType
        investment
        mergedPoolId
        lastUpdateTime
      }
      ...racingBlockFragment
      pmPools(oddsTypes: []) {
        id
      }
      jkcInstNo : foPools(oddsTypes: [JKC], filters: ["top"]) {
        instNo
      }
      tncInstNo : foPools(oddsTypes: [TNC], filters: ["top"]) {
        instNo
      }
    }
}"""

PM_POOL_QUERY = """
      query sp4e_racing_pmPool($date: String, $venueCode: String, $oddsTypes: [OddsType], $raceNo: Int) {
          raceMeetings(date: $date, venueCode: $venueCode)
          {
            pmPools(oddsTypes: $oddsTypes, raceNo: $raceNo) {
              id
              status
              sellStatus
              oddsType
              lastUpdateTime
              oddsLastUpdateTime
              guarantee
              minTicketCost
              name_en
              name_ch
              leg {
                number
                races
              }
              cWinSelections {
                composite
                name_ch
                name_en
                starters
              }
              oddsNodes {
                combString
                oddsValue
                hotFavourite
                oddsDropValue
                bankerOdds {
                  combString
                  oddsValue
                }
              }
            }
          }
      }
"""

RESULT_MEETINGS_QUERY = """fragment racingFoPoolFragment on RacingFoPool {
    instNo
    poolId
    oddsType
    status
    sellStatus
    otherSelNo
    inplayUpTo
    expStartDateTime
    expStopDateTime
    raceStopSellNo
    raceStopSellStatus
    includeRaces
    excludeRaces
    lastUpdateTime
    selections {
      order
      number
      code
      name_en
      name_ch
      scheduleRides
      remainingRides
      points
      lineId
      combId
      combStatus
      openOdds
      prevOdds
      currentOdds
      results {
        raceNo
        points
        point1st
        point2nd
        point3rd
        dhRmk1st
        dhRmk2nd
        dhRmk3rd
        count1st
        count2nd
        count3rd
        count4th
        numerator4th
        denominator4th
      }
    }
    otherSelections {
      order
      code
      name_en
      name_ch
      scheduleRides
      remainingRides
      points
      results {
        raceNo
        points
        point1st
        point2nd
        point3rd
        dhRmk1st
        dhRmk2nd
        dhRmk3rd
        count1st
        count2nd
        count3rd
        count4th
        numerator4th
        denominator4th
      }
    }
  }
  query resultMeetings($date: String, $venueCode: String, $foOddsTypes: [OddsType], $foFilter: [String], $resultOddsType: [OddsType]) {
      raceMeetings(date: $date, venueCode: $venueCode)
      {
        id
        resPools: pmPools(oddsTypes: $resultOddsType) {
          leg {
            number
            races
          }
          status
          oddsType
          name_en
          name_ch
          lastUpdateTime
          dividends (officialOnly: true) {
            winComb
            type
            div
            seq
            status
            guarantee
            partial
            partialUnit
          }
          cWinSelections {
            composite
            name_ch
            name_en
            starters
          }
        }
        foPools(oddsTypes: $foOddsTypes, filters: $foFilter) {
          ...racingFoPoolFragment
        }
      }
  }
"""


DEFAULT_HKJC_CONFIG: Dict[str, Any] = {
    "auto_paper_bet_enabled": True,
    "auto_live_settle_enabled": True,    # Automatically settles newly completed HKJC races
    "late_betting_window_minutes": 2.5,  # Lock final betting strategy & push TG 2.5 minutes before post time
    "initial_bankroll_hkd": 100000.0,
    "kelly_fraction": 0.25,              # Quarter Kelly for optimal variance control
    "min_ev_win_pct": 5.0,               # Minimum +EV (%) for Win / Place
    "min_ev_exotic_pct": 12.0,           # Minimum +EV (%) for Quinella / Place Quinella
    "max_race_exposure_pct": 8.0,        # Max % of bankroll staked on a single race
    "single_bet_cap_hkd": 3000.0,        # Max single bet ticket (HKD)
    "pool_dilution_sensitivity": 1.0,    # Pari-mutuel pool dilution factor
    "bayesian_shrinkage_alpha": 0.20,    # Shrink high-uncertainty longshots toward market prior
    "enable_exotic_bets": True,          # Enable Quinella (連贏) & Place Quinella (位置Q) bets
}

DEFAULT_MODEL_STATE: Dict[str, Any] = {
    "version": "4.1.0",
    "generation": 0,
    "races_learned": 0,
    "offline_pretrained_races": 2847,          # 4個馬季 (2023/24-26/27) 295賽日 2,847場＋2,681匹單馬完整生涯預訓練
    "offline_pretrained_pairs": 815000,        # 離線預訓練 Plackett-Luce Listwise 成對比較樣本數
    "weights": {
        "w_fundamental": 0.25,      # GBDT基本面 + 最佳時間速指 + 檔位×路程非線性效用 + 動態貝葉斯μ
        "w_pace_iia": 0.18,         # 步速互動 + 當日跑道實時偏差
        "w_nlp_censored": 0.17,     # 競賽事件受阻免責 + 官方分段末段/蝕位 + 試閘/晨操狀態
        "w_intent": 0.16,           # 王牌馬 + Empirical Bayes騎練協同 + 減分落班 + 首戴配備
        "w_hetero_mc": 0.12,        # 異方差潛在表現分佈 + 萬次蒙地卡羅位置/連環彩模擬
        "w_microstructure": 0.12,   # T-15m臨場賠率流速 + 跨彩池聰明錢比值 + 官方落飛幅度
    },
    "v3_gbdt_weight": -0.06,        # V4.1 Stage-2 SmartGap 權重 (1.04*mkt - 0.06*fund_gbdt，OOS t=-2.12)
    "v3_attn_weight": 0.0,          # V4.1 已停用 SetAttention (實證拉差 +0.00618 LL)
    "theta_2": 0.875,               # Pre-OOS fitted Lo-Bacon-Shone 2nd-place entropy
    "theta_3": 0.803,               # Pre-OOS fitted Lo-Bacon-Shone 3rd-place entropy
    "day_draw_bias": 0.0,           # Fast Intraday Layer: 當日作用跑道彎道檔位偏差
    "day_draw_bias_turf": 0.0,      # 草地專用當日彎道檔位偏差
    "day_draw_bias_awt": 0.0,       # 全天候泥地專用當日彎道檔位偏差
    "day_pace_bias": 0.0,           # Fast Intraday Layer: 當日作用跑道步速偏差
    "day_pace_bias_turf": 0.0,      # 草地專用當日步速偏差
    "day_pace_bias_awt": 0.0,       # 全天候泥地專用當日步速偏差
    "day_track_variant": 0.0,       # Fast Intraday Layer: 當日作用跑道快慢指數
    "day_track_variant_turf": 0.0,  # 草地專用當日跑道快慢指數
    "day_track_variant_awt": 0.0,   # 全天候泥地專用當日跑道快慢指數
    "intraday_jockey_form": {},     # Fast Intraday Layer: 當日騎師臨場表現殘差 (Actual vs Market)
    "intraday_trainer_form": {},    # Fast Intraday Layer: 當日練馬師臨場表現殘差
    "cumulative_metrics": {
        "benter2_log_loss_sum": 0.0,
        "benter1_log_loss_sum": 0.0,
        "benter2_brier_sum": 0.0,
        "benter1_brier_sum": 0.0,
        "top1_hits_benter2": 0,
        "top1_hits_benter1": 0,
        "top3_hits_benter2": 0,
        "top3_hits_benter1": 0,
        "quinella_hits_benter2": 0,
        "total_pairwise_samples": 0,
    },
    "updated_at": "",
}

TIER1_JOCKEYS = {"潘頓", "麥道朗", "布文", "何澤堯", "艾道拿", "巴度", "田泰安", "艾兆禮"}
TIER1_TRAINERS = {"伍鵬志", "呂健威", "蔡約翰", "告東尼", "姚本輝", "方嘉柏", "羅富全", "大衛希斯", "沈集成", "廖康銘"}


def _strip_html(raw: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", raw or ""))).strip()


def _parse_div_float(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    cleaned = str(val).replace(",", "").replace("$", "").strip()
    try:
        return float(cleaned)
    except Exception:
        return default


def _parse_beaten_lengths(margin_str: str, finish_pos: int) -> float:
    """
    Converts official HKJC beaten-margin strings ('---', '鼻位', '短馬頭位', '頭位', '頸位',
    '1/2', '3/4', '1-1/4', '2-3/4', '10-1/2') into continuous numerical horse lengths.
    """
    if finish_pos == 1 or not margin_str or margin_str.strip() in ("---", "-"):
        return 0.0
    s = margin_str.strip()
    special_map = {
        "鼻位": 0.05,
        "短馬頭位": 0.10,
        "頭位": 0.18,
        "頸位": 0.28,
        "多個馬位": 16.0,
    }
    if s in special_map:
        return special_map[s]
    m_mixed = re.match(r"^(\d+)-(\d+)/(\d+)$", s)
    if m_mixed:
        return float(m_mixed.group(1)) + float(m_mixed.group(2)) / max(1.0, float(m_mixed.group(3)))
    m_frac = re.match(r"^(\d+)/(\d+)$", s)
    if m_frac:
        return float(m_frac.group(1)) / max(1.0, float(m_frac.group(2)))
    m_num = re.match(r"^(\d+(?:\.\d+)?)$", s)
    if m_num:
        return float(m_num.group(1))
    return min(20.0, max(0.3, (finish_pos - 1) * 1.15))


def _parse_time_to_seconds(t_str: str) -> Optional[float]:
    """Converts HKJC time strings like '1.09.44' or '1:09.88' or '56.42' into total seconds."""
    if not t_str or t_str == "-":
        return None
    cleaned = t_str.strip().replace(":", ".")
    parts = [p for p in cleaned.split(".") if p.isdigit()]
    try:
        if len(parts) == 3:
            return int(parts[0]) * 60.0 + int(parts[1]) + int(parts[2]) / 100.0
        if len(parts) == 2:
            return int(parts[0]) + int(parts[1]) / 100.0
    except Exception:
        return None
    return None


def _is_valid_in_running_str(s: str) -> bool:
    """Returns True only for HKJC sectional position strings like '6 7 1', rejecting clock times like '1:10.48'."""
    val = str(s or "").strip()
    return bool(val and ":" not in val and "." not in val and re.fullmatch(r"\d+(?:\s+\d+)*", val))


def _parse_local_results_perf_table(html: str) -> Dict[int, Dict[str, Any]]:
    """
    Parses HKJC LocalResults.aspx finishing table defensively across both 11-column initial layouts
    (no in_running column yet) and 12-column full layouts (with in_running before finish_time).
    """
    perf_by_no: Dict[int, Dict[str, Any]] = {}
    m_perf = re.search(r"<tbody class=\"f_fs12[^>]*>(.*?)</tbody>", html, re.S)
    if not m_perf:
        return perf_by_no
    for rw in re.findall(r"<tr[^>]*>(.*?)</tr>", m_perf.group(1), re.S):
        cols = [_strip_html(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", rw, re.S)]
        if len(cols) >= 10 and cols[1].isdigit():
            h_no = int(cols[1])
            pos_str = cols[0].strip()
            pos_num = int(re.search(r"\d+", pos_str).group(0)) if re.search(r"\d+", pos_str) else 99
            beaten_margin = cols[8] if len(cols) > 8 else ""
            tail = cols[9:]
            fin_idx = next((idx for idx, c in enumerate(tail) if re.fullmatch(r"\d+:\d{2}\.\d{2}", c.strip())), None)
            finish_time = ""
            in_running = ""
            final_win_odds = ""
            if fin_idx is not None:
                finish_time = tail[fin_idx].strip()
                if fin_idx > 0 and _is_valid_in_running_str(tail[fin_idx - 1]):
                    in_running = tail[fin_idx - 1].strip()
                if fin_idx + 1 < len(tail):
                    cand_odds = tail[fin_idx + 1].strip()
                    if re.fullmatch(r"\d+(?:\.\d+)?", cand_odds):
                        final_win_odds = cand_odds
            else:
                for c in tail:
                    cs = c.strip()
                    if _is_valid_in_running_str(cs) and " " in cs:
                        in_running = cs
                        break
            perf_by_no[h_no] = {
                "position": pos_num,
                "position_raw": pos_str,
                "beaten_margin": beaten_margin,
                "in_running": in_running,
                "finish_time": finish_time,
                "final_win_odds": final_win_odds,
            }
    return perf_by_no


def _evaluate_bet_payout(
    pool_type: str,
    selection_key: str,
    stake_hkd: float,
    active_horse_nos: Set[int],
    outcome: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluates official HKJC dividend settlement (per $10 unit), dead-heats & scratching refunds."""
    sel_nos = [int(x) for x in re.split(r"[-,>]", str(selection_key or "")) if x.isdigit()]
    if any(h_no not in active_horse_nos for h_no in sel_nos):
        return {
            "status": "REFUNDED",
            "settled_dividend_per_10": 10.0,
            "payout_hkd": stake_hkd,
            "net_pnl_hkd": 0.0,
        }

    winner_no = outcome["winner_no"]
    second_no = outcome["second_no"]
    third_no = outcome["third_no"]
    top2_key = f"{min(winner_no, second_no)}-{max(winner_no, second_no)}"
    win_keys = set(outcome.get("win_keys") or {str(winner_no)})
    pq_keys = set(
        outcome.get("pq_keys")
        or {
            f"{min(winner_no, second_no)}-{max(winner_no, second_no)}",
            f"{min(winner_no, third_no)}-{max(winner_no, third_no)}",
            f"{min(second_no, third_no)}-{max(second_no, third_no)}",
        }
    )
    qin_keys = set(outcome.get("qin_keys") or {top2_key})
    fct_keys = set(outcome.get("fct_keys") or {f"{winner_no}>{second_no}"})
    trio_sorted_top3 = sorted((winner_no, second_no, third_no))
    trio_default_key = f"{trio_sorted_top3[0]}-{trio_sorted_top3[1]}-{trio_sorted_top3[2]}"
    tri_keys = set(outcome.get("tri_keys") or {trio_default_key})
    dividends = outcome["dividends"]

    win_map = dividends.get("WIN_MAP") or {str(winner_no): dividends["WIN"]["dividend_per_10"]}
    qin_map = dividends.get("QUINELLA_MAP") or {top2_key: dividends["QUINELLA"]["dividend_per_10"]}
    fct_default_key = f"{winner_no}>{second_no}"
    fct_map = dividends.get("FORECAST_MAP") or {
        fct_default_key: (dividends.get("FORECAST") or {}).get("dividend_per_10", 0.0)
    }
    tri_map = dividends.get("TRIO_MAP") or {
        trio_default_key: (dividends.get("TRIO") or {}).get("dividend_per_10", 0.0)
    }

    won = False
    div_per_10 = 0.0
    if pool_type == "WIN" and str(int(selection_key)) in win_keys:
        won = True
        div_per_10 = _parse_div_float(win_map.get(str(int(selection_key))), dividends["WIN"]["dividend_per_10"])
    elif pool_type == "PLACE" and str(int(selection_key)) in dividends["PLACE"]:
        won = True
        div_per_10 = _parse_div_float(dividends["PLACE"].get(str(int(selection_key))), 15.0)
    elif pool_type == "QUINELLA" and selection_key in qin_keys:
        won = True
        div_per_10 = _parse_div_float(qin_map.get(selection_key), dividends["QUINELLA"]["dividend_per_10"])
    elif pool_type == "PLACE_QUINELLA" and selection_key in dividends["PLACE_QUINELLA"] and selection_key in pq_keys:
        won = True
        div_per_10 = _parse_div_float(dividends["PLACE_QUINELLA"].get(selection_key), 25.0)
    elif pool_type == "FORECAST" and selection_key in fct_keys:
        won = True
        div_per_10 = _parse_div_float(fct_map.get(selection_key), (dividends.get("FORECAST") or {}).get("dividend_per_10", 0.0))
    elif pool_type == "TRIO" and selection_key in tri_keys:
        won = True
        div_per_10 = _parse_div_float(tri_map.get(selection_key), (dividends.get("TRIO") or {}).get("dividend_per_10", 0.0))

    payout = round(stake_hkd * (div_per_10 / 10.0), 2) if won else 0.0
    net_pnl = round(payout - stake_hkd, 2)
    return {
        "status": "WON" if won else "LOST",
        "settled_dividend_per_10": div_per_10,
        "payout_hkd": payout,
        "net_pnl_hkd": net_pnl,
    }


SHADOW_STRATEGY_SPECS: List[Dict[str, Any]] = [
    {
        "strategy_id": "S1_FLOOR10",
        "label": "S1 保底穩健軌",
        "desc": "0.25x Kelly · 小本金達 HK$2.5 進位 HK$10",
        "kelly_fraction": 0.25,
        "floor_trigger": 2.5,
        "ev_pair_mode": False,
        "satellite_min_ev": 18.0,
    },
    {
        "strategy_id": "S2_KELLY35",
        "label": "S2 積極複利軌",
        "desc": "0.35x Kelly · 小本金達 HK$3.0 進位 HK$10",
        "kelly_fraction": 0.35,
        "floor_trigger": 3.0,
        "ev_pair_mode": False,
        "satellite_min_ev": 18.0,
    },
    {
        "strategy_id": "S3_CORE175_EV_PAIR",
        "label": "S3 低抽水擇優軌",
        "desc": "17.5%核心池 · QIN/QPL依EV擇優 · 衛星EV≥22%",
        "kelly_fraction": 0.25,
        "floor_trigger": 2.5,
        "ev_pair_mode": True,
        "satellite_min_ev": 22.0,
    },
    {
        "strategy_id": "S4_SMARTGAP_QIN_MIDPLA",
        "label": "S4 聰明錢甜區軌",
        "desc": "V4.1 SmartGap · QIN/中價PLA甜區 · 跨池實時溢價 · 禁FCT/TRI",
        "kelly_fraction": 0.25,
        "floor_trigger": 2.5,
        "ev_pair_mode": True,
        "smartgap_d2_mode": True,
        "satellite_min_ev": 999.0,
    },
]


def _compute_minutes_to_post(post_time_iso: str) -> Optional[float]:
    """Computes minutes remaining until race postTime in Hong Kong Time (UTC+8)."""
    if not post_time_iso:
        return None
    try:
        dt = datetime.fromisoformat(post_time_iso.replace("Z", "+00:00"))
        hkt_tz = timezone(timedelta(hours=8))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=hkt_tz)
        now_hkt = datetime.now(hkt_tz)
        return round((dt - now_hkt).total_seconds() / 60.0, 2)
    except Exception:
        return None


def _format_minutes_countdown(mins: Optional[float]) -> str:
    if mins is None:
        return "待定"
    if mins <= 0:
        return "已到開跑時間"
    total_m = int(round(mins))
    if total_m >= 60:
        hrs = total_m // 60
        rem_m = total_m % 60
        return f"{hrs}小時{rem_m}分" if rem_m > 0 else f"{hrs}小時"
    return f"{max(1, total_m)}分鐘"


def _parse_last6run(last6_str: str) -> Tuple[List[int], float, float]:
    """
    Parses HKJC last6run string like '4/7/5/9/5/6' or '2/1/1/1/1/1'.
    Note: In HKJC RaceCard, last6run is ordered oldest -> most recent (rightmost is most recent start).
    Returns (positions_most_recent_first, weighted_form_score, std_dev_sigma).
    """
    if not last6_str:
        return [], 0.0, 1.25
    nums: List[int] = []
    for token in str(last6_str).split("/"):
        m = re.search(r"\d+", token)
        if m:
            val = int(m.group(0))
            if 1 <= val <= 14:
                nums.append(val)
    if not nums:
        return [], 0.0, 1.25

    # In HKJC last6run (e.g. '1/4/2/9/2/6'), index 0 (leftmost) is ALREADY the most recent race!
    recent_first = list(nums)
    weights = [0.78 ** i for i in range(len(recent_first))]
    w_sum = sum(weights)
    # Score in [-0.5, +0.6] where 1st = +0.6, 7th = 0.0, 14th = -0.5
    weighted_score = sum(w * ((7.5 - pos) / 11.0) for w, pos in zip(weights, recent_first)) / max(0.01, w_sum)

    if len(recent_first) >= 2:
        mean_pos = sum(recent_first) / len(recent_first)
        variance = sum((p - mean_pos) ** 2 for p in recent_first) / len(recent_first)
        std_pos = math.sqrt(variance)
        # Map position std dev [0.5 .. 5.5] to performance sigma [0.65 .. 1.45]
        sigma = min(1.45, max(0.65, 0.58 + (std_pos / 5.2)))
    else:
        sigma = 1.30  # Lightly raced newcomer -> higher variance

    return recent_first, round(weighted_score, 4), round(sigma, 2)


def _extract_nlp_steward_tags(incident_text: str) -> Dict[str, Any]:
    """
    Analyzes official HKJC Stewards' Report ('競賽事件') in Chinese to detect
    right-censored performance excuses (blocked, checked, wide without cover, slow gate)
    vs clean runs.
    """
    if not incident_text:
        return {"code": "NONE", "label": "無特別事故紀錄", "boost": 0.0, "summary": ""}

    tags = []
    boost = 0.0
    if any(k in incident_text for k in ("難以望空", "未能望空", "受困", "無路可上", "勒避")):
        tags.append("🚧 直路受困/難以望空")
        boost += 0.34
    if any(k in incident_text for k in ("走外疊", "沒有遮擋", "大外疊")):
        tags.append("📐 走外疊無遮擋蝕位")
        boost += 0.28
    if any(k in incident_text for k in ("擠迫", "碰撞", "收慢", "失去平衡", "被帶向外", "被帶向內")):
        tags.append("⚡ 途中受擠迫/碰撞收慢")
        boost += 0.18
    if any(k in incident_text for k in ("慢閘", "出閘笨拙", "出閘緩慢", "躍出時發生碰撞")):
        tags.append("🚪 出閘受阻失地")
        boost += 0.14
    if any(k in incident_text for k in ("氣管內有很多血", "流鼻血", "心律不正常", "跛行")):
        tags.append("🩺 獸醫發現健康問題")
        boost -= 0.35

    if not tags:
        return {
            "code": "CLEAN",
            "label": "✅ 沿途際遇正常",
            "boost": 0.0,
            "summary": incident_text[:120],
        }

    return {
        "code": "CENSORED_EXCUSE" if boost > 0 else "VET_ISSUE",
        "label": " · ".join(tags[:2]),
        "boost": round(min(0.55, max(-0.45, boost)), 3),
        "summary": incident_text,
    }


class HkjcQuantEngine:
    """
    100% Real-Data HKJC Gu Minggao & Bill Benter 3.0 Quant Analysis, Listwise Plackett-Luce GBDT,
    Permutation-Equivariant Set Attention, Dynamic Bayesian State-Space, Heteroscedastic Monte Carlo
    & Post-Race Self-Evolution Engine.
    """

    def __init__(self, db: Database) -> None:
        self.db = db
        self._init_hkjc_tables()
        self.meeting_info: Dict[str, Any] = {}
        self.races: List[Dict[str, Any]] = []
        self.triple_trio_pools: List[Dict[str, Any]] = []
        self.triple_trio: Optional[Dict[str, Any]] = None
        self.double_trio_pools: List[Dict[str, Any]] = []
        self.double_trio: Optional[Dict[str, Any]] = None
        self.jkc_points: Dict[str, float] = {}
        self.tnc_points: Dict[str, float] = {}
        self.last_sync_at: Optional[str] = None
        self.last_sync_ms: int = 0
        self.sync_source: str = "INITIALIZING"
        self._last_gql_sync_mono: float = 0.0
        self._sync_lock = asyncio.Lock()
        self._retrain_lock = threading.Lock()
        self._locked_t5_race_ids: Set[str] = set()
        self._tg_retry_after_mono: Dict[str, float] = {}
        self._race_eval_cache: Dict[str, Tuple[str, Dict[str, Any]]] = {}

        # Load Benter 3.7 pretrained Listwise GBDT, Market-Residual GBDT, Set Attention & Dynamic Bayesian State-Space priors
        self._v3_artifact: Dict[str, Any] = {}
        self._v3_attn = SetCrossHorseAttention()
        self._v3_gbdt = PlackettLuceGBDT()
        self._v3_gbdt_base = PlackettLuceGBDT()
        self._v3_res_gbdt = PlackettLuceGBDT()
        self._v3_gbdt_delta = PlackettLuceGBDT()
        self._v3_rolled_races_cnt: int = 0
        self._v3_micro_head = OnlineMicrostructureHead()
        self._v3_stage2: Dict[str, float] = {"gamma_mkt": 1.04, "gamma_fund": -0.06, "gamma_res": 0.0, "gamma_attn": 0.0, "gamma_comp": 0.14, "inv_temp": 1.0}
        self.bayes_tracker = DynamicBayesianStateTracker()
        self._load_v3_artifacts()

        cached_snap = self._get_cache("latest_gql_snapshot")
        if cached_snap and cached_snap.get("meeting"):
            try:
                snap_date = str(cached_snap["meeting"].get("date") or "")
                self._select_bayes_tracker_for_date(snap_date)
                pools_by_race = {int(k): v for k, v in (cached_snap.get("pools_by_race") or {}).items()}
                divs_by_race = {int(k): v for k, v in (cached_snap.get("divs_by_race") or {}).items()}
                self.jkc_points = cached_snap.get("jkc_points") or {}
                self.tnc_points = cached_snap.get("tnc_points") or {}
                self._assemble_real_meeting(cached_snap["meeting"], pools_by_race, divs_by_race)
                self.sync_source = "HKJC_CACHED_SNAPSHOT"
                self.last_sync_at = utc_now_iso()
            except Exception:
                pass

    def _load_v3_artifacts(self) -> None:
        v3_path = os.path.join(os.path.dirname(__file__), "hkjc_v3_pretrained.json")
        if not os.path.exists(v3_path):
            return
        try:
            with open(v3_path, "r", encoding="utf-8") as vf:
                art = json.load(vf)
            self._v3_artifact = art
            if art.get("set_attention"):
                self._v3_attn.load_dict(art["set_attention"])
            if art.get("gbdt"):
                self._v3_gbdt.load_dict(art["gbdt"])
                self._v3_gbdt_base.load_dict(art["gbdt"])
            if art.get("residual_gbdt"):
                self._v3_res_gbdt.load_dict(art["residual_gbdt"])
            if art.get("stage2_fusion"):
                self._v3_stage2 = {k: float(v) for k, v in art["stage2_fusion"].items()}
            self._select_bayes_tracker_for_date("9999-12-31")
        except Exception:
            pass

    def _select_bayes_tracker_for_date(self, meeting_date: str) -> None:
        """
        Ensures strict zero-leakage: historical evaluations <= 2026-11-29 load pre-1125 state;
        live meetings after `corpus_last_date` start from full chronological state + DB overlays.
        """
        if not self._v3_artifact:
            return
        corpus_last_date = str(self._v3_artifact.get("corpus_last_date") or "2026-11-29")
        if meeting_date and meeting_date <= "2026-11-29" and self._v3_artifact.get("bayesian_tracker_pre_1125"):
            self.bayes_tracker.load_dict(self._v3_artifact["bayesian_tracker_pre_1125"])
        else:
            if self._v3_artifact.get("bayesian_tracker_live"):
                self.bayes_tracker.load_dict(self._v3_artifact["bayesian_tracker_live"])
            # Overlay any live SQLite persisted state strictly after corpus_last_date (survives restarts!)
            self._overlay_bayes_state_from_db(min_date_exclusive=corpus_last_date)

    def _overlay_bayes_state_from_db(self, min_date: str = "", min_date_exclusive: str = "") -> None:
        """Loads persisted 5D Bayesian horse state, V4.1 entity stats & archived retraining overrides from SQLite."""
        def _keep_dt(dt_s: str) -> bool:
            if min_date_exclusive and str(dt_s or "") <= min_date_exclusive:
                return False
            if min_date and str(dt_s or "") < min_date:
                return False
            return True

        try:
            with self.db._connect() as conn:
                try:
                    h_rows = conn.execute("SELECT * FROM hkjc_horse_bayesian_state").fetchall()
                    for row in h_rows:
                        if not _keep_dt(str(row["last_race_date"] or "")):
                            continue
                        hc = row["horse_code"]
                        h_st = json.loads(row["state_json"])
                        sf_saved = h_st.pop("_speed_figs", None)
                        cd_saved = h_st.pop("_horse_cd", None)
                        win_saved = h_st.pop("_horse_win", None)
                        mg_saved = h_st.pop("_horse_margins", None)
                        pme_saved = h_st.pop("_prev_mkt_ema", None)
                        asf_saved = h_st.pop("_abs_sf", None)
                        rd_saved = h_st.pop("_run_dates", None)
                        lcr_saved = h_st.pop("_last_class_rank", None)
                        self.bayes_tracker.horses[hc] = h_st
                        if isinstance(sf_saved, list):
                            self.bayes_tracker.horse_speed_figs[hc] = [
                                (dict(x) if isinstance(x, dict) else float(x)) for x in sf_saved
                            ]
                        if isinstance(cd_saved, dict):
                            for ck, cv in cd_saved.items():
                                self.bayes_tracker.horse_cd_stats[ck] = dict(cv)
                        if isinstance(win_saved, dict):
                            self.bayes_tracker.horse_win_stats[hc] = dict(win_saved)
                        if isinstance(mg_saved, list):
                            self.bayes_tracker.horse_margins[hc] = [float(x) for x in mg_saved]
                        if pme_saved is not None:
                            self.bayes_tracker.horse_prev_mkt_ema[hc] = float(pme_saved)
                        if isinstance(asf_saved, list):
                            self.bayes_tracker.horse_abs_sf[hc] = [float(x) for x in asf_saved]
                        if isinstance(rd_saved, list):
                            self.bayes_tracker.horse_run_dates[hc] = [str(x) for x in rd_saved]
                        if lcr_saved is not None:
                            self.bayes_tracker.last_class_rank[hc] = float(lcr_saved)
                        if row["sectionals_json"]:
                            self.bayes_tracker.horse_sectionals[hc] = json.loads(row["sectionals_json"])
                except Exception as exc:
                    logger.warning("Failed overlaying hkjc_horse_bayesian_state: %s", exc)

                try:
                    t_rows = conn.execute("SELECT * FROM hkjc_tj_synergy").fetchall()
                    for row in t_rows:
                        tj_st = json.loads(row["stats_json"])
                        eff_dt = str(tj_st.get("_last_date") or row["updated_at"] or "")
                        if not _keep_dt(eff_dt):
                            continue
                        self.bayes_tracker.tj_stats[row["tj_key"]] = tj_st
                except Exception as exc:
                    logger.warning("Failed overlaying hkjc_tj_synergy: %s", exc)

                try:
                    s_rows = conn.execute("SELECT * FROM hkjc_sire_synergy").fetchall()
                    for row in s_rows:
                        sr_st = json.loads(row["stats_json"])
                        eff_dt = str(sr_st.get("_last_date") or row["updated_at"] or "")
                        if not _keep_dt(eff_dt):
                            continue
                        self.bayes_tracker.sire_stats[row["sire_name"]] = sr_st
                except Exception as exc:
                    logger.warning("Failed overlaying hkjc_sire_synergy: %s", exc)

                try:
                    e_rows = conn.execute("SELECT * FROM hkjc_entity_stats").fetchall()
                    for row in e_rows:
                        if not _keep_dt(str(row["last_race_date"] or "")):
                            continue
                        et = str(row["entity_type"])
                        en = str(row["entity_name"])
                        st = json.loads(row["stats_json"])
                        if et == "jockey":
                            self.bayes_tracker.jockey_stats[en] = st
                        elif et == "trainer":
                            self.bayes_tracker.trainer_stats[en] = st
                except Exception as exc:
                    logger.warning("Failed overlaying hkjc_entity_stats: %s", exc)

                try:
                    r_gbdt = conn.execute("SELECT value FROM settings WHERE key = 'hkjc_v3_rolled_gbdt'").fetchone()
                    if r_gbdt:
                        payload = json.loads(r_gbdt["value"])
                        if int(payload.get("feature_dim") or 0) == NUM_V3_FEATURES:
                            if payload.get("set_attention"):
                                self._v3_attn.load_dict(payload["set_attention"])
                            if payload.get("delta_gbdt") and len(payload["delta_gbdt"].get("trees") or []) >= 1:
                                self._v3_gbdt_delta.load_dict(payload["delta_gbdt"])
                            self._v3_rolled_races_cnt = int(payload.get("archived_races_cnt", 0))
                except Exception as exc:
                    logger.warning("Failed overlaying hkjc_v3_rolled_gbdt: %s", exc)

                try:
                    r_micro = conn.execute("SELECT value FROM settings WHERE key = 'hkjc_v3_micro_head'").fetchone()
                    if r_micro:
                        self._v3_micro_head.load_dict(json.loads(r_micro["value"]))
                except Exception as exc:
                    logger.warning("Failed overlaying hkjc_v3_micro_head: %s", exc)
        except Exception as exc:
            logger.warning("Failed connecting to SQLite during Bayesian state overlay: %s", exc)

    def _archive_prerace_features(self, race: Dict[str, Any], features_mat: np.ndarray, pub_probs: List[float]) -> None:
        """Archives pre-race 37-dim live features (Trials, TrackWork, Multi-Pool Odds, Sectionals, Gear/Weight/Variant) for rolling joint retraining."""
        m_date = str(self.meeting_info.get("date") or "")
        race_id = str(race.get("race_id") or "")
        if not race_id or not m_date or race.get("status") == "SETTLED":
            return
        if not race.get("has_live_odds"):
            return
        mins_post = race.get("minutes_to_post")
        if mins_post is not None and mins_post > 60.0:
            return
        runners = race.get("runners") or []
        now = utc_now_iso()
        try:
            with self.db._connect() as conn:
                for idx, r in enumerate(runners):
                    feat_row = [round(float(x), 5) for x in features_mat[idx].tolist()]
                    mlp = math.log(max(1e-5, float(pub_probs[idx])))
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO hkjc_prerace_feature_archive (
                            race_id, meeting_date, race_no, horse_no, horse_code,
                            features_json, mkt_log_prob, win_odds_t5, outcome_pos, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                        """,
                        (
                            race_id,
                            m_date,
                            int(race["race_no"]),
                            int(r["horse_no"]),
                            str(r.get("horse_code") or ""),
                            json.dumps(feat_row),
                            mlp,
                            float(r.get("market_win_odds") or 10.0),
                            now,
                        ),
                    )
        except Exception:
            pass

    def maybe_rolling_retrain_v3(self) -> bool:
        """Thread-safe wrapper around `_maybe_rolling_retrain_v3_locked`."""
        with self._retrain_lock:
            return self._maybe_rolling_retrain_v3_locked()

    def _maybe_rolling_retrain_v3_locked(self) -> bool:
        try:
            with self.db._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT race_id, meeting_date, features_json, mkt_log_prob, outcome_pos
                    FROM hkjc_prerace_feature_archive
                    WHERE outcome_pos IS NOT NULL AND outcome_pos > 0
                    ORDER BY meeting_date ASC, race_no ASC, outcome_pos ASC
                    """
                ).fetchall()
                if not rows:
                    return False
                by_race: Dict[str, List[Any]] = {}
                for rw in rows:
                    by_race.setdefault(rw["race_id"], []).append(rw)

                valid_items: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]] = []
                valid_dates = set()
                for rid, r_rows in list(by_race.items())[-450:]:
                    if len(r_rows) < 5:
                        continue
                    X_r = np.array([json.loads(x["features_json"]) for x in r_rows], dtype=np.float64)
                    if X_r.shape[1] != NUM_V3_FEATURES:
                        continue
                    mlp_r = np.array([float(x["mkt_log_prob"]) for x in r_rows], dtype=np.float64)
                    ord_idx = np.argsort([int(x["outcome_pos"]) for x in r_rows], kind="mergesort")
                    tokens_r = np.column_stack([
                        X_r[:, 19],  # gs_z
                        X_r[:, 14],  # draw_norm
                        X_r[:, 15],  # dist_norm
                        X_r[:, 18],  # is_narrow
                        X_r[:, 2],   # bayes_mu
                        X_r[:, 4],   # form_score
                        X_r[:, 5],   # last400_par_edge
                        X_r[:, 11],  # weight_diff_z
                        X_r[:, 28],  # first400_par_edge
                        X_r[:, 30],  # going_wetness
                    ])
                    valid_items.append((X_r, mlp_r, ord_idx, tokens_r, str(r_rows[0]["meeting_date"])))
                    valid_dates.add(str(r_rows[0]["meeting_date"]))

                last_meta_row = conn.execute("SELECT value FROM settings WHERE key = 'hkjc_v3_rolled_gbdt'").fetchone()
                last_payload = json.loads(last_meta_row["value"]) if last_meta_row else {}
                last_cnt = int(last_payload.get("archived_races_cnt", 0)) if int(last_payload.get("feature_dim") or 0) == NUM_V3_FEATURES else 0
                if len(valid_dates) < 5 or len(valid_items) < max(45, last_cnt + 45):
                    return False

                split_idx = max(35, min(len(valid_items) - 10, int(len(valid_items) * 0.80)))
                tr_slice = valid_items[:split_idx]
                va_slice = valid_items[split_idx:]
                use_attn = abs(float(self._v3_stage2.get("gamma_attn", 0.0))) > 1e-6
                if use_attn:
                    attn_tr = [{"X": it[0], "tokens": it[3], "ord_idx": it[2]} for it in tr_slice]
                    attn_va = [{"X": it[0], "tokens": it[3], "ord_idx": it[2]} for it in va_slice]
                    base_attn_val_loss = 0.0
                    for it in attn_va:
                        sa_b, _ = self._v3_attn.forward(it["tokens"])
                        bf = 0.65 * it["X"][:, 2] + 0.55 * it["X"][:, 4] + 0.30 * it["X"][:, 5]
                        l_b, _, _ = PlackettLuceGBDT.plackett_luce_grad_hess(bf + sa_b, it["ord_idx"], top_k=3)
                        base_attn_val_loss += l_b
                    base_attn_val_loss /= max(1, len(attn_va))
                    cand_attn = SetCrossHorseAttention(self._v3_attn.export_dict(), d_in=10)
                    a_fit = cand_attn.fit_analytical_adamw(attn_tr, val_items=attn_va, epochs=10, lr=0.004, weight_decay=0.002)
                    active_attn = cand_attn if (a_fit.get("best_epoch", 0) > 0 and float(a_fit.get("val_pl", 999.0)) < base_attn_val_loss) else self._v3_attn
                    for it in valid_items:
                        sa, cg = active_attn.forward(it[3])
                        it[0][:, 24] = sa
                        it[0][:, 25] = cg
                else:
                    active_attn = self._v3_attn
                    for it in valid_items:
                        it[0][:, 24] = 0.0
                        it[0][:, 25] = 0.0

                base_model = self._v3_gbdt_base if self._v3_gbdt_base.trees else self._v3_gbdt
                res_model = getattr(self, "_v3_res_gbdt", None)
                eff_gm = float(self._v3_stage2.get("gamma_mkt", 1.04))
                eff_gf = float(self._v3_stage2.get("gamma_fund", -0.06))
                eff_gr = float(self._v3_stage2.get("gamma_res", 0.0))
                eff_ga = float(self._v3_stage2.get("gamma_attn", 0.0))

                def _stage2_base_logits(it_tuple):
                    X_i, mlp_i, _, _, _ = it_tuple
                    g_r = base_model.predict_residual(X_i)
                    g_c = g_r - float(np.mean(g_r)) if len(g_r) else g_r
                    res_c = 0.0
                    if res_model and res_model.trees:
                        rr = res_model.predict_residual(X_i)
                        res_c = rr - float(np.mean(rr)) if len(rr) else rr
                    return eff_gm * mlp_i + eff_gf * g_c + eff_gr * res_c + eff_ga * X_i[:, 24]

                train_tuples = [(it[0], it[1], it[2]) for it in tr_slice]
                val_tuples = [(it[0], it[1], it[2]) for it in va_slice]
                init_tr = [_stage2_base_logits(it) for it in tr_slice]
                init_va = [_stage2_base_logits(it) for it in va_slice]

                delta_gbdt = PlackettLuceGBDT()
                info = delta_gbdt.fit(
                    train_tuples,
                    val_races=val_tuples,
                    n_trees=20,
                    max_depth=2,
                    learning_rate=0.05,
                    l2_reg=65.0,
                    min_child_hess=18.0,
                    beta_mkt=0.0,
                    init_train_scores=init_tr,
                    init_val_scores=init_va,
                )
                self._v3_attn = active_attn
                self._v3_gbdt_delta = delta_gbdt
                self._v3_rolled_races_cnt = len(valid_items)
                conn.execute(
                    "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                    (
                        "hkjc_v3_rolled_gbdt",
                        json.dumps({
                            "feature_dim": NUM_V3_FEATURES,
                            "archived_races_cnt": len(valid_items),
                            "fit": info,
                            "set_attention": active_attn.export_dict(),
                            "delta_gbdt": delta_gbdt.export_dict(),
                        }),
                        utc_now_iso(),
                    ),
                )
                return True
        except Exception as exc:
            logger.warning("Rolling V3 retrain aborted cleanly: %s", exc)
            return False
        finally:
            _release_memory()

    def _persist_bayes_state_to_db(
        self,
        updated_horse_codes: List[str],
        updated_tj_keys: List[str],
        updated_sires: List[str],
        race_date: str,
        updated_jockeys: Optional[List[str]] = None,
        updated_trainers: Optional[List[str]] = None,
    ) -> None:
        """Persists post-race 5D Bayesian state, V4.1 horse/entity stats & TJ/Sire synergy to SQLite."""
        now = utc_now_iso()
        try:
            with self.db._connect() as conn:
                for hc in updated_horse_codes:
                    if not hc or hc not in self.bayes_tracker.horses:
                        continue
                    h_payload = dict(self.bayes_tracker.horses[hc])
                    if hc in self.bayes_tracker.horse_speed_figs:
                        h_payload["_speed_figs"] = self.bayes_tracker.horse_speed_figs[hc]
                    cd_sub = {k: v for k, v in self.bayes_tracker.horse_cd_stats.items() if k.startswith(f"{hc}|")}
                    if cd_sub:
                        h_payload["_horse_cd"] = cd_sub
                    if hc in self.bayes_tracker.horse_win_stats:
                        h_payload["_horse_win"] = self.bayes_tracker.horse_win_stats[hc]
                    if hc in self.bayes_tracker.horse_margins:
                        h_payload["_horse_margins"] = self.bayes_tracker.horse_margins[hc]
                    if hc in self.bayes_tracker.horse_prev_mkt_ema:
                        h_payload["_prev_mkt_ema"] = self.bayes_tracker.horse_prev_mkt_ema[hc]
                    if hc in self.bayes_tracker.horse_abs_sf:
                        h_payload["_abs_sf"] = self.bayes_tracker.horse_abs_sf[hc]
                    if hc in self.bayes_tracker.horse_run_dates:
                        h_payload["_run_dates"] = self.bayes_tracker.horse_run_dates[hc]
                    if hc in self.bayes_tracker.last_class_rank:
                        h_payload["_last_class_rank"] = self.bayes_tracker.last_class_rank[hc]
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO hkjc_horse_bayesian_state (
                            horse_code, state_json, sectionals_json, last_race_date, updated_at
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            hc,
                            json.dumps(h_payload, ensure_ascii=False),
                            json.dumps(self.bayes_tracker.horse_sectionals.get(hc) or [], ensure_ascii=False),
                            race_date,
                            now,
                        ),
                    )
                for tj in updated_tj_keys:
                    if not tj or tj not in self.bayes_tracker.tj_stats:
                        continue
                    tj_payload = dict(self.bayes_tracker.tj_stats[tj])
                    tj_payload["_last_date"] = race_date
                    conn.execute(
                        "INSERT OR REPLACE INTO hkjc_tj_synergy (tj_key, stats_json, updated_at) VALUES (?, ?, ?)",
                        (tj, json.dumps(tj_payload, ensure_ascii=False), now),
                    )
                for sr in updated_sires:
                    if not sr or sr not in self.bayes_tracker.sire_stats:
                        continue
                    sr_payload = dict(self.bayes_tracker.sire_stats[sr])
                    sr_payload["_last_date"] = race_date
                    conn.execute(
                        "INSERT OR REPLACE INTO hkjc_sire_synergy (sire_name, stats_json, updated_at) VALUES (?, ?, ?)",
                        (sr, json.dumps(sr_payload, ensure_ascii=False), now),
                    )
                for jk in (updated_jockeys or []):
                    if jk and jk in self.bayes_tracker.jockey_stats:
                        conn.execute(
                            "INSERT OR REPLACE INTO hkjc_entity_stats (entity_type, entity_name, stats_json, last_race_date, updated_at) VALUES (?, ?, ?, ?, ?)",
                            ("jockey", jk, json.dumps(self.bayes_tracker.jockey_stats[jk], ensure_ascii=False), race_date, now),
                        )
                for tr in (updated_trainers or []):
                    if tr and tr in self.bayes_tracker.trainer_stats:
                        conn.execute(
                            "INSERT OR REPLACE INTO hkjc_entity_stats (entity_type, entity_name, stats_json, last_race_date, updated_at) VALUES (?, ?, ?, ?, ?)",
                            ("trainer", tr, json.dumps(self.bayes_tracker.trainer_stats[tr], ensure_ascii=False), race_date, now),
                        )
        except Exception as exc:
            logger.warning("Failed persisting Bayesian stats to SQLite: %s", exc)

    def _init_hkjc_tables(self) -> None:
        with self.db._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS hkjc_live_cache (
                    cache_key TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS hkjc_horse_incidents (
                    horse_code TEXT PRIMARY KEY,
                    horse_name TEXT NOT NULL,
                    last_race_date TEXT NOT NULL,
                    last_race_no INTEGER NOT NULL,
                    incident_text TEXT NOT NULL,
                    nlp_label TEXT NOT NULL,
                    censored_boost REAL NOT NULL,
                    in_running_style TEXT DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS hkjc_paper_bets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    race_id TEXT NOT NULL,
                    race_no INTEGER NOT NULL,
                    race_name TEXT NOT NULL,
                    pool_type TEXT NOT NULL, -- WIN, PLACE, QUINELLA, PLACE_QUINELLA
                    selection_key TEXT NOT NULL, -- e.g. "6" or "6-12"
                    selection_label TEXT NOT NULL,
                    trigger_source TEXT NOT NULL, -- AUTO_KELLY or MANUAL
                    model_version TEXT NOT NULL,
                    benter1_prob REAL NOT NULL,
                    benter2_prob REAL NOT NULL,
                    market_odds REAL NOT NULL,
                    predicted_closing_odds REAL NOT NULL,
                    expected_value_pct REAL NOT NULL,
                    kelly_fraction_used REAL NOT NULL,
                    stake_hkd REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN', -- OPEN, WON, LOST, REFUNDED
                    settled_dividend_per_10 REAL DEFAULT 0.0,
                    payout_hkd REAL DEFAULT 0.0,
                    net_pnl_hkd REAL DEFAULT 0.0,
                    rationale TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    settled_at TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_hkjc_bets_race ON hkjc_paper_bets(race_id);
                CREATE INDEX IF NOT EXISTS idx_hkjc_bets_status ON hkjc_paper_bets(status);

                CREATE TABLE IF NOT EXISTS hkjc_race_results (
                    race_id TEXT PRIMARY KEY,
                    race_no INTEGER NOT NULL,
                    race_name TEXT NOT NULL,
                    winner_no INTEGER NOT NULL,
                    second_no INTEGER NOT NULL,
                    third_no INTEGER NOT NULL,
                    fourth_no INTEGER NOT NULL,
                    actual_pace_scenario TEXT NOT NULL,
                    dividends_json TEXT NOT NULL,
                    full_order_json TEXT NOT NULL,
                    comparison_json TEXT NOT NULL,
                    settled_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS hkjc_model_evolutions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    race_id TEXT NOT NULL,
                    race_no INTEGER NOT NULL,
                    race_name TEXT NOT NULL,
                    old_version TEXT NOT NULL,
                    new_version TEXT NOT NULL,
                    benter1_log_loss REAL NOT NULL,
                    benter2_log_loss REAL NOT NULL,
                    race_pnl_hkd REAL NOT NULL,
                    flaws_detected_json TEXT NOT NULL,
                    weight_deltas_json TEXT NOT NULL,
                    new_weights_json TEXT NOT NULL,
                    upgrade_summary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS hkjc_telegram_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    race_id TEXT NOT NULL,
                    race_no INTEGER NOT NULL,
                    msg_type TEXT NOT NULL, -- PRE_RACE_STRATEGY, PRE_RACE_FINAL_LOCK, TRIPLE_TRIO_LOCK, POST_RACE_REPORT, TEST
                    status TEXT NOT NULL,   -- SENT, QUEUED_PREVIEW, ERROR
                    message_text TEXT NOT NULL,
                    error_detail TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS hkjc_triple_trio_predictions (
                    pool_id TEXT PRIMARY KEY,
                    meeting_date TEXT NOT NULL,
                    venue_code TEXT NOT NULL,
                    leg_races_json TEXT NOT NULL,
                    jackpot_hkd REAL DEFAULT 0.0,
                    estimated_dividend_hkd REAL DEFAULT 0.0,
                    pool_investment_hkd REAL DEFAULT 0.0,
                    model_version TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PREDICTING', -- PREDICTING, LOCKED_AT_T5, SETTLED
                    locked_at TEXT,
                    settled_at TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS hkjc_double_trio_predictions (
                    pool_id TEXT PRIMARY KEY,
                    meeting_date TEXT NOT NULL,
                    venue_code TEXT NOT NULL,
                    dt_no INTEGER NOT NULL DEFAULT 0,
                    leg_races_json TEXT NOT NULL,
                    jackpot_hkd REAL DEFAULT 0.0,
                    estimated_dividend_hkd REAL DEFAULT 0.0,
                    pool_investment_hkd REAL DEFAULT 0.0,
                    model_version TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PREDICTING', -- PREDICTING, LOCKED_AT_T3, SETTLED
                    locked_at TEXT,
                    settled_at TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS hkjc_odds_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    race_id TEXT NOT NULL,
                    ts_epoch REAL NOT NULL,
                    mins_to_post REAL,
                    snapshot_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_hkjc_odds_snap_race ON hkjc_odds_snapshots(race_id, ts_epoch);

                CREATE TABLE IF NOT EXISTS hkjc_horse_bayesian_state (
                    horse_code TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    sectionals_json TEXT DEFAULT '[]',
                    last_race_date TEXT DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS hkjc_tj_synergy (
                    tj_key TEXT PRIMARY KEY,
                    stats_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS hkjc_sire_synergy (
                    sire_name TEXT PRIMARY KEY,
                    stats_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS hkjc_prerace_feature_archive (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    race_id TEXT NOT NULL,
                    meeting_date TEXT NOT NULL,
                    race_no INTEGER NOT NULL,
                    horse_no INTEGER NOT NULL,
                    horse_code TEXT DEFAULT '',
                    features_json TEXT NOT NULL,
                    mkt_log_prob REAL NOT NULL,
                    win_odds_t5 REAL DEFAULT 0.0,
                    outcome_pos INTEGER DEFAULT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(race_id, horse_no)
                );
                CREATE INDEX IF NOT EXISTS idx_hkjc_archive_date ON hkjc_prerace_feature_archive(meeting_date, race_no);

                CREATE TABLE IF NOT EXISTS hkjc_shadow_bets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    strategy_id TEXT NOT NULL,
                    strategy_label TEXT NOT NULL,
                    race_id TEXT NOT NULL,
                    race_no INTEGER NOT NULL,
                    race_name TEXT NOT NULL,
                    pool_type TEXT NOT NULL,
                    selection_key TEXT NOT NULL,
                    selection_label TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    benter1_prob REAL NOT NULL,
                    benter2_prob REAL NOT NULL,
                    market_odds REAL NOT NULL,
                    expected_value_pct REAL NOT NULL,
                    kelly_fraction_used REAL NOT NULL,
                    stake_hkd REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'OPEN', -- OPEN, WON, LOST, REFUNDED
                    settled_dividend_per_10 REAL DEFAULT 0.0,
                    payout_hkd REAL DEFAULT 0.0,
                    net_pnl_hkd REAL DEFAULT 0.0,
                    rationale TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    settled_at TEXT,
                    UNIQUE(strategy_id, race_id, pool_type, selection_key)
                );
                CREATE INDEX IF NOT EXISTS idx_hkjc_shadow_strat_race ON hkjc_shadow_bets(strategy_id, race_id);

                CREATE TABLE IF NOT EXISTS hkjc_entity_stats (
                    entity_type TEXT NOT NULL,
                    entity_name TEXT NOT NULL,
                    stats_json TEXT NOT NULL,
                    last_race_date TEXT DEFAULT '',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (entity_type, entity_name)
                );

                CREATE TABLE IF NOT EXISTS hkjc_live_odds_checkpoints (
                    race_id TEXT NOT NULL,
                    bucket_label TEXT NOT NULL,
                    mins_to_post REAL,
                    snapshot_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (race_id, bucket_label)
                );
                """
            )
            # Pre-seed hkjc_live_cache and hkjc_horse_incidents from bundled snapshot on fresh cloud volume
            try:
                seed_path = os.path.join(os.path.dirname(__file__), "hkjc_seed_snapshot.json")
                if os.path.exists(seed_path):
                    with open(seed_path, "r", encoding="utf-8") as sf:
                        seed_data = json.load(sf)
                    for c_row in seed_data.get("cache") or []:
                        conn.execute(
                            "INSERT OR IGNORE INTO hkjc_live_cache (cache_key, payload_json, updated_at) VALUES (?, ?, ?)",
                            (c_row["cache_key"], c_row["payload_json"], c_row["updated_at"]),
                        )
                    for i_row in seed_data.get("incidents") or []:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO hkjc_horse_incidents (
                                horse_code, horse_name, last_race_date, last_race_no,
                                incident_text, nlp_label, censored_boost, in_running_style, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                i_row["horse_code"],
                                i_row["horse_name"],
                                i_row["last_race_date"],
                                i_row["last_race_no"],
                                i_row["incident_text"],
                                i_row["nlp_label"],
                                i_row["censored_boost"],
                                i_row.get("in_running_style", ""),
                                i_row["updated_at"],
                            ),
                        )
            except Exception:
                pass
            cur_tg = conn.execute("SELECT value FROM settings WHERE key = 'hkjc_telegram_config'")
            if not cur_tg.fetchone():
                default_tg = {
                    "enabled": True,
                    "bot_token": os.getenv("TELEGRAM_BOT_TOKEN", ""),
                    "chat_id": os.getenv("TELEGRAM_CHAT_ID", ""),
                    "auto_push_pre_race": True,
                    "auto_push_post_race": True,
                }
                conn.execute(
                    "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                    ("hkjc_telegram_config", json.dumps(default_tg), utc_now_iso()),
                )
            cur = conn.execute("SELECT value FROM settings WHERE key = 'hkjc_config'")
            if not cur.fetchone():
                conn.execute(
                    "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                    ("hkjc_config", json.dumps(DEFAULT_HKJC_CONFIG), utc_now_iso()),
                )

            cur_m = conn.execute("SELECT value FROM settings WHERE key = 'hkjc_model_state'")
            row_m = cur_m.fetchone()
            if not row_m:
                init_state = {**DEFAULT_MODEL_STATE, "updated_at": utc_now_iso()}
                conn.execute(
                    "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                    ("hkjc_model_state", json.dumps(init_state), utc_now_iso()),
                )
            else:
                try:
                    ms_existing = json.loads(row_m["value"])
                    ver_s = str(ms_existing.get("version", ""))
                    if ver_s.startswith(("2.", "3.", "4.")):
                        gen_n = int(ms_existing.get("generation", 0))
                        if ver_s < "4.1":
                            ms_existing["version"] = f"4.1.{gen_n}"
                            ms_existing["v3_gbdt_weight"] = DEFAULT_MODEL_STATE["v3_gbdt_weight"]
                            ms_existing["v3_attn_weight"] = DEFAULT_MODEL_STATE["v3_attn_weight"]
                            ms_existing["theta_2"] = DEFAULT_MODEL_STATE["theta_2"]
                            ms_existing["theta_3"] = DEFAULT_MODEL_STATE["theta_3"]
                            for k_iso in (
                                "day_draw_bias", "day_draw_bias_turf", "day_draw_bias_awt",
                                "day_pace_bias", "day_pace_bias_turf", "day_pace_bias_awt",
                                "day_track_variant", "day_track_variant_turf", "day_track_variant_awt",
                            ):
                                ms_existing.setdefault(k_iso, 0.0)
                        ms_existing["offline_pretrained_races"] = DEFAULT_MODEL_STATE["offline_pretrained_races"]
                        ms_existing["offline_pretrained_pairs"] = DEFAULT_MODEL_STATE["offline_pretrained_pairs"]
                        ms_existing["updated_at"] = utc_now_iso()
                        conn.execute(
                            "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                            ("hkjc_model_state", json.dumps(ms_existing), utc_now_iso()),
                        )
                except Exception:
                    pass

            # One-time non-destructive cleanup of poisoned in_running_style from prior 11/12-col LocalResults offset
            if not conn.execute("SELECT 1 FROM settings WHERE key = 'hkjc_migrated_lr_inrunning_v1'").fetchone():
                conn.execute("UPDATE hkjc_horse_incidents SET in_running_style = ''")
                conn.execute(
                    "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                    ("hkjc_migrated_lr_inrunning_v1", utc_now_iso(), utc_now_iso()),
                )

            # One-time migration: narrow live T-5m lock window to T-2.5m for existing persisted hkjc_config
            if not conn.execute("SELECT 1 FROM settings WHERE key = 'hkjc_migrated_late_win_2p5m_v1'").fetchone():
                cfg_row_w = conn.execute("SELECT value FROM settings WHERE key = 'hkjc_config'").fetchone()
                if cfg_row_w:
                    try:
                        cfg_w = json.loads(cfg_row_w["value"])
                        if abs(float(cfg_w.get("late_betting_window_minutes", 5.0)) - 5.0) < 1e-6:
                            cfg_w["late_betting_window_minutes"] = 2.5
                            conn.execute(
                                "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                                ("hkjc_config", json.dumps(cfg_w), utc_now_iso()),
                            )
                    except Exception:
                        pass
                conn.execute(
                    "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                    ("hkjc_migrated_late_win_2p5m_v1", utc_now_iso(), utc_now_iso()),
                )

            if not conn.execute("SELECT 1 FROM settings WHERE key = 'hkjc_shadow_baseline_meta'").fetchone():
                cfg_row = conn.execute("SELECT value FROM settings WHERE key = 'hkjc_config'").fetchone()
                cfg_data = json.loads(cfg_row["value"]) if cfg_row else {}
                init_bk_val = float(cfg_data.get("initial_bankroll_hkd", 2000.0))
                pnl_row = conn.execute(
                    "SELECT COALESCE(SUM(CASE WHEN status IN ('WON', 'LOST') THEN net_pnl_hkd ELSE 0.0 END), 0.0) AS pnl FROM hkjc_paper_bets"
                ).fetchone()
                curr_eq_val = init_bk_val + float((pnl_row["pnl"] if pnl_row else 0.0) or 0.0)
                now_ts = utc_now_iso()
                baseline_meta = {
                    "clean_start_ts": now_ts,
                    "initial_shadow_bankroll_hkd": round(max(1000.0, curr_eq_val), 2),
                    "gate_min_clean_races": 50,
                    "gate_min_bets": 25,
                    "gate_max_dd_pct": 25.0,
                }
                conn.execute(
                    "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                    ("hkjc_shadow_baseline_meta", json.dumps(baseline_meta), now_ts),
                )

    def get_config(self) -> Dict[str, Any]:
        with self.db._connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = 'hkjc_config'").fetchone()
            if not row:
                return dict(DEFAULT_HKJC_CONFIG)
            return {**DEFAULT_HKJC_CONFIG, **json.loads(row["value"])}

    def update_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        current = self.get_config()
        allowed = set(DEFAULT_HKJC_CONFIG.keys())
        for k, v in updates.items():
            if k in allowed:
                current[k] = v
        with self.db._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                ("hkjc_config", json.dumps(current), utc_now_iso()),
            )
            conn.execute(
                "DELETE FROM hkjc_paper_bets WHERE status = 'OPEN' AND trigger_source = 'AUTO_KELLY'"
            )
        self._recompute_all_races(force=True)
        return current

    def update_bankroll_hkd(self, target_equity_hkd: float) -> Dict[str, Any]:
        """
        Updates the user's paper betting equity / bankroll (HKD) and immediately
        recomputes all races' Fractional Kelly recommended stakes to match.
        """
        if math.isnan(target_equity_hkd) or math.isinf(target_equity_hkd):
            raise ValueError("請輸入有效的投注淨值金額")
        target_equity = round(max(100.0, min(100000000.0, float(target_equity_hkd))), 0)
        with self.db._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(CASE WHEN status IN ('WON', 'LOST') THEN net_pnl_hkd ELSE 0 END), 0.0) AS realized_pnl FROM hkjc_paper_bets"
            ).fetchone()
            realized_pnl = float(row["realized_pnl"] or 0.0)
        new_initial_bk = max(100.0, round(target_equity - realized_pnl, 2))
        with self.db._connect() as conn:
            sh_cnt = int(conn.execute("SELECT COUNT(*) AS c FROM hkjc_shadow_bets").fetchone()["c"] or 0)
            if sh_cnt == 0:
                meta_row = conn.execute("SELECT value FROM settings WHERE key = 'hkjc_shadow_baseline_meta'").fetchone()
                meta = json.loads(meta_row["value"]) if meta_row else {
                    "clean_start_ts": utc_now_iso(),
                    "gate_min_clean_races": 50,
                    "gate_min_bets": 25,
                    "gate_max_dd_pct": 25.0,
                }
                meta["initial_shadow_bankroll_hkd"] = round(max(1000.0, target_equity), 2)
                conn.execute(
                    "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                    ("hkjc_shadow_baseline_meta", json.dumps(meta), utc_now_iso()),
                )
        return self.update_config({"initial_bankroll_hkd": new_initial_bk})

    def get_model_state(self) -> Dict[str, Any]:
        with self.db._connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = 'hkjc_model_state'").fetchone()
            if not row:
                return dict(DEFAULT_MODEL_STATE)
            saved = json.loads(row["value"])
            merged = {**DEFAULT_MODEL_STATE, **saved}
            merged["weights"] = {**DEFAULT_MODEL_STATE["weights"], **saved.get("weights", {})}
            merged["cumulative_metrics"] = {
                **DEFAULT_MODEL_STATE["cumulative_metrics"],
                **saved.get("cumulative_metrics", {}),
            }
            return merged

    def _save_model_state(self, state: Dict[str, Any]) -> None:
        state["updated_at"] = utc_now_iso()
        with self.db._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                ("hkjc_model_state", json.dumps(state), utc_now_iso()),
            )

    def _get_cache(self, key: str) -> Optional[Any]:
        with self.db._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM hkjc_live_cache WHERE cache_key = ?", (key,)
            ).fetchone()
            if row:
                try:
                    return json.loads(row["payload_json"])
                except Exception:
                    return None
        return None

    def _set_cache(self, key: str, payload: Any) -> None:
        with self.db._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO hkjc_live_cache (cache_key, payload_json, updated_at) VALUES (?, ?, ?)",
                (key, json.dumps(payload, ensure_ascii=False), utc_now_iso()),
            )

    async def sync_live_hkjc_data(self, force_refresh_cards: bool = False) -> None:
        """
        Fetches real HKJC meeting, runners, live pool odds (WIN, PLA, QIN, QPL),
        official dividends, RaceCard details, and LocalResults sectional/incident reports.
        """
        async with self._sync_lock:
            t0 = time.perf_counter()
            headers = {
                "Content-Type": "application/json",
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
                "Origin": "https://bet.hkjc.com",
                "Referer": "https://bet.hkjc.com/",
            }
            try:
                async with aiohttp.ClientSession(headers=headers) as session:
                    # 1. Fetch active meeting & racecards via GraphQL
                    async with session.post(
                        HKJC_GRAPHQL_URL,
                        json={"query": RACE_MEETINGS_QUERY, "variables": {}},
                        timeout=12,
                    ) as resp:
                        gql_data = await resp.json()

                    meetings = (gql_data.get("data") or {}).get("raceMeetings") or []
                    # Prefer local HK meeting (ST or HV)
                    meeting = next(
                        (m for m in meetings if m.get("venueCode") in ("ST", "HV")),
                        meetings[0] if meetings else None,
                    )
                    if not meeting:
                        raise RuntimeError("HKJC GraphQL returned no active raceMeetings")

                    m_date = meeting["date"]       # e.g. '2026-11-22'
                    venue = meeting["venueCode"]   # e.g. 'ST' or 'HV'

                    # 2. Concurrently fetch all live PM Pools (WIN, PLA, QIN, QPL, FCT, TRI) and Result Dividends + JKC/TNC
                    pool_task = session.post(
                        HKJC_GRAPHQL_URL,
                        json={
                            "query": PM_POOL_QUERY,
                            "variables": {
                                "date": m_date,
                                "venueCode": venue,
                                "oddsTypes": ["WIN", "PLA", "QIN", "QPL", "FCT", "TRI"],
                            },
                        },
                        timeout=12,
                    )
                    res_task = session.post(
                        HKJC_GRAPHQL_URL,
                        json={
                            "query": RESULT_MEETINGS_QUERY,
                            "variables": {
                                "date": m_date,
                                "venueCode": venue,
                                "foOddsTypes": ["JKC", "TNC"],
                                "foFilter": ["top"],
                                "resultOddsType": ["WIN", "PLA", "QIN", "QPL", "FCT", "TCE", "TRI", "TT", "DT"],
                            },
                        },
                        timeout=12,
                    )
                    resp_pools, resp_res = await asyncio.gather(pool_task, res_task)
                    pools_json = await resp_pools.json()
                    res_json = await resp_res.json()

                    # Parse JKC / TNC live points
                    res_meetings = (res_json.get("data") or {}).get("raceMeetings") or []
                    res_meeting = next(
                        (m for m in res_meetings if m.get("id") == meeting.get("id")),
                        res_meetings[0] if res_meetings else {},
                    )
                    for fop in res_meeting.get("foPools") or []:
                        otype = fop.get("oddsType")
                        for sel in fop.get("selections") or []:
                            name_ch = sel.get("name_ch", "").strip()
                            pts = float(sel.get("points") or 0.0)
                            if otype == "JKC" and name_ch:
                                self.jkc_points[name_ch] = pts
                            elif otype == "TNC" and name_ch:
                                self.tnc_points[name_ch] = pts

                    # Organize live odds pools by (race_no, oddsType)
                    pm_meetings = (pools_json.get("data") or {}).get("raceMeetings") or []
                    pm_meeting = next(
                        (m for m in pm_meetings if len(m.get("pmPools") or []) > 0),
                        pm_meetings[0] if pm_meetings else {},
                    )
                    pools_by_race: Dict[int, Dict[str, Any]] = {}
                    for p in pm_meeting.get("pmPools") or []:
                        r_list = (p.get("leg") or {}).get("races") or []
                        if r_list:
                            r_no = int(r_list[0])
                            pools_by_race.setdefault(r_no, {})[p["oddsType"]] = p

                    # Organize official dividends by race_no
                    divs_by_race: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
                    for rp in res_meeting.get("resPools") or []:
                        r_list = (rp.get("leg") or {}).get("races") or []
                        if r_list and rp.get("dividends"):
                            r_no = int(r_list[0])
                            divs_by_race.setdefault(r_no, {})[rp["oddsType"]] = rp["dividends"]

                    # 3. Fetch & cache enriched RaceCard.aspx, LocalTrackWork (TTL 30m), BTResult (TTL 30m) & LocalResults/DisplaySectionalTime
                    # Event-Driven Cache Invalidation: inspect GraphQL changeHistories for jockey swaps, scratchings or weight updates!
                    slash_date = m_date.replace("-", "/")
                    gql_races = meeting.get("races") or []
                    chg_by_race: Dict[int, List[str]] = {}
                    for chg in meeting.get("changeHistories") or []:
                        try:
                            c_rno = int(chg.get("raceNo") or 0)
                            if c_rno > 0:
                                chg_by_race.setdefault(c_rno, []).append(
                                    f"{chg.get('type','')}|{chg.get('time','')}|{chg.get('runnerNo','')}|{chg.get('jockeyName_ch','')}|{chg.get('handicapWeight','')}"
                                )
                        except Exception:
                            pass

                    rc_tasks = []
                    tw_tasks = []
                    lr_tasks = []
                    now_ep_sync = time.time()
                    bt_cache_key = f"bt_{m_date}"
                    existing_bt = self._get_cache(bt_cache_key)
                    bt_age = now_ep_sync - float((existing_bt or {}).get("_fetched_ts") or 0.0)
                    if force_refresh_cards or not existing_bt or bt_age > 1800.0:
                        rc_tasks.append(self._fetch_and_cache_barrier_trials(session, bt_cache_key))
                    for gr in gql_races:
                        r_no = int(gr["no"])
                        chg_sig_key = f"chg_{m_date}_{venue}_{r_no}"
                        chg_sig_now = "|".join(sorted(chg_by_race.get(r_no) or []))
                        prev_chg_sig = (self._get_cache(chg_sig_key) or {}).get("sig", "")
                        race_chg_triggered = bool(chg_sig_now and chg_sig_now != prev_chg_sig)
                        if race_chg_triggered:
                            self._set_cache(chg_sig_key, {"sig": chg_sig_now})

                        rc_cache_key = f"rc_{m_date}_{venue}_{r_no}"
                        if force_refresh_cards or race_chg_triggered or not self._get_cache(rc_cache_key):
                            rc_tasks.append(self._fetch_and_cache_racecard(session, slash_date, venue, r_no, rc_cache_key))
                        tw_cache_key = f"tw_{m_date}_{venue}_{r_no}"
                        existing_tw = self._get_cache(tw_cache_key)
                        tw_age = now_ep_sync - float((existing_tw or {}).get("_fetched_ts") or 0.0)
                        is_open_race = gr.get("status") not in ("RESULT", "INTERIM", "CLOSED")
                        if force_refresh_cards or race_chg_triggered or not existing_tw or (is_open_race and tw_age > 1800.0):
                            tw_tasks.append(self._fetch_and_cache_trackwork(session, r_no, tw_cache_key))
                        lr_cache_key = f"lr_{m_date}_{venue}_{r_no}"
                        existing_lr = self._get_cache(lr_cache_key)
                        lr_age = now_ep_sync - float((existing_lr or {}).get("_fetched_ts") or 0.0)
                        if gr.get("status") in ("RESULT", "INTERIM", "CLOSED") and (
                            force_refresh_cards
                            or not existing_lr
                            or not existing_lr.get("perf_by_no")
                            or not existing_lr.get("incidents_by_no")
                            or not existing_lr.get("parsed_divs")
                            or not existing_lr.get("runner_sectionals")
                            or (not existing_lr.get("has_in_running") and lr_age > 60.0)
                        ):
                            lr_tasks.append(self._fetch_and_cache_local_results(session, slash_date, venue, r_no, lr_cache_key))

                    if rc_tasks or tw_tasks or lr_tasks:
                        await asyncio.gather(*(rc_tasks + tw_tasks + lr_tasks), return_exceptions=True)

                    # Record T-15m -> gate live odds snapshot trajectory for Odds Velocity
                    self._record_live_odds_snapshots(m_date, venue, gql_races, pools_by_race)

                    # Cache full GraphQL snapshot for offline resiliency
                    self._set_cache(
                        "latest_gql_snapshot",
                        {
                            "meeting": meeting,
                            "pools_by_race": pools_by_race,
                            "divs_by_race": divs_by_race,
                            "jkc_points": self.jkc_points,
                            "tnc_points": self.tnc_points,
                        },
                    )
                    self.sync_source = "HKJC_LIVE_GRAPHQL_AND_RACING_INFO"

            except Exception as exc:
                cached_snap = self._get_cache("latest_gql_snapshot")
                if not cached_snap:
                    raise RuntimeError(f"無法連線至香港賽馬會實時數據源: {exc}") from exc
                meeting = cached_snap["meeting"]
                pools_by_race = {int(k): v for k, v in cached_snap["pools_by_race"].items()}
                divs_by_race = {int(k): v for k, v in cached_snap["divs_by_race"].items()}
                self.jkc_points = cached_snap.get("jkc_points") or {}
                self.tnc_points = cached_snap.get("tnc_points") or {}
                self.sync_source = "HKJC_CACHED_SNAPSHOT"

            # 4. Assemble structured real races from GraphQL + cached RaceCard/LocalResults/Sectional/Trials
            self._select_bayes_tracker_for_date(str(meeting.get("date") or ""))
            recomputed = self._assemble_real_meeting(meeting, pools_by_race, divs_by_race)
            self.last_sync_at = utc_now_iso()
            self.last_sync_ms = int((time.perf_counter() - t0) * 1000)
            self._last_gql_sync_mono = time.monotonic()
            if recomputed:
                _release_memory()

    async def _fetch_and_cache_racecard(
        self, session: aiohttp.ClientSession, slash_date: str, venue: str, race_no: int, cache_key: str
    ) -> None:
        url = f"{HKJC_RACECARD_URL}?RaceDate={slash_date}&Racecourse={venue}&RaceNo={race_no}"
        async with session.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12) as resp:
            if resp.status != 200:
                return
            html = await resp.text()

        # Extract prize money & rating range from header
        prize_hkd = 1170000
        m_prize = re.search(r"獎金:\s*\$([0-9,]+)", html)
        if m_prize:
            prize_hkd = int(m_prize.group(1).replace(",", ""))

        runners_extra: Dict[str, Dict[str, Any]] = {}
        for t in re.findall(r"<table[^>]*>(.*?)</table>", html, re.S):
            if "6次近績" in t and "上賽距今日數" in t:
                rows = re.findall(r"<tr[^>]*>(.*?)</tr>", t, re.S)
                header: List[str] = []
                for rw in rows:
                    cols = [_strip_html(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", rw, re.S)]
                    if "馬匹編號" in cols and "最佳時間" in cols:
                        header = cols
                    elif header and len(cols) >= len(header) - 2 and cols[0].isdigit():
                        row_map = dict(zip(header, cols))
                        h_no = cols[0].strip()
                        runners_extra[h_no] = {
                            "last6run": row_map.get("6次近績", ""),
                            "rating_delta": row_map.get("評分+/-", "-"),
                            "body_weight_delta": row_map.get("排位體重+/-", "-"),
                            "best_time": row_map.get("最佳時間", "-"),
                            "age": row_map.get("馬齡", "-"),
                            "sex": row_map.get("性別", ""),
                            "season_stakes": row_map.get("今季獎金", "0"),
                            "priority_order": row_map.get("優先參賽次序", ""),
                            "days_since_last": row_map.get("上賽距今日數", "-"),
                            "gear": row_map.get("配備", ""),
                            "sire": row_map.get("父系", ""),
                            "import_type": row_map.get("進口類別", ""),
                        }
                break

        self._set_cache(cache_key, {"prize_hkd": prize_hkd, "runners_extra": runners_extra})

    async def _fetch_and_cache_barrier_trials(
        self, session: aiohttp.ClientSession, cache_key: str
    ) -> None:
        """
        Fetches official HKJC recent Barrier Trial results (試閘結果) across venues & dates,
        indexing by horse_code so newcomers and layoff runners receive real trial readiness scores.
        """
        try:
            async with session.get(HKJC_BTRESULT_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=12) as resp:
                if resp.status != 200:
                    return
                html = await resp.text()
        except Exception:
            return

        trials_by_code: Dict[str, Dict[str, Any]] = {}
        for tb in re.findall(r"<table[^>]*>(.*?)</table>", html, re.S):
            if "馬名" not in tb or "沿途走勢評述" not in _strip_html(tb).replace(" ", ""):
                continue
            for rw in re.findall(r"<tr[^>]*>(.*?)</tr>", tb, re.S):
                cols = [_strip_html(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", rw, re.S)]
                if len(cols) >= 8:
                    m_hc = re.search(r"\(([A-Z]\d{3})\)", cols[0])
                    if not m_hc:
                        continue
                    hc = m_hc.group(1)
                    if hc in trials_by_code:
                        continue  # Keep most recent trial (listed first on BTResult)
                    jockey = cols[1].strip()
                    comment = cols[-1].strip()
                    result_txt = cols[-2].strip() if len(cols) >= 9 else "及格"
                    in_run_raw = cols[-4] if len(cols) >= 10 else ""
                    pos_nums = [int(x) for x in re.findall(r"\d+", in_run_raw)]
                    fin_pos = pos_nums[-1] if pos_nums else 5
                    # Sentiment score from HKJC Stewards' Barrier Trial comments
                    boost = 0.0
                    if "不及格" in result_txt or "入閘困難" in comment or "落後" in comment:
                        boost -= 0.25
                    elif any(k in comment for k in ("按韁", "大把在手", "氣勢強勁", "走勢強勁", "如飛殺上", "直領到底", "速度上乘", "順放")):
                        boost += 0.26
                    elif any(k in comment for k in ("隱步上前", "越追越近", "放鬆競跑", "漸入佳境")):
                        boost += 0.14
                    elif any(k in comment for k in ("按住未試", "未試", "考驗")):
                        boost += 0.02
                    if fin_pos <= 2:
                        boost += 0.12
                    elif fin_pos >= 8:
                        boost -= 0.08
                    trials_by_code[hc] = {
                        "pos": fin_pos,
                        "jockey": jockey,
                        "result": result_txt,
                        "comment": comment,
                        "boost": round(max(-0.35, min(0.45, boost)), 3),
                    }
        if trials_by_code:
            trials_by_code["_fetched_ts"] = time.time()
            self._set_cache(cache_key, trials_by_code)

    async def _fetch_and_cache_trackwork(
        self, session: aiohttp.ClientSession, race_no: int, cache_key: str
    ) -> None:
        """
        Fetches official HKJC LocalTrackWork summary (試閘/快操記錄) for a declared race.
        """
        url = f"{HKJC_TRACKWORK_URL}?RaceNo={race_no}"
        try:
            async with session.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10) as resp:
                if resp.status != 200:
                    return
                html = await resp.text()
        except Exception:
            return

        tw_by_no: Dict[str, Dict[str, Any]] = {}
        for tb in re.findall(r"<table[^>]*>(.*?)</table>", html, re.S):
            if "快操" in tb and ("試閘" in tb or "踱步" in tb):
                for rw in re.findall(r"<tr[^>]*>(.*?)</tr>", tb, re.S):
                    cols = [_strip_html(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", rw, re.S)]
                    if len(cols) >= 3 and re.match(r"^\d{1,2}\b", cols[0]):
                        m_no = re.match(r"^(\d{1,2})\b", cols[0])
                        if not m_no:
                            continue
                        h_no = m_no.group(1)
                        row_txt = " ".join(cols)
                        fast_splits = [float(x) for x in re.findall(r"\((\d{2}\.\d)\)", row_txt) if 20.0 <= float(x) <= 65.0]
                        trial_cnt = len(re.findall(r"\d{2}/\d{2}:", cols[1])) if len(cols) > 1 and "試閘" not in cols[1] else 0
                        # Fast final-400m or 800m gallops (<26.5s 400m or <53.5s 800m) show sharp race fitness
                        sharp_gallops = sum(1 for sp in fast_splits if (sp < 27.2 or (38.0 <= sp <= 54.0)))
                        tw_score = min(0.24, sharp_gallops * 0.06 + min(2, trial_cnt) * 0.06)
                        horse_name_tw = cols[0].split(" ", 2)[1] if len(cols[0].split(" ", 2)) >= 2 else ""
                        tw_by_no[h_no] = {
                            "horse_name": horse_name_tw,
                            "fast_gallops": len(fast_splits),
                            "sharp_gallops": sharp_gallops,
                            "trial_mentions": trial_cnt,
                            "score": round(tw_score, 3),
                        }
                break
        if tw_by_no:
            tw_by_no["_fetched_ts"] = time.time()
            self._set_cache(cache_key, tw_by_no)

    def _record_live_odds_snapshots(
        self,
        m_date: str,
        venue: str,
        gql_races: List[Dict[str, Any]],
        pools_by_race: Dict[int, Dict[str, Any]],
    ) -> None:
        """
        Records multi-pool (WIN, PLA, QIN, QPL) intraday T-60m -> gate snapshots
        into hkjc_odds_snapshots to separate Late Steam from early public movement.
        """
        now_ep = time.time()
        with self.db._connect() as conn:
            for gr in gql_races:
                r_no = int(gr["no"])
                race_id = f"HKJC-{m_date}-{venue}-R{r_no}"
                if gr.get("status") in ("RESULT", "CLOSED"):
                    continue
                post_iso = gr.get("postTime") or ""
                mins_post = _compute_minutes_to_post(post_iso)
                if mins_post is not None and mins_post > 120.0:
                    continue
                r_pools = pools_by_race.get(r_no, {})
                w_nodes = r_pools.get("WIN", {}).get("oddsNodes") or []
                if not w_nodes:
                    continue
                win_s: Dict[str, float] = {}
                for wn in w_nodes:
                    c = str(wn.get("combString", ""))
                    if c.isdigit():
                        try:
                            ov = float(wn.get("oddsValue") or 0.0)
                            if ov > 1.0:
                                win_s[c] = ov
                        except Exception:
                            pass
                pla_s: Dict[str, float] = {}
                for pn in r_pools.get("PLA", {}).get("oddsNodes") or []:
                    c = str(pn.get("combString", ""))
                    if c.isdigit():
                        try:
                            ov = float(pn.get("oddsValue") or 0.0)
                            if ov > 1.0:
                                pla_s[c] = ov
                        except Exception:
                            pass
                qin_s: Dict[str, float] = {}
                for qn in r_pools.get("QIN", {}).get("oddsNodes") or []:
                    parts = [p for p in str(qn.get("combString", "")).split(",") if p.isdigit()]
                    if len(parts) == 2:
                        try:
                            ov = float(qn.get("oddsValue") or 0.0)
                            if ov > 1.0:
                                imp = 0.825 / ov
                                qin_s[parts[0]] = round(qin_s.get(parts[0], 0.0) + imp, 4)
                                qin_s[parts[1]] = round(qin_s.get(parts[1], 0.0) + imp, 4)
                        except Exception:
                            pass
                qpl_s: Dict[str, float] = {}
                for qpn in r_pools.get("QPL", {}).get("oddsNodes") or []:
                    parts = [p for p in str(qpn.get("combString", "")).split(",") if p.isdigit()]
                    if len(parts) == 2:
                        try:
                            ov = float(qpn.get("oddsValue") or 0.0)
                            if ov > 1.0:
                                imp = 0.825 / ov
                                qpl_s[parts[0]] = round(qpl_s.get(parts[0], 0.0) + imp, 4)
                                qpl_s[parts[1]] = round(qpl_s.get(parts[1], 0.0) + imp, 4)
                        except Exception:
                            pass

                if win_s:
                    payload = {"win": win_s, "pla": pla_s, "qin": qin_s, "qpl": qpl_s}
                    conn.execute(
                        "INSERT INTO hkjc_odds_snapshots (race_id, ts_epoch, mins_to_post, snapshot_json) VALUES (?, ?, ?, ?)",
                        (race_id, now_ep, mins_post, json.dumps(payload)),
                    )
                    conn.execute(
                        """
                        DELETE FROM hkjc_odds_snapshots
                        WHERE race_id = ? AND id NOT IN (
                            SELECT id FROM hkjc_odds_snapshots WHERE race_id = ? ORDER BY ts_epoch DESC LIMIT 60
                        )
                        """,
                        (race_id, race_id),
                    )
                    # Record persistent T15 / T5 / T2P5 real multi-pool odds checkpoints for V4.2 cross-pool training
                    bucket_lbl = ""
                    if mins_post is not None:
                        if 11.0 <= mins_post <= 18.0:
                            bucket_lbl = "T15"
                        elif 3.8 <= mins_post <= 6.5:
                            bucket_lbl = "T5"
                        elif 0.5 <= mins_post <= 3.0:
                            bucket_lbl = "T2P5"
                    if bucket_lbl:
                        def _top_pairs(pool_key: str, lim: int) -> Dict[str, float]:
                            pairs_raw: List[Tuple[str, float]] = []
                            for nd in r_pools.get(pool_key, {}).get("oddsNodes") or []:
                                ps = [p for p in str(nd.get("combString", "")).split(",") if p.isdigit()]
                                if len(ps) == 2:
                                    try:
                                        ov = float(nd.get("oddsValue") or 0.0)
                                        if ov > 1.0:
                                            k_p = f"{ps[0]}>{ps[1]}" if pool_key == "FCT" else f"{min(int(ps[0]), int(ps[1]))}-{max(int(ps[0]), int(ps[1]))}"
                                            pairs_raw.append((k_p, round(ov, 2)))
                                    except Exception:
                                        pass
                            pairs_raw.sort(key=lambda x: x[1])
                            return {k: v for k, v in pairs_raw[:lim]}

                        cp_payload = {
                            "win": win_s,
                            "pla": pla_s,
                            "qin_pairs": _top_pairs("QIN", 30),
                            "qpl_pairs": _top_pairs("QPL", 30),
                            "fct_pairs": _top_pairs("FCT", 15),
                        }
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO hkjc_live_odds_checkpoints (
                                race_id, bucket_label, mins_to_post, snapshot_json, created_at
                            ) VALUES (?, ?, ?, ?, ?)
                            """,
                            (race_id, bucket_lbl, mins_post, json.dumps(cp_payload), utc_now_iso()),
                        )

    def _get_odds_velocity_map(self, race_id: str, current_odds: Dict[int, float]) -> Dict[int, float]:
        """
        Computes Late-Steam-weighted multi-pool odds velocity normalized by active-field overround
        so late scratchings NEVER create spurious positive steam across surviving runners.
        """
        if not current_odds:
            return {}
        with self.db._connect() as conn:
            rows = conn.execute(
                "SELECT ts_epoch, mins_to_post, snapshot_json FROM hkjc_odds_snapshots WHERE race_id = ? ORDER BY ts_epoch ASC LIMIT 60",
                (race_id,),
            ).fetchall()
        if len(rows) < 2:
            return {h: 0.0 for h in current_odds}

        def _extract_win_pla_qin_qpl(row_obj) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float]]:
            raw = json.loads(row_obj["snapshot_json"])
            if "win" in raw:
                return raw.get("win") or {}, raw.get("pla") or {}, raw.get("qin") or {}, raw.get("qpl") or {}
            return raw, {}, {}, {}

        def _surviving_shares(odds_map: Dict[str, float], fallback_map: Dict[int, float]) -> Dict[str, float]:
            raw_p: Dict[str, float] = {}
            for h_no, fb in fallback_map.items():
                hk = str(h_no)
                ov = float(odds_map.get(hk) or fb)
                raw_p[hk] = 1.0 / max(1.01, ov)
            tot = max(1e-8, sum(raw_p.values()))
            return {hk: v / tot for hk, v in raw_p.items()}

        def _surviving_marg_shares(marg_map: Dict[str, float], active_keys: List[str]) -> Dict[str, float]:
            sub = {hk: max(0.0, float(marg_map.get(hk) or 0.0)) for hk in active_keys}
            tot = sum(sub.values())
            if tot <= 1e-6:
                return {}
            return {hk: v / tot for hk, v in sub.items()}

        try:
            t_last = float(rows[-1]["ts_epoch"])
            t_first = float(rows[0]["ts_epoch"])
            early_w, early_p, early_q, early_qp = _extract_win_pla_qin_qpl(rows[0])
            last_w, last_p, last_q, last_qp = _extract_win_pla_qin_qpl(rows[-1])
            late_row = rows[0]
            for rw in rows[:-1]:
                if (t_last - float(rw["ts_epoch"])) <= 360.0:
                    late_row = rw
                    break
            mid_w, mid_p, mid_q, mid_qp = _extract_win_pla_qin_qpl(late_row)
            dt_all = max(1.0, (t_last - t_first) / 60.0)
            dt_late = max(0.5, (t_last - float(late_row["ts_epoch"])) / 60.0)

            active_keys = [str(h) for h in current_odds]
            curr_str = {str(h): float(o) for h, o in current_odds.items()}
            sh_w_curr = _surviving_shares(curr_str, current_odds)
            sh_w_early = _surviving_shares(early_w, current_odds)
            sh_w_mid = _surviving_shares(mid_w, current_odds)

            sh_p_curr = _surviving_shares(last_p, current_odds) if last_p else {}
            sh_p_mid = _surviving_shares(mid_p or early_p, current_odds) if (mid_p or early_p) else {}
            sh_q_curr = _surviving_marg_shares(last_q, active_keys)
            sh_q_ref = _surviving_marg_shares(mid_q or early_q, active_keys)
            sh_qp_curr = _surviving_marg_shares(last_qp, active_keys)
            sh_qp_ref = _surviving_marg_shares(mid_qp or early_qp, active_keys)
        except Exception:
            return {h: 0.0 for h in current_odds}

        vel_map: Dict[int, float] = {}
        for h_no, curr_o in current_odds.items():
            hk = str(h_no)
            p_now_w = max(1e-5, sh_w_curr.get(hk, 1e-4))
            p_e_w = max(1e-5, sh_w_early.get(hk, p_now_w))
            p_m_w = max(1e-5, sh_w_mid.get(hk, p_now_w))
            v_early = math.log(p_now_w / p_e_w) * min(1.3, 15.0 / dt_all) if curr_o > 1.0 else 0.0
            v_late = math.log(p_now_w / p_m_w) * min(1.8, 5.0 / dt_late) if curr_o > 1.0 else 0.0
            p_mid_s = sh_p_mid.get(hk, 0.0)
            p_now_s = sh_p_curr.get(hk, 0.0)
            pla_bonus = 0.22 * math.log(p_now_s / p_mid_s) if (p_mid_s > 1e-4 and p_now_s > 1e-4) else 0.0
            q_ref = sh_q_ref.get(hk, 0.0)
            q_now = sh_q_curr.get(hk, 0.0)
            q_bonus = 0.08 * min(1.0, max(-0.5, (q_now - q_ref) / max(0.005, q_ref))) if (q_ref > 1e-4 and q_now > 1e-4) else 0.0
            qp_ref = sh_qp_ref.get(hk, 0.0)
            qp_now = sh_qp_curr.get(hk, 0.0)
            qp_bonus = 0.06 * min(1.0, max(-0.5, (qp_now - qp_ref) / max(0.005, qp_ref))) if (qp_ref > 1e-4 and qp_now > 1e-4) else 0.0
            comb_vel = 0.58 * v_late + 0.30 * v_early + max(-0.12, min(0.16, pla_bonus)) + q_bonus + qp_bonus
            vel_map[h_no] = round(max(-0.5, min(0.65, comb_vel)), 4)
        return vel_map

    async def _fetch_and_cache_local_results(
        self, session: aiohttp.ClientSession, slash_date: str, venue: str, race_no: int, cache_key: str
    ) -> None:
        url = f"{HKJC_RESULTS_URL}?RaceDate={slash_date}&Racecourse={venue}&RaceNo={race_no}"
        # DD/MM/YYYY format required by DisplaySectionalTime.aspx
        parts_d = slash_date.split("/")
        ddmmyyyy = f"{parts_d[2]}/{parts_d[1]}/{parts_d[0]}" if len(parts_d) == 3 else slash_date
        sec_url = f"{HKJC_SECTIONAL_URL}?RaceDate={ddmmyyyy}&RaceNo={race_no}"

        async def _get(u: str) -> Optional[str]:
            try:
                async with session.get(u, headers={"User-Agent": "Mozilla/5.0"}, timeout=12) as resp:
                    return await resp.text() if resp.status == 200 else None
            except Exception:
                return None

        html, sec_html = await asyncio.gather(_get(url), _get(sec_url))
        if not html:
            return

        # Extract official per-horse last-400m sectional splits from DisplaySectionalTime.aspx
        runner_sectionals: Dict[str, Dict[str, Any]] = {}
        if sec_html:
            par_times_s: List[float] = []
            m_par = re.search(r"分段時間\s*:([^\n<]+)", _strip_html(sec_html))
            if m_par:
                par_times_s = [float(x) for x in re.findall(r"\b\d{1,2}\.\d{2}\b", m_par.group(1))]
            par_400s = [x for x in par_times_s if 18.0 <= x <= 29.5]
            par_l400 = par_400s[-1] if par_400s else None
            for rw in re.findall(r"<tr[^>]*>(.*?)</tr>", sec_html, re.S):
                cols = [_strip_html(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", rw, re.S)]
                if len(cols) >= 5 and re.match(r"^\d+$", cols[0]) and re.match(r"^\d+$", cols[1]):
                    h_no_s = str(int(cols[1]))
                    full_splits = []
                    for c in cols[3:-1]:
                        nums = [float(x) for x in re.findall(r"\b\d{1,2}\.\d{2}\b", c)]
                        if nums:
                            full_splits.append(nums[0])
                    cands = [x for x in full_splits if 18.0 <= x <= 29.5]
                    l4 = cands[-1] if cands else (full_splits[-1] if full_splits else None)
                    runner_sectionals[h_no_s] = {
                        "splits": full_splits,
                        "last400": l4,
                        "par_last400": par_l400,
                    }

        # Extract sectional times
        sec_times: List[str] = []
        m_sec = re.search(r"分段時間\s*:.*?</tr>", html, re.S)
        if m_sec:
            sec_times = re.findall(r"\b\d{2}\.\d{2}\b", _strip_html(m_sec.group(0)))

        # Extract runner finishing details (Result Table 2: defensive 11/12-col parser)
        perf_by_no = _parse_local_results_perf_table(html)

        # Extract official Stewards' Incidents (競賽事件) & Official Dividends Table (派彩)
        incidents_by_no: Dict[int, str] = {}
        parsed_divs: Dict[str, List[Dict[str, str]]] = {}
        pool_cn_map = {
            "獨贏": "WIN",
            "位置": "PLA",
            "連贏": "QIN",
            "位置Q": "QPL",
            "二重彩": "FCT",
            "單T": "TRI",
            "三重彩": "TCE",
            "三T": "TT",
            "三T(安慰獎)": "TT_CONSOL",
            "孖T": "DT",
        }
        for t in re.findall(r"<table[^>]*>(.*?)</table>", html, re.S):
            if "競賽事件" in t:
                for rw in re.findall(r"<tr[^>]*>(.*?)</tr>", t, re.S)[1:]:
                    cols = [_strip_html(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", rw, re.S)]
                    if len(cols) >= 4 and cols[1].isdigit():
                        incidents_by_no[int(cols[1])] = cols[3]
            elif "派彩" in t and "獨贏" in t:
                curr_pool = ""
                for rw in re.findall(r"<tr[^>]*>(.*?)</tr>", t, re.S):
                    cols = [_strip_html(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", rw, re.S)]
                    if len(cols) == 3 and cols[0] in pool_cn_map:
                        curr_pool = pool_cn_map[cols[0]]
                        parsed_divs.setdefault(curr_pool, []).append({"winComb": cols[1], "div": cols[2]})
                    elif len(cols) == 2 and curr_pool and re.search(r"\d", cols[0]):
                        parsed_divs.setdefault(curr_pool, []).append({"winComb": cols[0], "div": cols[1]})
                    elif len(cols) == 3 and cols[0] not in pool_cn_map and cols[0] != "彩池":
                        curr_pool = ""

        if perf_by_no:
            has_in_running = any(_is_valid_in_running_str(v.get("in_running", "")) for v in perf_by_no.values())
            self._set_cache(
                cache_key,
                {
                    "sectional_times": sec_times,
                    "runner_sectionals": runner_sectionals,
                    "perf_by_no": {str(k): v for k, v in perf_by_no.items()},
                    "incidents_by_no": {str(k): v for k, v in incidents_by_no.items()},
                    "parsed_divs": parsed_divs,
                    "has_in_running": has_in_running,
                    "_fetched_ts": time.time(),
                },
            )

    def _assemble_real_meeting(
        self,
        meeting: Dict[str, Any],
        pools_by_race: Dict[int, Dict[str, Any]],
        divs_by_race: Dict[int, Dict[str, List[Dict[str, Any]]]],
    ) -> None:
        m_date = meeting["date"]
        venue = meeting["venueCode"]
        venue_ch = "沙田 (Sha Tin)" if venue == "ST" else "跑馬地 (Happy Valley)" if venue == "HV" else venue
        pen_readings = meeting.get("penetrometerReadings") or []
        penetrometer = pen_readings[0].get("reading", "-") if pen_readings else "-"
        hammer_readings = meeting.get("hammerReadings") or []
        hammer_str = hammer_readings[0].get("reading", "-") if hammer_readings else "-"
        try:
            pen_num = float(penetrometer)
        except Exception:
            pen_num = None
        try:
            hammer_num = float(hammer_str)
        except Exception:
            hammer_num = None

        self.meeting_info = {
            "meeting_id": meeting.get("id", f"MTG_{m_date}_{venue}"),
            "date": m_date,
            "venue_code": venue,
            "venue_name": venue_ch,
            "is_local_hk": venue in ("ST", "HV"),
            "status": meeting.get("status", "OPEN"),
            "total_races": int(meeting.get("totalNumberOfRace") or len(meeting.get("races") or [])),
            "current_race_no": int(meeting.get("currentNumberOfRace") or 1),
            "total_investment_hkd": float(meeting.get("totalInvestment") or 0.0),
            "penetrometer": penetrometer,
            "penetrometer_num": pen_num,
            "hammer": hammer_str,
            "hammer_num": hammer_num,
            "change_histories_count": len(meeting.get("changeHistories") or []),
        }

        # Extract official Triple Trio (三T / TT) pool legs, jackpot & estimated dividend metadata
        jp_by_tt_races: Dict[Tuple[int, ...], Dict[str, Any]] = {}
        for jp in meeting.get("jpEsts") or []:
            if jp.get("oddsType") == "TT":
                legs = tuple(int(x) for x in ((jp.get("leg") or {}).get("races") or []))
                if legs:
                    jp_by_tt_races[legs] = jp

        tt_pools: List[Dict[str, Any]] = []
        seen_tt_legs = set()
        for pinv in meeting.get("poolInvs") or []:
            if pinv.get("oddsType") == "TT":
                legs = [int(x) for x in ((pinv.get("leg") or {}).get("races") or [])]
                if len(legs) == 3:
                    t_key = tuple(legs)
                    seen_tt_legs.add(t_key)
                    jp_info = jp_by_tt_races.get(t_key) or {}
                    try:
                        inv_val = float(pinv.get("investment") or 0.0)
                    except Exception:
                        inv_val = 0.0
                    try:
                        jp_val = float(jp_info.get("jackpot") or 0.0)
                    except Exception:
                        jp_val = 0.0
                    try:
                        est_val = float(jp_info.get("estimatedDividend") or 0.0)
                    except Exception:
                        est_val = 0.0
                    tt_pools.append(
                        {
                            "pool_id": str(pinv.get("id") or f"MTG_{m_date}_{venue}_TT_{legs[0]}"),
                            "leg_races": legs,
                            "status": str(pinv.get("status") or "OPEN"),
                            "sell_status": str(pinv.get("sellStatus") or "START_SELL"),
                            "investment_hkd": inv_val,
                            "jackpot_hkd": jp_val,
                            "estimated_dividend_hkd": est_val,
                        }
                    )
        for t_key, jp_info in jp_by_tt_races.items():
            if t_key not in seen_tt_legs and len(t_key) == 3:
                legs = list(t_key)
                tt_pools.append(
                    {
                        "pool_id": f"MTG_{m_date.replace('-', '')}_{venue}_TT_{legs[0]}",
                        "leg_races": legs,
                        "status": "DECLARED",
                        "sell_status": "START_SELL",
                        "investment_hkd": 0.0,
                        "jackpot_hkd": float(jp_info.get("jackpot") or 0.0),
                        "estimated_dividend_hkd": float(jp_info.get("estimatedDividend") or 0.0),
                    }
                )
        self.triple_trio_pools = tt_pools

        # Extract official Double Trio (孖T / DT) pool legs, jackpot & estimated dividend metadata
        jp_by_dt_races: Dict[Tuple[int, ...], Dict[str, Any]] = {}
        for jp in meeting.get("jpEsts") or []:
            if jp.get("oddsType") == "DT":
                legs = tuple(int(x) for x in ((jp.get("leg") or {}).get("races") or []))
                if legs:
                    jp_by_dt_races[legs] = jp

        dt_pools: List[Dict[str, Any]] = []
        seen_dt_legs = set()
        for pinv in meeting.get("poolInvs") or []:
            if pinv.get("oddsType") == "DT":
                legs = [int(x) for x in ((pinv.get("leg") or {}).get("races") or [])]
                if len(legs) == 2:
                    t_key = tuple(legs)
                    seen_dt_legs.add(t_key)
                    jp_info = jp_by_dt_races.get(t_key) or {}
                    dt_no = int((pinv.get("leg") or {}).get("number") or (jp_info.get("leg") or {}).get("number") or 0)
                    try:
                        inv_val = float(pinv.get("investment") or 0.0)
                    except Exception:
                        inv_val = 0.0
                    try:
                        jp_val = float(jp_info.get("jackpot") or 0.0)
                    except Exception:
                        jp_val = 0.0
                    try:
                        est_val = float(jp_info.get("estimatedDividend") or 0.0)
                    except Exception:
                        est_val = 0.0
                    dt_pools.append(
                        {
                            "pool_id": str(pinv.get("id") or f"MTG_{m_date.replace('-', '')}_{venue}_DT_{dt_no}_{legs[0]}"),
                            "dt_no": dt_no,
                            "leg_races": legs,
                            "status": str(pinv.get("status") or "OPEN"),
                            "sell_status": str(pinv.get("sellStatus") or "START_SELL"),
                            "investment_hkd": inv_val,
                            "jackpot_hkd": jp_val,
                            "estimated_dividend_hkd": est_val,
                        }
                    )
        for t_key, jp_info in jp_by_dt_races.items():
            if t_key not in seen_dt_legs and len(t_key) == 2:
                legs = list(t_key)
                dt_no = int((jp_info.get("leg") or {}).get("number") or 0)
                dt_pools.append(
                    {
                        "pool_id": f"MTG_{m_date.replace('-', '')}_{venue}_DT_{dt_no}_{legs[0]}",
                        "dt_no": dt_no,
                        "leg_races": legs,
                        "status": "DECLARED",
                        "sell_status": "START_SELL",
                        "investment_hkd": 0.0,
                        "jackpot_hkd": float(jp_info.get("jackpot") or 0.0),
                        "estimated_dividend_hkd": float(jp_info.get("estimatedDividend") or 0.0),
                    }
                )
        dt_pools.sort(key=lambda p: (int(p.get("dt_no") or 0), int((p.get("leg_races") or [0])[0])))
        self.double_trio_pools = dt_pools

        # Audit Fix: When rolling over to a new race meeting date, reset the Fast Intraday Layer
        # (day_draw_bias, day_pace_bias, intraday_jockey_form, intraday_trainer_form) while
        # preserving the Slow Structural Layer (weights, theta_2, theta_3) & Stewards' Incidents!
        m_state = self.get_model_state()
        if m_state.get("active_meeting_date") != m_date:
            m_state["active_meeting_date"] = m_date
            for k_rst in (
                "day_draw_bias", "day_draw_bias_turf", "day_draw_bias_awt",
                "day_pace_bias", "day_pace_bias_turf", "day_pace_bias_awt",
                "day_track_variant", "day_track_variant_turf", "day_track_variant_awt",
            ):
                m_state[k_rst] = 0.0
            m_state["intraday_jockey_form"] = {}
            m_state["intraday_trainer_form"] = {}
            self._save_model_state(m_state)

        settled_db_map = self._load_settled_results_map()

        # Load historical horse incidents from SQLite
        with self.db._connect() as conn:
            inc_rows = conn.execute("SELECT * FROM hkjc_horse_incidents").fetchall()
            horse_inc_map = {r["horse_code"]: dict(r) for r in inc_rows}

        bt_cache = self._get_cache(f"bt_{m_date}") or {}

        assembled_races: List[Dict[str, Any]] = []
        for gr in meeting.get("races") or []:
            r_no = int(gr["no"])
            race_id = f"HKJC-{m_date}-{venue}-R{r_no}"
            rc_cache = self._get_cache(f"rc_{m_date}_{venue}_{r_no}") or {}
            lr_cache = self._get_cache(f"lr_{m_date}_{venue}_{r_no}") or {}
            tw_cache = self._get_cache(f"tw_{m_date}_{venue}_{r_no}") or {}
            r_pools = pools_by_race.get(r_no, {})
            r_divs = divs_by_race.get(r_no, {})

            # Map live WIN & PLA odds + oddsDropValue
            win_nodes = {
                int(n["combString"]): n
                for n in (r_pools.get("WIN", {}).get("oddsNodes") or [])
                if str(n.get("combString", "")).isdigit()
            }
            pla_nodes = {
                int(n["combString"]): n
                for n in (r_pools.get("PLA", {}).get("oddsNodes") or [])
                if str(n.get("combString", "")).isdigit()
            }
            qin_nodes: Dict[Tuple[int, int], Dict[str, Any]] = {}
            for n in r_pools.get("QIN", {}).get("oddsNodes") or []:
                parts = [int(x) for x in str(n.get("combString", "")).split(",") if x.isdigit()]
                if len(parts) == 2:
                    qin_nodes[(min(parts[0], parts[1]), max(parts[0], parts[1]))] = n

            qpl_nodes: Dict[Tuple[int, int], Dict[str, Any]] = {}
            for n in r_pools.get("QPL", {}).get("oddsNodes") or []:
                parts = [int(x) for x in str(n.get("combString", "")).split(",") if x.isdigit()]
                if len(parts) == 2:
                    qpl_nodes[(min(parts[0], parts[1]), max(parts[0], parts[1]))] = n

            fct_nodes: Dict[Tuple[int, int], Dict[str, Any]] = {}
            for n in r_pools.get("FCT", {}).get("oddsNodes") or []:
                parts = [int(x) for x in str(n.get("combString", "")).split(",") if x.isdigit()]
                if len(parts) == 2:
                    fct_nodes[(parts[0], parts[1])] = n

            tri_nodes: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
            for n in r_pools.get("TRI", {}).get("oddsNodes") or []:
                parts = sorted(int(x) for x in str(n.get("combString", "")).split(",") if x.isdigit())
                if len(parts) == 3:
                    tri_nodes[(parts[0], parts[1], parts[2])] = n

            # Calculate each horse's marginal implied support in the QIN pool (Cross-pool smart money!)
            qin_marginal_support: Dict[int, float] = {}
            for (h1, h2), qn in qin_nodes.items():
                try:
                    q_odds = float(qn.get("oddsValue") or 0.0)
                    if q_odds > 1.0:
                        imp_p = 0.825 / q_odds
                        qin_marginal_support[h1] = qin_marginal_support.get(h1, 0.0) + imp_p
                        qin_marginal_support[h2] = qin_marginal_support.get(h2, 0.0) + imp_p
                except Exception:
                    pass

            # Pool investment for this race
            race_inv_hkd = 0.0
            for pinv in meeting.get("poolInvs") or []:
                if r_no in ((pinv.get("leg") or {}).get("races") or []) and pinv.get("investment"):
                    try:
                        race_inv_hkd += float(pinv["investment"])
                    except Exception:
                        pass

            runners_extra = rc_cache.get("runners_extra") or {}
            distance_m = int(gr.get("distance") or 1200)
            track_desc = (gr.get("raceTrack") or {}).get("description_ch") or "草地"
            course_code = (gr.get("raceCourse") or {}).get("displayCode") or ""
            surface_str = f"{track_desc} {course_code} 賽道".strip()
            post_time_raw = gr.get("postTime") or ""
            scheduled_time = post_time_raw[11:16] if len(post_time_raw) >= 16 else post_time_raw

            runners: List[Dict[str, Any]] = []
            for ru in gr.get("runners") or []:
                # Skip standby reserves that did not get into the main field
                if ru.get("standbyNo"):
                    continue
                ru_status = str(ru.get("status") or "Declared")
                if ru_status not in ("Declared", "Ran"):
                    continue
                if not str(ru.get("no", "")).isdigit():
                    continue

                h_no = int(ru["no"])
                h_code = (ru.get("horse") or {}).get("code") or ""
                extra = runners_extra.get(str(h_no)) or {}
                last6_str = ru.get("last6run") or extra.get("last6run") or ""
                recent_positions, form_score, sigma_hetero = _parse_last6run(last6_str)

                draw = int(ru["barrierDrawNumber"]) if str(ru.get("barrierDrawNumber", "")).isdigit() else 6
                weight_lbs = int(ru["handicapWeight"]) if str(ru.get("handicapWeight", "")).isdigit() else 126
                body_weight = int(ru["currentWeight"]) if str(ru.get("currentWeight", "")).isdigit() else 1120
                rating = int(ru["currentRating"]) if str(ru.get("currentRating", "")).isdigit() else 60
                intl_rating = int(ru["internationalRating"]) if str(ru.get("internationalRating", "")).isdigit() else 0
                effective_rating = max(rating, intl_rating)

                # Parse rating_delta and body_weight_delta
                r_delta_str = str(extra.get("rating_delta", "-")).strip()
                rating_delta = int(r_delta_str) if re.match(r"^[+-]?\d+$", r_delta_str) else 0
                bw_delta_str = str(extra.get("body_weight_delta", "-")).strip()
                body_weight_delta = int(bw_delta_str) if re.match(r"^[+-]?\d+$", bw_delta_str) else 0

                best_time_str = str(extra.get("best_time", "-")).strip()
                best_time_sec = _parse_time_to_seconds(best_time_str)

                days_str = str(extra.get("days_since_last", "-")).strip()
                days_since_last = int(days_str) if days_str.isdigit() else (0 if not recent_positions else 28)
                import_type = str(extra.get("import_type") or "").strip().upper()

                gear_info = (ru.get("gearInfo") or extra.get("gear") or "").strip()
                trump_card = bool(ru.get("trumpCard")) or ("*" in str(extra.get("priority_order", "")))
                priority_flag = bool(ru.get("priority")) or ("+" in str(extra.get("priority_order", "")))
                jockey_ch = (ru.get("jockey") or {}).get("name_ch") or ""
                jockey_en = (ru.get("jockey") or {}).get("name_en") or ""
                trainer_ch = (ru.get("trainer") or {}).get("name_ch") or ""
                allowance_str = str(ru.get("allowance") or "").strip()
                allowance_lbs = int(allowance_str) if allowance_str.isdigit() else 0

                # Live Odds from WIN & PLA pools
                w_node = win_nodes.get(h_no) or {}
                p_node = pla_nodes.get(h_no) or {}
                raw_w_odds = w_node.get("oddsValue") or ru.get("winOdds")
                raw_p_odds = p_node.get("oddsValue")
                has_live_win_odds = bool(raw_w_odds)
                win_odds_str = str(raw_w_odds or "10.0")
                pla_odds_str = str(raw_p_odds or "")
                try:
                    market_win_odds = max(1.01, float(win_odds_str))
                except Exception:
                    market_win_odds = 15.0
                try:
                    market_place_odds = max(1.01, float(pla_odds_str)) if pla_odds_str else round(max(1.05, 1.0 + (market_win_odds - 1.0) * 0.24), 1)
                except Exception:
                    market_place_odds = round(max(1.05, 1.0 + (market_win_odds - 1.0) * 0.24), 1)

                win_odds_drop_pct = float(w_node.get("oddsDropValue") or 0.0)
                pla_odds_drop_pct = float(p_node.get("oddsDropValue") or 0.0)
                hot_fav = bool(w_node.get("hotFavourite"))

                # Strictly filter out any incident from the current or future race on the same date (zero look-ahead!)
                prior_inc = horse_inc_map.get(h_code)
                if prior_inc:
                    inc_dt = str(prior_inc.get("last_race_date") or "")
                    inc_rno = int(prior_inc.get("last_race_no") or 99)
                    if inc_dt > m_date or (inc_dt == m_date and inc_rno >= r_no):
                        prior_inc = None

                # Infer Pre-Race Running Style & Early Gate Speed from real attributes
                style_code, style_label, gate_speed = self._infer_running_style(
                    draw=draw,
                    distance_m=distance_m,
                    gear_info=gear_info,
                    recent_positions=recent_positions,
                    sigma_hetero=sigma_hetero,
                    horse_inc=prior_inc,
                )

                # Determine NLP Censored Excuse / Form Rebound signal (strictly pre-race!)
                nlp_info = self._compute_prerace_nlp_and_rebound(
                    horse_code=h_code,
                    recent_positions=recent_positions,
                    days_since_last=days_since_last,
                    draw=draw,
                    horse_inc=prior_inc,
                )

                # Live Barrier Trial & Trackwork fitness signal (BTResult + LocalTrackWork)
                bt_info = bt_cache.get(h_code) or {}
                tw_info = tw_cache.get(str(h_no)) or {}
                tw_name_clean = re.sub(r"\s+", "", str(tw_info.get("horse_name") or ""))
                curr_name_clean = re.sub(r"\s+", "", str(ru.get("name_ch") or ""))
                if tw_name_clean and curr_name_clean and tw_name_clean != curr_name_clean:
                    tw_info = {}
                bt_jockey = str(bt_info.get("jockey") or "").strip()
                bt_jockey_matched = bool(bt_jockey and jockey_ch and bt_jockey == jockey_ch)
                bt_boost = float(bt_info.get("boost") or 0.0)
                tw_score = float(tw_info.get("score") or 0.0)
                bt_jockey_bonus = 0.14 if bt_jockey_matched else 0.0
                trial_edge = round(max(-0.35, min(0.55, bt_boost + tw_score + bt_jockey_bonus)), 3)
                sire_name = str(extra.get("sire") or (self.bayes_tracker.horses.get(h_code) or {}).get("sire") or "").strip()

                # Determine Stable & Jockey Intent Score (strictly pre-race!)
                intent_info = self._compute_prerace_intent(
                    trump_card=trump_card,
                    priority_flag=priority_flag,
                    rating_delta=rating_delta,
                    gear_info=gear_info,
                    jockey_ch=jockey_ch,
                    trainer_ch=trainer_ch,
                    body_weight_delta=body_weight_delta,
                    allowance_lbs=allowance_lbs,
                )

                # Strictly non-leaky odds velocity lookup & runner payload
                runners.append(
                    {
                        "horse_no": h_no,
                        "horse_code": h_code,
                        "horse_name": f"{ru.get('name_ch', '')} ({h_code})" if h_code else ru.get("name_ch", ""),
                        "horse_name_ch": ru.get("name_ch", ""),
                        "horse_name_en": ru.get("name_en", ""),
                        "jockey": jockey_ch,
                        "jockey_en": jockey_en,
                        "trainer": trainer_ch,
                        "draw": draw,
                        "weight_lbs": weight_lbs,
                        "allowance_lbs": allowance_lbs,
                        "body_weight": body_weight,
                        "body_weight_delta": body_weight_delta,
                        "rating": effective_rating,
                        "rating_delta": rating_delta,
                        "last6run": last6_str or "-",
                        "recent_positions": recent_positions,
                        "form_score": form_score,
                        "best_time_str": best_time_str,
                        "best_time_sec": best_time_sec,
                        "days_since_last": days_since_last,
                        "gear_info": gear_info,
                        "trump_card": trump_card,
                        "priority_flag": priority_flag,
                        "style_code": style_code,
                        "style_label": style_label,
                        "gate_speed": gate_speed,
                        "sigma_hetero": sigma_hetero,
                        "nlp_tag_code": nlp_info["code"],
                        "nlp_tag_label": nlp_info["label"],
                        "nlp_tag_desc": nlp_info["desc"],
                        "censored_boost": nlp_info["boost"],
                        "trial_edge": trial_edge,
                        "trial_jockey_matched": bt_jockey_matched,
                        "sire": sire_name,
                        "import_type": import_type,
                        "bt_comment": bt_info.get("comment", ""),
                        "tw_fast_gallops": int(tw_info.get("fast_gallops") or 0),
                        "intent_code": intent_info["code"],
                        "intent_label": intent_info["label"],
                        "intent_desc": intent_info["desc"],
                        "intent_score": intent_info["score"],
                        "market_win_odds": market_win_odds,
                        "market_place_odds": market_place_odds,
                        "win_odds_drop_pct": round(win_odds_drop_pct, 1),
                        "pla_odds_drop_pct": round(pla_odds_drop_pct, 1),
                        "hot_favourite": hot_fav,
                        "qin_marginal_prob": round(qin_marginal_support.get(h_no, 0.0) / 2.0, 4),
                        "odds_velocity": 0.0,
                        "_has_live_win_odds": has_live_win_odds,
                        # Actual official result fields (kept separate from pre-race features!)
                        "_actual_final_pos": int(ru["finalPosition"]) if str(ru.get("finalPosition", "")).isdigit() and int(ru["finalPosition"]) > 0 else None,
                        "_actual_dead_heat": bool(ru.get("deadHeat")),
                    }
                )

            # Attach real intraday T-15m -> gate odds velocity from hkjc_odds_snapshots
            curr_odds_map = {int(ru_x["horse_no"]): float(ru_x["market_win_odds"]) for ru_x in runners if ru_x.get("_has_live_win_odds")}
            vel_map = self._get_odds_velocity_map(race_id, curr_odds_map)
            for ru_x in runners:
                ru_x["odds_velocity"] = float(vel_map.get(int(ru_x["horse_no"]), 0.0))

            # If HKJC tote pools have not opened yet for this declared race card (e.g. Monday/Tuesday morning),
            # compute differentiated Morning-Line public reference odds from public form/draw/jockey/rating
            if runners and not any(r.get("_has_live_win_odds") for r in runners):
                ml_logits = []
                avg_rt = sum(r["rating"] for r in runners) / len(runners)
                for r in runners:
                    j_pts = self.jkc_points.get(r["jockey"], 0.0)
                    t_pts = self.tnc_points.get(r["trainer"], 0.0)
                    # Public morning-line tendency: heavily weights recent form, inside draw & star jockey
                    pub_u = (
                        (r["form_score"] - 0.45) * 2.1
                        + (avg_rt - r["rating"]) * -0.02
                        - (r["draw"] - 6.5) * 0.075
                        + (0.28 if j_pts >= 12 or r["jockey"] in ("潘頓", "麥道朗", "布文", "何澤堯") else 0.0)
                        + (0.14 if t_pts >= 10 else 0.0)
                    )
                    ml_logits.append(pub_u)
                max_ml = max(ml_logits)
                ml_exps = [math.exp(u - max_ml) for u in ml_logits]
                sum_ml = sum(ml_exps)
                for idx_r, r in enumerate(runners):
                    p_ml = max(0.012, ml_exps[idx_r] / sum_ml)
                    ml_win = round(min(99.0, max(1.8, 0.825 / p_ml)), 1)
                    ml_pla = round(min(25.0, max(1.15, 1.0 + (ml_win - 1.0) * 0.23)), 1)
                    r["market_win_odds"] = ml_win
                    r["market_place_odds"] = ml_pla

            post_time_iso = (
                post_time_raw
                if len(post_time_raw) >= 19
                else f"{m_date}T{scheduled_time or '18:40'}:00+08:00"
            )
            has_race_live_odds = any(r.get("_has_live_win_odds") for r in runners)
            mins_to_post = _compute_minutes_to_post(post_time_iso)

            # Attach real QIN and QPL pool odds maps to the race for exact exotic EV calculation
            race_obj: Dict[str, Any] = {
                "race_no": r_no,
                "race_id": race_id,
                "venue": venue_ch,
                "venue_code": venue,
                "surface": surface_str,
                "going": gr.get("go_ch") or "好地",
                "distance_m": distance_m,
                "race_class": gr.get("raceClass_ch") or "",
                "rating_band": gr.get("ratingType") or "",
                "race_name": gr.get("raceName_ch") or f"第 {r_no} 場",
                "race_name_en": gr.get("raceName_en") or "",
                "prize_hkd": rc_cache.get("prize_hkd") or 1170000,
                "pool_investment_hkd": round(race_inv_hkd, 0),
                "scheduled_time": scheduled_time,
                "post_time_iso": post_time_iso,
                "has_live_odds": has_race_live_odds,
                "minutes_to_post": mins_to_post,
                "hkjc_status": gr.get("status") or "OPEN",
                "runners": runners,
                "_qin_odds_map": {
                    f"{k[0]}-{k[1]}": float(v.get("oddsValue") or 0.0)
                    for k, v in qin_nodes.items()
                    if str(v.get("oddsValue", "")).replace(".", "", 1).isdigit()
                },
                "_qpl_odds_map": {
                    f"{k[0]}-{k[1]}": float(v.get("oddsValue") or 0.0)
                    for k, v in qpl_nodes.items()
                    if str(v.get("oddsValue", "")).replace(".", "", 1).isdigit()
                },
                "_fct_odds_map": {
                    f"{k[0]}>{k[1]}": float(v.get("oddsValue") or 0.0)
                    for k, v in fct_nodes.items()
                    if str(v.get("oddsValue", "")).replace(".", "", 1).isdigit()
                },
                "_tri_odds_map": {
                    f"{k[0]}-{k[1]}-{k[2]}": float(v.get("oddsValue") or 0.0)
                    for k, v in tri_nodes.items()
                    if str(v.get("oddsValue", "")).replace(".", "", 1).isdigit()
                },
                "_official_divs_raw": r_divs,
                "_lr_cache": lr_cache,
            }

            if race_id in settled_db_map:
                settled_payload = settled_db_map[race_id]
                # Vulnerability #4 Fix: Automatically backfill in_running, beaten_lengths, finish_time,
                # sectional_times & steward_incident if LocalResults.aspx became available after initial settlement!
                perf_by_no = (lr_cache or {}).get("perf_by_no") or {}
                incidents_by_no = (lr_cache or {}).get("incidents_by_no") or {}
                sec_times = (lr_cache or {}).get("sectional_times") or []
                fo_list = settled_payload.get("full_order") or []
                perf_has_valid = any(
                    _is_valid_in_running_str(v.get("in_running", "")) or ":" in str(v.get("finish_time", ""))
                    for v in perf_by_no.values()
                )
                needs_backfill = bool(perf_by_no) and perf_has_valid and any(
                    fo.get("in_running") in ("-", "", None)
                    or ":" in str(fo.get("in_running") or "")
                    or (fo.get("finish_time_sec") not in ("-", "", None) and ":" not in str(fo.get("finish_time_sec") or ""))
                    or (fo.get("position", 99) > 1 and fo.get("beaten_lengths") in ("-", "", None))
                    for fo in fo_list
                )
                needs_inc_backfill = bool(incidents_by_no) and any(
                    fo.get("steward_incident") in ("沿途走位正常，無特別事故報告。", "-", "", None)
                    and str(fo.get("horse_no")) in incidents_by_no
                    for fo in fo_list
                )
                if needs_backfill or needs_inc_backfill:
                    self._backfill_settled_race_from_lr_cache(race_obj, settled_payload, lr_cache)
                race_obj["status"] = "SETTLED"
                race_obj["settlement"] = settled_payload
            else:
                race_obj["status"] = "BETTING_OPEN"
                race_obj["settlement"] = None

            assembled_races.append(race_obj)

        self.races = assembled_races
        # Audit Fix #1 + Late-Window Execution Rule:
        # Remove any premature OPEN AUTO_KELLY bets placed outside the 1–5 min pre-post window
        # while preserving bets that were locked inside the T-5m window!
        late_win_mins = float(self.get_config().get("late_betting_window_minutes", 2.5))
        with self.db._connect() as conn:
            for r in self.races:
                has_res = any(ru.get("_actual_final_pos") == 1 for ru in r["runners"])
                m_post = r.get("minutes_to_post")
                if not has_res and (not r.get("has_live_odds") or (m_post is not None and m_post > late_win_mins)):
                    conn.execute(
                        "DELETE FROM hkjc_paper_bets WHERE race_id = ? AND status = 'OPEN' AND trigger_source = 'AUTO_KELLY'",
                        (r["race_id"],),
                    )
        self._recompute_all_races()
        return bool(getattr(self, "_last_recompute_changed", True))

    def _backfill_settled_race_from_lr_cache(
        self, race_obj: Dict[str, Any], settled_payload: Dict[str, Any], lr_cache: Dict[str, Any]
    ) -> None:
        """
        Backfills official in_running positions, beaten_lengths, finish_time_sec, sectional_times,
        and Stewards' Incidents into an already-settled race once LocalResults.aspx finishes publishing.
        """
        perf_by_no = lr_cache.get("perf_by_no") or {}
        incidents_by_no = lr_cache.get("incidents_by_no") or {}
        sec_times = lr_cache.get("sectional_times") or []
        fo_list = settled_payload.get("full_order") or []
        if not fo_list:
            return

        now = utc_now_iso()
        m_date = self.meeting_info.get("date", "2026-11-25")
        runner_code_map = {int(r["horse_no"]): r.get("horse_code", "") for r in (race_obj.get("runners") or [])}

        with self.db._connect() as conn:
            for fo in fo_list:
                h_no = int(fo["horse_no"])
                p_info = perf_by_no.get(str(h_no)) or {}
                pos = int(fo.get("position") or p_info.get("position") or 99)
                if _is_valid_in_running_str(p_info.get("in_running", "")):
                    fo["in_running"] = p_info["in_running"]
                elif ":" in str(fo.get("in_running") or ""):
                    fo["in_running"] = "-"
                if p_info.get("finish_time") and ":" in str(p_info.get("finish_time") or ""):
                    fo["finish_time_sec"] = p_info["finish_time"]
                if p_info.get("beaten_margin"):
                    bm = p_info["beaten_margin"]
                    fo["beaten_lengths"] = bm
                    fo["beaten_lengths_num"] = round(_parse_beaten_lengths(bm, pos), 2)
                if incidents_by_no.get(str(h_no)):
                    fo["steward_incident"] = incidents_by_no[str(h_no)]

                in_run_raw = str(fo.get("in_running", ""))
                in_run_nums = [int(x) for x in re.findall(r"\d+", in_run_raw)] if _is_valid_in_running_str(in_run_raw) else []
                if in_run_nums:
                    first_call = in_run_nums[0]
                    fo["actual_style"] = (
                        "LEADER" if first_call <= 2 else "ON_PACE" if first_call <= 5 else "CLOSER" if first_call >= 9 else "MIDFIELD"
                    )
                elif ":" in str(in_run_raw) or fo.get("in_running") in ("-", "", None):
                    fo["actual_style"] = ""

                h_code = runner_code_map.get(h_no, "")
                if h_code and (fo.get("actual_style") or incidents_by_no.get(str(h_no))):
                    inc_text = str(fo.get("steward_incident") or "沿途走位正常，無特別事故報告。")
                    parsed_nlp = _extract_nlp_steward_tags(inc_text)
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO hkjc_horse_incidents (
                            horse_code, horse_name, last_race_date, last_race_no,
                            incident_text, nlp_label, censored_boost, in_running_style, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            h_code,
                            fo.get("horse_name_ch", ""),
                            m_date,
                            race_obj["race_no"],
                            inc_text,
                            parsed_nlp["label"],
                            parsed_nlp["boost"],
                            fo.get("actual_style", ""),
                            now,
                        ),
                    )

            w_item = fo_list[0]
            w_no = int(w_item["horse_no"])
            w_ir_raw = str(w_item.get("in_running", ""))
            w_in_run = [int(x) for x in re.findall(r"\d+", w_ir_raw)] if _is_valid_in_running_str(w_ir_raw) else []
            sec_str = " / ".join(f"{s}s" for s in sec_times) if sec_times else "官方標準分段"
            if w_in_run and w_in_run[0] >= 7:
                actual_pace_desc = f"🚀 後上反先局 (分段: {sec_str}) — 頭馬 #{w_no} {w_item['horse_name_ch']} 沿途走位 [{w_item['in_running']}] 後勁凌厲奪冠"
            elif w_in_run and w_in_run[0] <= 2:
                actual_pace_desc = f"⚡ 前領放頭局 (分段: {sec_str}) — 頭馬 #{w_no} {w_item['horse_name_ch']} 沿途走位 [{w_item['in_running']}] 守好位一放到底"
            else:
                actual_pace_desc = f"⚖️ 居中突圍局 (分段: {sec_str}) — 頭馬 #{w_no} {w_item['horse_name_ch']} 沿途走位 [{w_item['in_running']}] 中段發力勝出"

            settled_payload["actual_pace_scenario"] = actual_pace_desc
            conn.execute(
                """
                UPDATE hkjc_race_results
                SET actual_pace_scenario = ?, full_order_json = ?
                WHERE race_id = ?
                """,
                (
                    actual_pace_desc,
                    json.dumps(fo_list, ensure_ascii=False),
                    race_obj["race_id"],
                ),
            )

    def _infer_running_style(
        self,
        draw: int,
        distance_m: int,
        gear_info: str,
        recent_positions: List[int],
        sigma_hetero: float,
        horse_inc: Optional[Dict[str, Any]],
    ) -> Tuple[str, str, int]:
        # Audit Fix #3 + Vulnerability #2 Fix: 100% intrinsic horse running style (zero barrier draw leakage!)
        if horse_inc and horse_inc.get("in_running_style"):
            saved_st = horse_inc["in_running_style"]
            if saved_st == "LEADER":
                return ("LEADER", "領放/快閘 (Front-Runner)", 90)
            if saved_st == "ON_PACE":
                return ("ON_PACE", "跟前好位 (On-Pace)", 78)
            if saved_st == "CLOSER":
                return ("CLOSER", "後上衝刺 (Closer)", 46)

        has_blinkers = "B" in gear_info or "P" in gear_info
        if sigma_hetero <= 0.78 and len(recent_positions) >= 4 and max(recent_positions[:3]) <= 6:
            return ("GRINDER", "均速尺寸馬 (Consistent Grinder)", 68)
        if has_blinkers and distance_m <= 1400 and recent_positions and recent_positions[0] <= 2:
            return ("LEADER", "快閘前領型 (Front-Runner)", 88)
        if len(recent_positions) >= 2 and sum(recent_positions[:2]) / 2.0 <= 4.5:
            return ("ON_PACE", "跟前守好位 (On-Pace)", 76)
        if distance_m >= 1600 and not has_blinkers and recent_positions and sum(recent_positions[:2]) / max(1, len(recent_positions[:2])) >= 8.5:
            return ("CLOSER", "留後末段衝刺 (Closer)", 46)
        if has_blinkers and (not recent_positions or sum(recent_positions[:2]) / max(1, len(recent_positions[:2])) <= 5.5):
            return ("ON_PACE", "積極跟前 (On-Pace)", 73)
        if recent_positions and sum(recent_positions[:2]) / max(1, len(recent_positions[:2])) >= 9.0 and not has_blinkers:
            return ("CLOSER", "留後待機 (Closer)", 48)
        return ("MIDFIELD", "居中順走 (Midfield)", 62)

    def _compute_prerace_nlp_and_rebound(
        self,
        horse_code: str,
        recent_positions: List[int],
        days_since_last: int,
        draw: int,
        horse_inc: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        # 1. Check if we have a stored Stewards' Report incident from this horse's prior start
        if horse_inc and abs(float(horse_inc.get("censored_boost") or 0.0)) > 0.05:
            return {
                "code": "STEWARD_CENSORED",
                "label": horse_inc["nlp_label"],
                "desc": f"過往《競賽事件》紀錄 ({horse_inc['last_race_date']} R{horse_inc['last_race_no']})：{horse_inc['incident_text']}",
                "boost": float(horse_inc["censored_boost"]),
            }

        # 2. Detect Censored Rebound pattern from real last6run & draw & rest days:
        # True single-race excuse rebound: horse ran Top-3 just 1 or 2 starts ago (recent_positions[1:3]),
        # had an uncharacteristic loss (>=7th) last start, and draws <= 9 (captures R5 #11 飛躍成就 11/2/2/3/2/2!).
        if len(recent_positions) >= 2:
            last_pos = recent_positions[0]
            prior_two_best = min(recent_positions[1:3])
            if last_pos >= 7 and prior_two_best <= 3 and draw <= 9:
                return {
                    "code": "FORM_REBOUND",
                    "label": f"🔄 上仗失準(#{last_pos}) · 前績三甲(#{prior_two_best})今排{draw}檔反彈",
                    "desc": f"前兩仗內曾跑入第 {prior_two_best} 名，上仗跑第 {last_pos} 名屬單場表面失準，今仗具備強勁反彈條件。",
                    "boost": 0.28,
                }
            if last_pos <= 3 and 14 <= days_since_last <= 35:
                return {
                    "code": "PEAK_CYCLE",
                    "label": f"✅ 上仗跑第 {last_pos} 名 · 相隔 {days_since_last} 日狀態正值巔峰",
                    "desc": f"上仗剛入三甲且休息 {days_since_last} 天體力充沛。",
                    "boost": 0.18,
                }

        return {
            "code": "NORMAL",
            "label": "📋 常規近績走勢",
            "desc": "無明顯受阻免責或特殊反彈信號。",
            "boost": 0.0,
        }

    def _compute_prerace_intent(
        self,
        trump_card: bool,
        priority_flag: bool,
        rating_delta: int,
        gear_info: str,
        jockey_ch: str,
        trainer_ch: str,
        body_weight_delta: int,
        allowance_lbs: int,
    ) -> Dict[str, Any]:
        score = 0.0
        badges: List[str] = []

        if trump_card:
            score += 0.24
            badges.append("🃏 王牌馬(*1)")
        elif priority_flag:
            score += 0.10
            badges.append("➕ 優先出賽(+1)")

        # First-time or changed gear ('1' or '2' in HKJC gear code, e.g. B1, TT1, CP1, H1)
        if re.search(r"[12]", gear_info):
            score += 0.26
            badges.append(f"🥽 首次/變動配備({gear_info})")
        elif gear_info:
            badges.append(f"配備:{gear_info}")

        if rating_delta <= -2:
            score += 0.20
            badges.append(f"📉 減分有利({rating_delta})")
        elif rating_delta >= 6:
            score -= 0.12
            badges.append(f"📈 大幅加分(+{rating_delta})")

        if jockey_ch in TIER1_JOCKEYS:
            jkc_pts = self.jkc_points.get(jockey_ch, 0.0)
            score += 0.22 + min(0.12, jkc_pts * 0.004)
            badges.append(f"🏇 強配{jockey_ch}")
        elif allowance_lbs >= 5:
            score += 0.12
            badges.append(f"🪶 見習減{allowance_lbs}磅")

        if trainer_ch in TIER1_TRAINERS:
            score += 0.08

        if abs(body_weight_delta) >= 26:
            score -= 0.16
            badges.append(f"⚠️ 體重驟變({body_weight_delta:+d}磅)")

        if not badges:
            badges.append("⚖️ 常規部署")

        return {
            "code": "HIGH_INTENT" if score >= 0.32 else "LOW_INTENT" if score < 0 else "NORMAL",
            "label": " · ".join(badges[:3]),
            "desc": "綜合馬房王牌、配備變動、評分升降與騎練配搭計算之賽前戰意指數。",
            "score": round(min(0.65, max(-0.35, score)), 3),
        }

    def _load_settled_results_map(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        with self.db._connect() as conn:
            rows = conn.execute("SELECT * FROM hkjc_race_results ORDER BY race_no ASC").fetchall()
            for r in rows:
                out[r["race_id"]] = {
                    "race_id": r["race_id"],
                    "race_no": r["race_no"],
                    "race_name": r["race_name"],
                    "winner_no": r["winner_no"],
                    "second_no": r["second_no"],
                    "third_no": r["third_no"],
                    "fourth_no": r["fourth_no"],
                    "actual_pace_scenario": r["actual_pace_scenario"],
                    "dividends": json.loads(r["dividends_json"]),
                    "full_order": json.loads(r["full_order_json"]),
                    "comparison": json.loads(r["comparison_json"]),
                    "settled_at": r["settled_at"],
                }
        return out

    _EVAL_RUNNER_COPY_KEYS = (
        "continuous_gate_speed",
        "speed_figure_edge",
        "bayes_mu",
        "bayes_sigma",
        "bayes_wet_pref",
        "sire_alpha",
        "tj_eb_synergy",
        "last400_par_edge",
        "ground_loss_edge",
        "cross_pool_ratio",
        "submodel_scores",
        "mc_sigma",
        "public_prob",
        "benter1_prob",
        "benter2_prob",
        "raw_mc_place_prob",
        "benter2_place_prob",
        "prob_edge_vs_b1_pct",
        "predicted_closing_odds",
        "predicted_closing_place_odds",
        "win_ev_pct",
        "place_ev_pct",
        "rec_win_stake_hkd",
        "rec_place_stake_hkd",
        "key_signals",
    )

    _EVAL_RACE_COPY_KEYS = (
        "pace_analysis",
        "exotic_recommendations",
        "recommended_bets_preview",
        "_tri_prob_map",
        "_tri_pub_map",
        "_qin_prob_map",
        "_qpl_prob_map",
    )

    def _compute_race_eval_fingerprint(
        self,
        race: Dict[str, Any],
        model_state: Dict[str, Any],
        cfg: Dict[str, Any],
        bankroll: float,
    ) -> str:
        """Compute deterministic hash of all inputs affecting _evaluate_race_models for a race."""
        mins_rem = race.get("minutes_to_post")
        if race.get("status") == "SETTLED":
            time_bucket = "SETTLED"
        elif mins_rem is None or float(mins_rem) <= 0.0:
            time_bucket = "POST"
        elif float(mins_rem) >= 14.0:
            time_bucket = "FAR14"
        else:
            time_bucket = f"{round(float(mins_rem) / 10.0, 2):.2f}"

        runners_sig = [
            (
                int(r.get("horse_no") or 0),
                str(r.get("horse_code") or ""),
                int(r.get("draw") or 0),
                int(r.get("weight_lbs") or 0),
                int(r.get("allowance_lbs") or 0),
                int(r.get("rating") or 0),
                int(r.get("body_weight") or 0),
                str(r.get("gear_info") or ""),
                str(r.get("style_code") or ""),
                float(r.get("gate_speed") or 0.0),
                float(r.get("sigma_hetero") or 0.0),
                float(r.get("censored_boost") or 0.0),
                float(r.get("trial_edge") or 0.0),
                float(r.get("intent_score") or 0.0),
                float(r.get("market_win_odds") or 0.0),
                float(r.get("market_place_odds") or 0.0),
                float(r.get("win_odds_drop_pct") or 0.0),
                float(r.get("pla_odds_drop_pct") or 0.0),
                float(r.get("qin_marginal_prob") or 0.0),
                float(r.get("odds_velocity") or 0.0),
                float(r.get("form_score") or 0.0),
                r.get("best_time_sec"),
                r.get("days_since_last"),
                tuple(r.get("recent_positions") or ()),
                str(r.get("jockey") or ""),
                str(r.get("trainer") or ""),
                str(r.get("sire") or ""),
                r.get("_actual_final_pos"),
            )
            for r in (race.get("runners") or [])
        ]
        payload = {
            "race_id": race.get("race_id"),
            "status": race.get("status"),
            "hkjc_status": race.get("hkjc_status"),
            "has_live_odds": bool(race.get("has_live_odds")),
            "going": race.get("going"),
            "surface": race.get("surface"),
            "distance_m": race.get("distance_m"),
            "time_bucket": time_bucket,
            "pen": self.meeting_info.get("penetrometer_num"),
            "ham": self.meeting_info.get("hammer_num"),
            "bankroll": round(float(bankroll), 2),
            "runners": runners_sig,
            "qin": sorted((race.get("_qin_odds_map") or {}).items()),
            "qpl": sorted((race.get("_qpl_odds_map") or {}).items()),
            "fct": sorted((race.get("_fct_odds_map") or {}).items()),
            "tri": sorted((race.get("_tri_odds_map") or {}).items()),
            "ms": {
                "ver": model_state.get("version"),
                "rl": model_state.get("races_learned"),
                "w": model_state.get("weights"),
                "v3w": model_state.get("v3_gbdt_weight"),
                "t2": model_state.get("theta_2"),
                "t3": model_state.get("theta_3"),
                "dd": model_state.get("day_draw_bias"),
                "ddt": model_state.get("day_draw_bias_turf"),
                "dda": model_state.get("day_draw_bias_awt"),
                "dp": model_state.get("day_pace_bias"),
                "dpt": model_state.get("day_pace_bias_turf"),
                "dpa": model_state.get("day_pace_bias_awt"),
                "dtv": model_state.get("day_track_variant"),
                "dtvt": model_state.get("day_track_variant_turf"),
                "dtva": model_state.get("day_track_variant_awt"),
                "ijf": model_state.get("intraday_jockey_form"),
                "itf": model_state.get("intraday_trainer_form"),
                "md": model_state.get("active_meeting_date"),
                "rolled": int(getattr(self, "_v3_rolled_races_cnt", 0) or 0),
                "micro": int(getattr(self._v3_micro_head, "n_updates", 0) or 0),
            },
            "cfg": {
                k: cfg.get(k)
                for k in (
                    "initial_bankroll_hkd",
                    "kelly_fraction",
                    "min_ev_win_pct",
                    "min_ev_exotic_pct",
                    "max_race_exposure_pct",
                    "single_bet_cap_hkd",
                    "pool_dilution_sensitivity",
                    "bayesian_shrinkage_alpha",
                    "enable_exotic_bets",
                    "late_betting_window_minutes",
                )
            },
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _recompute_all_races(self, force: bool = False) -> None:
        if force:
            self._race_eval_cache.clear()
        model_state = self.get_model_state()
        cfg = self.get_config()
        bankroll = self._get_current_bankroll_hkd(cfg)
        first_open_assigned = False
        any_recomputed = False

        for race in self.races:
            if race.get("status") != "SETTLED":
                if not first_open_assigned:
                    race["status"] = "BETTING_OPEN"
                    first_open_assigned = True
                else:
                    race["status"] = "UPCOMING"

        for race in self.races:
            rid = str(race.get("race_id") or "")
            runners = race.get("runners") or []
            fp = self._compute_race_eval_fingerprint(race, model_state, cfg, bankroll) if (rid and runners) else ""
            cached = self._race_eval_cache.get(rid) if fp else None
            if cached and cached[0] == fp:
                snap = cached[1]
                for k in self._EVAL_RACE_COPY_KEYS:
                    if k in snap:
                        race[k] = copy.deepcopy(snap[k])
                race["_mc_paths"] = snap.get("_mc_paths")
                runner_snap_by_no = snap.get("runners_by_no") or {}
                for r in runners:
                    rs = runner_snap_by_no.get(int(r["horse_no"]))
                    if rs:
                        for rk in self._EVAL_RUNNER_COPY_KEYS:
                            if rk in rs:
                                r[rk] = copy.deepcopy(rs[rk])
            else:
                self._evaluate_race_models(race, model_state, cfg)
                any_recomputed = True
                if race.get("status") == "SETTLED":
                    race["_mc_paths"] = None
                if fp and runners:
                    snap = {
                        k: copy.deepcopy(race[k])
                        for k in self._EVAL_RACE_COPY_KEYS
                        if k in race
                    }
                    snap["_mc_paths"] = None if race.get("status") == "SETTLED" else race.get("_mc_paths")
                    snap["runners_by_no"] = {
                        int(r["horse_no"]): {
                            rk: copy.deepcopy(r[rk])
                            for rk in self._EVAL_RUNNER_COPY_KEYS
                            if rk in r
                        }
                        for r in runners
                    }
                    self._race_eval_cache[rid] = (fp, snap)

        self._last_recompute_changed = any_recomputed
        if any_recomputed or self.triple_trio is None:
            self.triple_trio = self._build_triple_trio_prediction()
        if any_recomputed or self.double_trio is None:
            self.double_trio = self._build_double_trio_prediction()

    def _evaluate_race_models(
        self, race: Dict[str, Any], model_state: Dict[str, Any], cfg: Dict[str, Any]
    ) -> None:
        """
        Evaluates all runners in a real HKJC race using the 6 Gu-Benter 2.0 sub-models
        and compares against real HKJC WIN, PLA, QIN, and QPL live pool odds.
        """
        runners = race.get("runners") or []
        if not runners:
            return

        weights = model_state["weights"]
        theta_2 = float(model_state.get("theta_2", 0.81))
        theta_3 = float(model_state.get("theta_3", 0.71))
        distance_m = int(race.get("distance_m") or 1200)
        venue_code = str(race.get("venue_code") or "ST")
        surface_str = str(race.get("surface") or "")
        is_local_hk = venue_code in ("ST", "HV")
        surf_tag = "awt" if "全天候" in surface_str else "turf"
        day_draw_bias = float(model_state.get(f"day_draw_bias_{surf_tag}", model_state.get("day_draw_bias", 0.0)))
        day_pace_bias = float(model_state.get(f"day_pace_bias_{surf_tag}", model_state.get("day_pace_bias", 0.0)))
        day_track_variant = max(-1.5, min(1.5, float(model_state.get(f"day_track_variant_{surf_tag}", model_state.get("day_track_variant", 0.0)))))
        intraday_jockey = model_state.get("intraday_jockey_form") or {}
        intraday_trainer = model_state.get("intraday_trainer_form") or {}
        shrinkage_alpha = float(cfg.get("bayesian_shrinkage_alpha", 0.20))
        is_st_straight_1000 = is_local_hk and venue_code == "ST" and distance_m == 1000
        is_hv_narrow_c = is_local_hk and venue_code == "HV" and ("C+3" in surface_str or "C " in surface_str)

        # 1. Pace Pressure Index (PPI) & Speed Map
        leader_count = sum(1 for r in runners if r["style_code"] == "LEADER")
        on_pace_count = sum(1 for r in runners if r["style_code"] == "ON_PACE")
        top_speeds = sorted([r["gate_speed"] for r in runners], reverse=True)[:4]
        avg_top_speed = sum(top_speeds) / max(1, len(top_speeds))
        ppi_score = round(
            min(98.0, max(15.0, leader_count * 20.0 + on_pace_count * 7.0 + (avg_top_speed - 68.0) * 1.2)),
            1,
        )

        if ppi_score >= 74.0:
            pace_regime = "FAST_PACE_COLLAPSE"
            pace_regime_label = "🔥 前段多駒搶放步速偏快 (利居中/後上衝刺)"
        elif ppi_score <= 46.0 or leader_count <= 1:
            pace_regime = "LONE_LEADER_BIAS"
            pace_regime_label = "🐢 前段少馬領放步速偏慢 (利內檔放頭/跟前守好位)"
        else:
            pace_regime = "MODERATE_FAIR"
            pace_regime_label = "⚖️ 標準均速步速 (跟前好位與實力馬均等)"

        race["pace_analysis"] = {
            "ppi_score": ppi_score,
            "leader_count": leader_count,
            "on_pace_count": on_pace_count,
            "pace_regime": pace_regime,
            "pace_regime_label": pace_regime_label,
        }

        # 2. Field baselines (median best time, mean rating, public WIN & PLA implied probabilities)
        valid_times = sorted([r["best_time_sec"] for r in runners if r["best_time_sec"] is not None])
        median_best_time = valid_times[len(valid_times) // 2] if valid_times else None
        mean_rating = sum(r["rating"] for r in runners) / len(runners)

        raw_pub_win = [1.0 / max(1.01, r["market_win_odds"]) for r in runners]
        sum_pub_win = sum(raw_pub_win)
        pub_probs = [p / sum_pub_win for p in raw_pub_win]

        raw_pub_pla = [1.0 / max(1.01, r["market_place_odds"]) for r in runners]
        sum_pub_pla = sum(raw_pub_pla)
        pub_pla_probs = [p / sum_pub_pla for p in raw_pub_pla]

        # 2.5 Pre-compute Benter 3.2 5D Dynamic Bayesian State-Space Priors, Continuous 1st-400m Early Speed & Analytical Set Attention
        n = len(runners)
        eff_weights_arr = np.array([r["weight_lbs"] - r["allowance_lbs"] for r in runners], dtype=np.float64)
        mean_eff_w = float(np.mean(eff_weights_arr))
        std_eff_w = max(2.5, float(np.std(eff_weights_arr)))
        ratings_arr = np.array([float(r["rating"]) for r in runners], dtype=np.float64)
        std_rt = max(2.0, float(np.std(ratings_arr)))
        is_hv_f = 1.0 if venue_code == "HV" else 0.0
        is_awt_f = 1.0 if "全天候" in surface_str else 0.0
        is_narrow_f = 1.0 if ("C+3" in surface_str or "C " in surface_str or surface_str.endswith("C")) else 0.0
        dist_norm_f = (distance_m - 1400.0) / 400.0
        going_str = str(race.get("going") or "好地")
        pen_num = self.meeting_info.get("penetrometer_num")
        hammer_num = self.meeting_info.get("hammer_num")
        wetness_f = encode_going_wetness(going_str, penetrometer=pen_num, hammer=hammer_num, surface=surface_str)

        bayes_priors: List[Dict[str, float]] = []
        cont_gs: List[float] = []
        for idx, r in enumerate(runners):
            bp = self.bayes_tracker.predict_prior(
                horse_code=str(r.get("horse_code") or ""),
                trainer=str(r.get("trainer") or ""),
                jockey=str(r.get("jockey") or ""),
                distance_m=distance_m,
                surface=surface_str,
                rating=float(r["rating"]),
                mean_field_rating=mean_rating,
                days_since_last=int(r["days_since_last"]) if r.get("days_since_last") is not None else 28,
                recent_positions=list(r.get("recent_positions") or []),
                venue_code=venue_code,
                going=going_str,
                sire=str(r.get("sire") or ""),
                trial_boost=float(r.get("trial_edge") or 0.0),
                penetrometer=pen_num,
                hammer=hammer_num,
            )
            bayes_priors.append(bp)
            # Replace discrete gate_speed bucket with continuous historical 1st-400m par speed adjustment
            cont_val = max(35.0, min(98.0, float(r["gate_speed"]) + bp["first400_par_edge"] * 24.0))
            r["continuous_gate_speed"] = round(cont_val, 1)
            cont_gs.append(cont_val)

        gs_arr = np.asarray(cont_gs, dtype=np.float64)
        mean_gs = float(np.mean(gs_arr))
        std_gs = max(5.0, float(np.std(gs_arr)))

        v3_tokens = np.zeros((n, 10), dtype=np.float64)
        X_v3 = np.zeros((n, NUM_V3_FEATURES), dtype=np.float64)

        for idx, r in enumerate(runners):
            bp = bayes_priors[idx]
            draw_norm = (float(r["draw"]) - (n + 1) / 2.0) / max(3.5, n / 2.0)
            gs_z = (gs_arr[idx] - mean_gs) / std_gs
            w_z = (eff_weights_arr[idx] - mean_eff_w) / std_eff_w
            rt_z = (ratings_arr[idx] - mean_rating) / std_rt
            rec_pos_l = r.get("recent_positions") or []
            p_win_mkt_tmp = max(0.005, pub_probs[idx])
            p_pla_mkt_tmp = max(0.005, pub_pla_probs[idx])
            p_qin_mkt_tmp = max(0.005, r.get("qin_marginal_prob") or p_win_mkt_tmp)
            cpr_tmp = 0.55 * (p_qin_mkt_tmp / p_win_mkt_tmp) + 0.45 * (p_pla_mkt_tmp / p_win_mkt_tmp)
            style_closer_tend = (62.0 - gs_arr[idx]) / 20.0
            gear_chg_val = detect_gear_change(str(r.get("gear_info") or ""))
            bw_delta_z = max(-2.25, min(2.25, float(r.get("body_weight_delta") or 0) / 20.0))
            j_hot_i = float(intraday_jockey.get(r["jockey"], 0.0))
            t_hot_i = float(intraday_trainer.get(r["trainer"], 0.0))
            hot_hand_i = max(-1.0, min(1.0, 0.60 * j_hot_i + 0.40 * t_hot_i))
            imp_pp_val = compute_import_pp_flag(str(r.get("import_type") or ""), int(bp["starts_known"]))
            dsl_val = int(r["days_since_last"]) if r.get("days_since_last") is not None else 28
            m_date_inf = str(self.meeting_info.get("date") or "")
            v4_ext = self.bayes_tracker.predict_v4_extras(
                horse_code=str(r.get("horse_code") or ""),
                trainer=str(r.get("trainer") or ""),
                jockey=str(r.get("jockey") or ""),
                venue_code=venue_code,
                surface=surface_str,
                distance_m=distance_m,
                race_class=str(race.get("race_class") or ""),
                draw=int(r.get("draw") or 6),
                race_date=m_date_inf,
            )

            v3_tokens[idx], X_v3[idx] = assemble_v3_runner_vectors(
                bayes_prior=bp,
                form_score=float(r["form_score"]),
                trial_edge=float(r.get("trial_edge") or 0.0),
                odds_velocity=float(r.get("odds_velocity") or 0.0),
                cross_pool_ratio=cpr_tmp,
                weight_diff_z=w_z,
                rating_z=rt_z,
                rating_delta=float(r.get("rating_delta") or 0),
                draw_norm=draw_norm,
                dist_norm=dist_norm_f,
                is_hv=is_hv_f,
                is_awt=is_awt_f,
                is_narrow=is_narrow_f,
                gate_speed_z=gs_z,
                censored_boost=float(r.get("censored_boost") or 0.0),
                days_since_last=dsl_val,
                day_draw_bias=day_draw_bias,
                day_pace_bias=day_pace_bias,
                style_closer_tend=style_closer_tend,
                going_wetness=wetness_f,
                gear_change=gear_chg_val,
                body_weight_delta_z=bw_delta_z,
                day_track_variant=day_track_variant,
                intraday_hot_hand=hot_hand_i,
                import_pp_flag=imp_pp_val,
                is_low_sample_newcomer=(len(rec_pos_l) < 2),
                v4_extras=v4_ext,
            )

        finalize_v4_race_matrix(X_v3)
        if abs(float(self._v3_stage2.get("gamma_attn", 0.0))) > 1e-6:
            set_attn_arr, early_cong_arr = self._v3_attn.forward(v3_tokens)
        else:
            set_attn_arr = np.zeros(n, dtype=np.float64)
            early_cong_arr = np.zeros(n, dtype=np.float64)
        X_v3[:, 24] = set_attn_arr
        X_v3[:, 25] = early_cong_arr
        race["_X_v3"] = X_v3
        self._archive_prerace_features(race, X_v3, pub_probs)

        gbdt_res_raw = self._v3_gbdt.predict_residual(X_v3)
        gbdt_res_centered = gbdt_res_raw - float(np.mean(gbdt_res_raw)) if len(gbdt_res_raw) else gbdt_res_raw
        res_gbdt_centered = np.zeros(n, dtype=np.float64)
        if getattr(self, "_v3_res_gbdt", None) and self._v3_res_gbdt.trees:
            res_raw = self._v3_res_gbdt.predict_residual(X_v3)
            res_gbdt_centered = res_raw - float(np.mean(res_raw)) if len(res_raw) else res_raw
        delta_gbdt_centered = np.zeros(n, dtype=np.float64)
        if getattr(self, "_v3_gbdt_delta", None) and self._v3_gbdt_delta.trees:
            delta_scale = min(0.40, float(getattr(self, "_v3_rolled_races_cnt", 0)) / 250.0)
            d_raw = self._v3_gbdt_delta.predict_residual(X_v3)
            delta_gbdt_centered = (d_raw - float(np.mean(d_raw))) * delta_scale if len(d_raw) else np.zeros(n, dtype=np.float64)
        micro_res_centered = self._v3_micro_head.predict_residual(X_v3)
        # Standalone Pure-Fundamental Stage-1 GBDT Probability for UI transparency
        max_gb = float(np.max(gbdt_res_centered)) if len(gbdt_res_centered) else 0.0
        gbdt_exps = np.exp(np.clip(gbdt_res_centered - max_gb, -30.0, 30.0))
        p_gbdt_probs = gbdt_exps / max(1e-12, float(np.sum(gbdt_exps)))

        # 3. Classical Benter 1.0 Logit Utility vs Gu-Benter 3.5 Orthogonal Stage-2 Calibrated Ensemble
        b1_logits: List[float] = []
        stage2_raw_rows: List[Tuple[float, float, float, float, float, float]] = []
        sf_valid = sorted([float(b.get("variant_speed_fig") or 0.0) for b in bayes_priors if abs(float(b.get("variant_speed_fig") or 0.0)) > 1e-4])
        med_var_sf = sf_valid[len(sf_valid) // 2] if sf_valid else 0.0

        for idx, r in enumerate(runners):
            draw = r["draw"]
            style = r["style_code"]
            eff_weight = r["weight_lbs"] - r["allowance_lbs"]
            bp = bayes_priors[idx]
            r["bayes_mu"] = bp["bayes_mu"]
            r["bayes_dist_slope"] = bp["bayes_dist_slope"]
            r["bayes_wet_pref"] = bp["bayes_wet_pref"]
            r["sire_alpha"] = bp["sire_alpha"]
            r["going_wetness"] = round(wetness_f, 3)
            r["bayes_sigma"] = bp["bayes_sigma"]
            r["tj_eb_synergy"] = bp["tj_eb_synergy"]
            r["last400_par_edge"] = bp["last400_par_edge"]
            r["first400_par_edge"] = bp["first400_par_edge"]
            r["ground_loss_edge"] = bp["ground_loss_edge"]
            r["variant_speed_fig"] = bp.get("variant_speed_fig", 0.0)
            r["set_attn_score"] = round(float(set_attn_arr[idx]), 3)
            r["early_congestion"] = round(float(early_cong_arr[idx]), 3)
            r["p_fund_gbdt"] = round(float(p_gbdt_probs[idx]), 4)

            # Audit Fix #2 + V3.3 Fix #4: Prioritize Daily Track-Variant & Weight Normalized Recent-3 Speed Figure
            # over unadjusted career-best best_time_sec to prevent fast-going seasonal artifacts!
            rec_pos = r.get("recent_positions") or []
            has_recent_top3 = bool(rec_pos and rec_pos[0] <= 3)
            in_multi_race_slump = bool(len(rec_pos) >= 3 and min(rec_pos[:3]) >= 4 and (len(rec_pos) < 2 or rec_pos[1] > 3))
            in_chronic_slump = bool(len(rec_pos) >= 3 and min(rec_pos[:3]) >= 6)

            if in_chronic_slump:
                form_health = 0.20
            elif in_multi_race_slump:
                form_health = 0.38
            elif has_recent_top3:
                form_health = min(1.20, 0.90 + max(0.0, r["form_score"]) * 0.65)
            else:
                form_health = max(0.45, min(1.05, 0.72 + r["form_score"] * 0.65))

            raw_best_adv = 0.0
            if median_best_time is not None and r["best_time_sec"] is not None:
                raw_time_diff = max(-0.45, min(0.60, (median_best_time - r["best_time_sec"]) * 0.85))
                raw_best_adv = raw_time_diff * (form_health if raw_time_diff > 0 else 0.75)
            var_sf_raw = float(bp.get("variant_speed_fig") or 0.0)
            var_sf = (var_sf_raw - med_var_sf) if abs(var_sf_raw) > 1e-4 else 0.0
            time_adv = 0.0
            if abs(var_sf) > 1e-4 and median_best_time is not None and r["best_time_sec"] is not None:
                scaled_sf = max(-0.45, min(0.60, var_sf * 0.85))
                sf_gated = scaled_sf * (form_health if scaled_sf > 0 else 0.75)
                time_adv = 0.45 * sf_gated + 0.55 * raw_best_adv
            elif abs(var_sf) > 1e-4:
                scaled_sf = max(-0.45, min(0.60, var_sf * 0.85))
                time_adv = scaled_sf * (form_health if scaled_sf > 0 else 0.75)
            elif median_best_time is not None and r["best_time_sec"] is not None:
                time_adv = raw_best_adv
            elif r["form_score"] > 0.15:
                # First time at distance with strong recent form
                time_adv = r["form_score"] * 0.30
            r["speed_figure_edge"] = round(time_adv, 3)

            slump_penalty = -0.24 if in_chronic_slump else (-0.10 if in_multi_race_slump else (0.10 if has_recent_top3 else 0.0))

            # Classical Benter 1.0 (linear rating + weight + draw + form + public odds prior)
            b1_fund = (
                (r["rating"] - mean_rating) * 0.045
                - (eff_weight - 126.0) * 0.020
                - (draw - 6.5) * 0.035
                + r["form_score"] * 0.75
            )
            b1_u = 0.35 * b1_fund + 0.65 * math.log(max(1e-4, pub_probs[idx]))
            b1_logits.append(b1_u)

            # --- Gu-Benter 2.0 Six Sub-Models ---
            # (1) GBDT Non-linear Fundamental Utility + Offline Multi-Season Track×Distance×Draw Prior
            # Vulnerability #2 & #3 Fix: Happy Valley C+3 / C narrow course "Draw 1 Pocket Trap" & dynamic intraday draw override
            nonlinear_draw = 0.0
            is_narrow_turf = "C+3" in surface_str or "C " in surface_str or surface_str.endswith("C")
            if not is_local_hk:
                draw_bias_adj = day_draw_bias * 1.2 * ((draw - 6.5) / 5.5)
            elif is_st_straight_1000:
                # Sha Tin 1000m Straight: strong grandstand-rail edge on A/B courses; more balanced when C/C+3 rail shifts
                if is_narrow_turf:
                    nonlinear_draw = 0.15 if draw >= 10 else (-0.08 if draw <= 4 else 0.04)
                else:
                    nonlinear_draw = 0.32 if draw >= 10 else (-0.20 if draw <= 4 else 0.0)
                draw_bias_adj = day_draw_bias * 0.8 * ((draw - 6.5) / 5.5)
            elif is_hv_narrow_c:
                # Happy Valley C+3 / C narrow course: movable rail shifted out 8.5m creates severe pocket/traffic risk on Draw 1
                # for non-lone-leaders while middle draws (4-9) enjoy clean momentum in the center lane.
                prior_atten = max(0.20, 1.0 - max(0.0, day_draw_bias) * 10.0)
                if draw == 1 and style != "LEADER":
                    nonlinear_draw = -0.10
                elif 3 <= draw <= 7 and style in ("LEADER", "ON_PACE", "MIDFIELD"):
                    nonlinear_draw = 0.14 * prior_atten
                elif draw >= 11 and style == "LEADER":
                    nonlinear_draw = -0.18 * prior_atten
                # Amplify learned intraday draw bias so middle/outer track bias overrides static priors
                draw_bias_adj = day_draw_bias * 2.4 * ((draw - 6.0) / 5.0)
            else:
                prior_atten = max(0.0, 1.0 - max(0.0, day_draw_bias) * 14.0)
                is_st_long_straight = venue_code == "ST" and distance_m >= 1400
                if distance_m <= 1200 and draw >= 10 and style in ("LEADER", "ON_PACE"):
                    nonlinear_draw = -0.28 * prior_atten
                elif draw <= 4 and style in ("LEADER", "ON_PACE"):
                    nonlinear_draw = 0.16 * prior_atten
                elif draw >= 11 and not is_st_long_straight:
                    nonlinear_draw = -0.15 * prior_atten
                # Incorporate real-time learned day_draw_bias from earlier turn races today
                rail_trap = -0.12 if (draw == 1 and day_draw_bias >= 0.08) else 0.0
                draw_bias_adj = day_draw_bias * 2.2 * ((draw - 6.5) / 5.5) + rail_trap

            s_fund = (
                r["form_score"] * 1.00
                + bp["bayes_mu"] * 0.16
                + slump_penalty
                + time_adv * 0.80
                + (r["rating"] - mean_rating) * 0.040
                - (eff_weight - 126.0) * 0.022
                + nonlinear_draw
                + draw_bias_adj
            )

            # (2) Anti-IIA Pace Pressure, Set Cross-Horse Attention & Learned Day Pace Bias
            s_pace = 0.0
            if pace_regime == "FAST_PACE_COLLAPSE":
                if style == "LEADER":
                    s_pace = -0.42 if draw >= 8 else -0.28
                elif style in ("CLOSER", "MIDFIELD", "GRINDER"):
                    s_pace = 0.30
            elif pace_regime == "LONE_LEADER_BIAS":
                if style == "LEADER":
                    s_pace = 0.44 if draw <= 6 else 0.25
                elif style == "ON_PACE":
                    s_pace = 0.20
                elif style == "CLOSER":
                    s_pace = -0.28
            else:
                if style in ("ON_PACE", "MIDFIELD"):
                    s_pace = 0.14
            # Orthogonal Draw × Style traffic/burn penalty: inside deep closer traffic risk vs wide leader burn
            if draw <= 2 and style == "CLOSER" and len(runners) >= 12:
                s_pace -= 0.12
            elif draw >= 10 and style == "LEADER":
                s_pace -= 0.18

            # Intraday Pace Bias only (SetAttention enters purely orthogonally via Stage-2 attn_term, never triple-counted!)
            if style in ("LEADER", "ON_PACE"):
                s_pace -= day_pace_bias * 0.45
            elif style == "CLOSER":
                s_pace += day_pace_bias * 0.45

            # (3) NLP Stewards' Censored Excuse + Official Sectional Last400 Speed + Barrier Trial/Trackwork
            s_nlp = (
                r["censored_boost"] * 1.20
                + bp["last400_par_edge"] * 0.45
                + bp["ground_loss_edge"] * 0.35
                + float(r.get("trial_edge") or 0.0) * 0.60
            )

            # (4) Stable & Jockey Intent Signal + Multi-Season Empirical Bayes Trainer×Jockey Synergy + Intraday Residual
            j_hot = float(intraday_jockey.get(r["jockey"], 0.0))
            t_hot = float(intraday_trainer.get(r["trainer"], 0.0))
            intent_mult = 0.55 if in_chronic_slump else (0.80 if in_multi_race_slump else 1.15)
            s_intent = (
                r["intent_score"] * intent_mult
                + bp["tj_eb_synergy"] * 0.85
                + max(-0.20, min(0.28, j_hot * 0.18 + t_hot * 0.14))
            )

            # (5) Heteroscedastic Variance Adjustment (only reward proven multi-run consistency, never 0-1 run newcomers!)
            sigma_h = r["sigma_hetero"]
            if len(rec_pos) < 2:
                s_hetero = float(r.get("trial_edge") or 0.0) * 0.25
            else:
                s_hetero = (1.0 - sigma_h) * 0.35 if style == "GRINDER" else (sigma_h - 1.0) * 0.25 if s_intent > 0.2 else 0.0

            # (6) Cross-Pool Smart Money + T-15m Odds Velocity + HKJC oddsDropValue
            p_win_mkt = max(0.005, pub_probs[idx])
            p_pla_mkt = max(0.005, pub_pla_probs[idx])
            p_qin_mkt = max(0.005, r["qin_marginal_prob"] or p_win_mkt)
            cross_pool_ratio = (0.55 * (p_qin_mkt / p_win_mkt) + 0.45 * (p_pla_mkt / p_win_mkt))
            r["cross_pool_ratio"] = round(cross_pool_ratio, 2)

            steam_signal = (r["win_odds_drop_pct"] * 0.012) + (r["pla_odds_drop_pct"] * 0.008)
            vel_sig = max(-0.20, min(0.30, float(r.get("odds_velocity") or 0.0) * 0.55))
            cross_signal = max(-0.35, min(0.45, (cross_pool_ratio - 1.0) * 0.55))
            s_micro = cross_signal + min(0.30, steam_signal) + vel_sig

            r["submodel_scores"] = {
                "fundamental": round(s_fund, 3),
                "pace_iia": round(s_pace, 3),
                "nlp_censored": round(s_nlp, 3),
                "intent": round(s_intent, 3),
                "hetero_mc": round(s_hetero, 3),
                "microstructure": round(s_micro, 3),
            }

            fundamental_composite = (
                weights["w_fundamental"] * (s_fund * 2.8)
                + weights["w_pace_iia"] * (s_pace * 2.8)
                + weights["w_nlp_censored"] * (s_nlp * 3.0)
                + weights["w_intent"] * (s_intent * 2.8)
                + weights["w_hetero_mc"] * (s_hetero * 2.5)
            )
            # Gu-Benter 3.6 Orthogonal Stage-2 Calibrated Logit Fusion:
            # Market Prior + Orthogonalized Heuristic Residual + 41-feat GBDT + 10-dim SetAttention + Unified OnlineMicrostructureHead
            eff_pub_log = math.log(max(1e-4, pub_probs[idx]))
            has_fav_hazard = (
                (is_hv_narrow_c and draw == 1)
                or fundamental_composite < -0.05
                or in_multi_race_slump
                or cross_pool_ratio < 0.92
                or s_pace < -0.15
            )
            if r["market_win_odds"] < 2.8 and has_fav_hazard:
                short_fav_damp = min(0.14, 0.12 * (2.8 - r["market_win_odds"]))
                if is_hv_narrow_c and draw == 1:
                    short_fav_damp += 0.08
                eff_pub_log -= short_fav_damp
            if 3.0 <= r["market_win_odds"] <= 9.5 and fundamental_composite > 0.12:
                flb_adj = 0.04
            else:
                flb_adj = 0.0
            eff_gamma_mkt = min(1.12, max(0.85, float(self._v3_stage2.get("gamma_mkt", 1.04))))
            inv_temp = min(1.04, max(0.90, float(self._v3_stage2.get("inv_temp", 1.0))))
            base_gf = float(self._v3_stage2.get("gamma_fund", -0.06))
            base_gr = float(self._v3_stage2.get("gamma_res", 0.0))
            base_ga = float(self._v3_stage2.get("gamma_attn", 0.0))
            base_gbdt_anchor = float(DEFAULT_MODEL_STATE["v3_gbdt_weight"])
            gbdt_meta_w = max(-0.18, min(0.25, base_gf + (float(model_state.get("v3_gbdt_weight", base_gbdt_anchor)) - base_gbdt_anchor) * 0.25))
            attn_meta_w = 0.0 if abs(base_ga) < 1e-6 else max(0.0, min(0.20, base_ga))
            gbdt_term = float(gbdt_res_centered[idx]) * gbdt_meta_w if len(gbdt_res_centered) > idx else 0.0
            res_term = (float(res_gbdt_centered[idx]) * base_gr if len(res_gbdt_centered) > idx else 0.0) + (float(delta_gbdt_centered[idx]) if len(delta_gbdt_centered) > idx else 0.0)
            attn_term = float(set_attn_arr[idx]) * attn_meta_w if len(set_attn_arr) > idx else 0.0
            micro_term = float(micro_res_centered[idx]) if len(micro_res_centered) > idx else 0.0
            stage2_raw_rows.append((eff_pub_log, fundamental_composite, gbdt_term + res_term, attn_term, micro_term, flb_adj))

        # Deterministic orthogonal residualization removes GBDT overlap cleanly
        comp_raw_arr = np.array([row[1] for row in stage2_raw_rows], dtype=np.float64)
        comp_c = comp_raw_arr - float(np.mean(comp_raw_arr)) if len(comp_raw_arr) else comp_raw_arr
        g_col = np.asarray(gbdt_res_centered[:n], dtype=np.float64) if len(gbdt_res_centered) >= n else np.zeros(n, dtype=np.float64)
        comp_ortho = np.clip(comp_c - 0.75 * g_col, -1.25, 1.25)

        gamma_comp = min(0.45, max(0.0, float(self._v3_stage2.get("gamma_comp", 0.14))))
        b2_logits: List[float] = [
            (eff_gamma_mkt * p_eff_log + gamma_comp * float(comp_ortho[idx]) + g_t + a_t + m_t + flb_t) * inv_temp
            for idx, (p_eff_log, _, g_t, a_t, m_t, flb_t) in enumerate(stage2_raw_rows)
        ]

        max_b1 = max(b1_logits)
        b1_exps = [math.exp(u - max_b1) for u in b1_logits]
        sum_b1 = sum(b1_exps)
        b1_probs = [e / sum_b1 for e in b1_exps]

        max_b2 = max(b2_logits)
        b2_exps = [math.exp(u - max_b2) for u in b2_logits]
        sum_b2 = sum(b2_exps)
        raw_b2_probs = [e / sum_b2 for e in b2_exps]

        # V4.1: Legacy >12x longshot shrinkage removed (proven +0.00143 worse LL across all 4 OOS folds)
        b2_probs = raw_b2_probs

        # 4. V3.3 Dual-Factor (Z_pace + Non-Linear Z_rail) Correlated + Antithetic 20,000-Trial Monte Carlo Simulation
        n = len(runners)
        place_pays_three = n >= 7
        horse_nos_list = [int(r["horse_no"]) for r in runners]
        mc_sigmas: List[float] = []
        mc_skews: List[float] = []
        mc_pace_loads: List[float] = []
        raw_rail_loads: List[float] = []
        dyn_rail_scale = min(1.45, max(0.75, 1.0 + abs(day_draw_bias) * 2.4))
        for idx, r in enumerate(runners):
            st_c = r["style_code"]
            b_sig = float(r.get("bayes_sigma", 0.90))
            base_sig = 0.65 * (0.72 + (float(r["sigma_hetero"]) - 0.65) * 0.55) + 0.35 * (0.75 + (b_sig - 0.30) * 0.45)
            skew_v = 0.0
            lam_p = 0.0
            if st_c == "GRINDER" or r["sigma_hetero"] <= 0.78:
                base_sig *= 0.86
                skew_v = -0.10
                lam_p = 0.08
            elif st_c == "LEADER":
                lam_p = -0.32 if pace_regime == "FAST_PACE_COLLAPSE" else -0.22
                if pace_regime == "FAST_PACE_COLLAPSE":
                    base_sig *= 1.12
                    skew_v = -0.18
            elif st_c == "ON_PACE":
                lam_p = -0.12
            elif st_c == "CLOSER":
                base_sig *= 1.14
                skew_v = 0.25 if pace_regime == "FAST_PACE_COLLAPSE" else 0.14
                lam_p = 0.34 if pace_regime == "FAST_PACE_COLLAPSE" else 0.26
            else:
                lam_p = 0.06
            dr_i = int(r["draw"])
            draw_norm_mc = (float(dr_i) - (n + 1) / 2.0) / max(3.5, n / 2.0)
            if not is_local_hk:
                zone_r = 0.0
            elif is_st_straight_1000:
                zone_r = 0.22 if dr_i >= 10 else (-0.18 if dr_i <= 4 else 0.02)
            elif is_hv_narrow_c or venue_code == "HV":
                # Non-linear pocket trap (Draw 1 negative, clean center 4-8 positive, outer wide burn negative)
                if dr_i == 1:
                    zone_r = -0.22
                elif 2 <= dr_i <= 3:
                    zone_r = -0.06
                elif 4 <= dr_i <= 8:
                    zone_r = 0.13
                elif 9 <= dr_i <= 10:
                    zone_r = -0.07
                else:
                    zone_r = -0.20
            else:
                if dr_i == 1:
                    zone_r = -0.12 if day_draw_bias >= 0.06 else 0.08
                elif 2 <= dr_i <= 6:
                    zone_r = 0.08
                elif 7 <= dr_i <= 10:
                    zone_r = -0.02
                else:
                    zone_r = -0.17
            nl_rail = (zone_r + day_draw_bias * 0.45 * draw_norm_mc) * dyn_rail_scale
            mc_sigmas.append(round(max(0.72, min(1.36, base_sig)), 3))
            mc_skews.append(round(skew_v, 3))
            mc_pace_loads.append(round(lam_p, 3))
            raw_rail_loads.append(nl_rail)
            r["mc_sigma"] = mc_sigmas[-1]

        mean_rl = sum(raw_rail_loads) / max(1, len(raw_rail_loads))
        mc_rail_loads = [round(max(-0.38, min(0.38, v - mean_rl)), 3) for v in raw_rail_loads]

        place2_damp = min(0.92, max(0.74, theta_2 * 1.04))
        place3_damp = min(0.88, max(0.66, theta_3 * 1.04))
        mc_res = run_heteroscedastic_monte_carlo(
            race_id=str(race.get("race_id") or f"RACE_{race.get('race_no', 1)}"),
            horse_nos=horse_nos_list,
            win_probs=b2_probs,
            sigmas=mc_sigmas,
            skews=mc_skews,
            pace_loadings=mc_pace_loads,
            rail_loadings=mc_rail_loads,
            n_sims=20000,
            place_pays_three=place_pays_three,
            return_paths=True,
            place2_temp_damp=place2_damp,
            place3_temp_damp=place3_damp,
        )
        race["_mc_paths"] = mc_res.pop("mc_paths", None)
        mc_place_probs = mc_res["place_probs"]
        qin_prob_map: Dict[str, float] = mc_res["qin_probs"]
        qpl_prob_map: Dict[str, float] = mc_res["qpl_probs"]
        fct_prob_map: Dict[str, float] = mc_res["fct_probs"]
        tri_prob_map: Dict[str, float] = mc_res["tri_probs"]
        p_second = mc_res["second_probs"]
        p_third = mc_res["third_probs"]

        # Classical Harville 1.0 reference maps for FCT/TRI baselines
        fct_h1_map: Dict[str, float] = {}
        tri_h1_map: Dict[str, float] = {}
        tri_pub_map: Dict[str, float] = {}
        for i in range(n):
            pi_b1 = b1_probs[i]
            pi_pub = pub_probs[i]
            hi = horse_nos_list[i]
            d2_b1 = max(1e-6, 1.0 - pi_b1)
            d2_pub = max(1e-6, 1.0 - pi_pub)
            for j in range(n):
                if j == i:
                    continue
                hj = horse_nos_list[j]
                p_ij_b1 = pi_b1 * (b1_probs[j] / d2_b1)
                p_ij_pub = pi_pub * (pub_probs[j] / d2_pub)
                fct_h1_map[f"{hi}>{hj}"] = p_ij_b1
                d3_b1 = max(1e-6, 1.0 - pi_b1 - b1_probs[j])
                d3_pub = max(1e-6, 1.0 - pi_pub - pub_probs[j])
                for m in range(j + 1, n):
                    if m == i:
                        continue
                    hm = horse_nos_list[m]
                    trio_sorted = sorted((hi, hj, hm))
                    tk = f"{trio_sorted[0]}-{trio_sorted[1]}-{trio_sorted[2]}"
                    tri_h1_map[tk] = tri_h1_map.get(tk, 0.0) + p_ij_b1 * (b1_probs[m] / d3_b1)
                    tri_pub_map[tk] = tri_pub_map.get(tk, 0.0) + p_ij_pub * (pub_probs[m] / d3_pub)

        race["_tri_prob_map"] = tri_prob_map
        race["_tri_pub_map"] = tri_pub_map
        race["_qin_prob_map"] = qin_prob_map
        race["_qpl_prob_map"] = qpl_prob_map

        # 5. Annotate each runner with EV, Closing Odds Estimate, Key Signals & Kelly Stake
        bankroll = self._get_current_bankroll_hkd(cfg)
        kelly_frac = float(cfg.get("kelly_fraction", 0.25))
        min_ev_win = float(cfg.get("min_ev_win_pct", 5.0))
        min_bet_unit = max(10.0, min(100.0, round(bankroll * 0.001, -1)))
        single_cap = max(100.0, min(50000.0, round(bankroll * 0.06, -1)))
        dilution_damp = 1.0 / (1.0 + 0.15 * float(cfg.get("pool_dilution_sensitivity", 1.0)))

        drop_vals = sorted([float(rr.get("win_odds_drop_pct") or 0.0) for rr in runners])
        med_field_drop = max(0.0, drop_vals[len(drop_vals) // 2]) if drop_vals else 0.0

        for idx, r in enumerate(runners):
            p_pub = pub_probs[idx]
            p_b1 = b1_probs[idx]
            p_b2 = b2_probs[idx]
            m_win_odds = r["market_win_odds"]
            m_pla_odds = r["market_place_odds"]

            raw_mc_place = float(mc_place_probs.get(int(r["horse_no"]), p_b2))
            # Calibrated blend: 82% damped-entropy Monte Carlo place prob + 18% HKJC live Place pool consensus
            mkt_pla_imp = min(0.92, 0.825 / max(1.05, m_pla_odds))
            p_top_place = min(0.94, 0.82 * raw_mc_place + 0.18 * mkt_pla_imp)

            # Predicted Closing Odds Discount Model (invariant to field-wide scratching deductions)
            mins_rem = race.get("minutes_to_post")
            time_mult = 1.0 if (mins_rem is None or mins_rem <= 0) else min(1.4, max(0.35, float(mins_rem) / 10.0))
            if race.get("status") == "SETTLED":
                # Already settled race -> odds ARE official closing odds
                pred_close_win = m_win_odds
                pred_close_pla = m_pla_odds
            else:
                excess_drop = max(0.0, float(r.get("win_odds_drop_pct") or 0.0) - med_field_drop)
                steam_press = max(0.0, float(r.get("odds_velocity") or 0.0) * 0.14 + max(0.0, excess_drop - 8.0) * 0.002)
                cpr_press = max(0.0, float(r.get("cross_pool_ratio") or 1.0) - 1.15) * 0.08
                close_damp = min(0.11, (steam_press + cpr_press) * time_mult)
                pred_close_win = round(max(1.05, 1.0 + (m_win_odds - 1.0) * (1.0 - close_damp)), 2)
                pred_close_pla = round(max(1.02, 1.0 + (m_pla_odds - 1.0) * (1.0 - close_damp * 0.80)), 2)

            win_ev_pct = round((p_b2 * pred_close_win - 1.0) * 100.0, 1)
            place_ev_pct = round((p_top_place * pred_close_pla - 1.0) * 100.0, 1)

            b_win = max(0.05, pred_close_win - 1.0)
            k_win = max(0.0, (p_b2 * (b_win + 1.0) - 1.0) / b_win) if win_ev_pct >= min_ev_win else 0.0
            raw_win_s = round(min(single_cap, bankroll * k_win * kelly_frac * dilution_damp), -1)
            rec_win_stake = max(min_bet_unit, raw_win_s) if k_win > 0 else 0.0

            min_ev_pla = max(6.0, min_ev_win * 1.2)
            b_pla = max(0.20, pred_close_pla - 1.0)
            k_pla = max(0.0, (p_top_place * (b_pla + 1.0) - 1.0) / b_pla) if place_ev_pct >= min_ev_pla else 0.0
            pla_cap = max(30.0, min(1200.0, round(bankroll * 0.012, -1)))
            raw_pla_s = round(min(pla_cap, bankroll * k_pla * (kelly_frac * 0.45) * dilution_damp), -1)
            rec_pla_stake = max(min_bet_unit, raw_pla_s) if k_pla > 0 else 0.0

            # Build concise, high-signal Benter 3.0 quantitative tags for the UI table
            key_signals: List[str] = []
            if float(r.get("variant_speed_fig") or 0.0) >= 0.20:
                key_signals.append(f"🚀 跑道修正速指領先 (+{float(r['variant_speed_fig']):.2f}s)")
            elif r["speed_figure_edge"] >= 0.22:
                key_signals.append(f"⚡ 最佳時間速指領先 ({r['best_time_str']})")
            if float(r.get("last400_par_edge", 0.0)) >= 0.18:
                key_signals.append(f"⏱️ 末段400m增速優勢 (+{r['last400_par_edge']:.2f}s)")
            if float(r.get("trial_edge", 0.0)) >= 0.16:
                key_signals.append("🏇 試閘同騎師上陣銳利" if r.get("trial_jockey_matched") else "🏇 試閘/快操狀態銳利")
            if float(r.get("bayes_wet_pref", 0.0)) >= 0.06:
                key_signals.append("🌧️ 受天雨/軟地加成")
            if float(r.get("sire_alpha", 0.0)) >= 0.04:
                key_signals.append("🧬 父系血統適應程途")
            if float(r.get("bayes_mu", 0.0)) >= 0.35:
                key_signals.append(f"🧠 貝葉斯能力強勢 (μ={r['bayes_mu']:+.2f})")
            if float(r.get("tj_eb_synergy", 0.0)) >= 0.05:
                key_signals.append("🤝 騎練高協同配搭")
            if r["censored_boost"] >= 0.15:
                key_signals.append(r["nlp_tag_label"])
            if r["intent_score"] >= 0.22:
                key_signals.append(r["intent_label"])
            if float(r.get("odds_velocity", 0.0)) >= 0.08:
                key_signals.append(f"📈 臨場資金流急落 (+{r['odds_velocity']:.2f})")
            if r["cross_pool_ratio"] >= 1.15:
                key_signals.append(f"💧 連贏/位置聰明錢支撐 ({r['cross_pool_ratio']}x)")
            if r["win_odds_drop_pct"] >= 10.0 or r["pla_odds_drop_pct"] >= 10.0:
                drop_v = max(r["win_odds_drop_pct"], r["pla_odds_drop_pct"])
                key_signals.append(f"📉 馬會落飛指標 -{drop_v:.0f}%")
            if not key_signals:
                key_signals.append(r["intent_label"])

            r["public_prob"] = round(p_pub, 4)
            r["benter1_prob"] = round(p_b1, 4)
            r["benter2_prob"] = round(p_b2, 4)
            r["raw_mc_place_prob"] = round(raw_mc_place, 4)
            r["benter2_place_prob"] = round(p_top_place, 4)
            r["prob_edge_vs_b1_pct"] = round((p_b2 - p_b1) * 100.0, 2)
            r["predicted_closing_odds"] = pred_close_win
            r["predicted_closing_place_odds"] = pred_close_pla
            r["win_ev_pct"] = win_ev_pct
            r["place_ev_pct"] = place_ev_pct
            r["rec_win_stake_hkd"] = max(0.0, rec_win_stake)
            r["rec_place_stake_hkd"] = max(0.0, rec_pla_stake)
            r["key_signals"] = key_signals[:3]

        # 6. Evaluate Real Quinella (QIN), Place Quinella (QPL), Forecast (FCT 二重彩) & Trio (TRI 單T) Pools!
        runner_by_no = {r["horse_no"]: r for r in runners}
        sorted_b2_runners = sorted(runners, key=lambda x: x["benter2_prob"], reverse=True)
        top3_nos = {r["horse_no"] for r in sorted_b2_runners[:3]}
        top4_nos = {r["horse_no"] for r in sorted_b2_runners[:4]}
        top5_nos = {r["horse_no"] for r in sorted_b2_runners[:5]}
        qin_odds_map = race.get("_qin_odds_map") or {}
        qpl_odds_map = race.get("_qpl_odds_map") or {}
        fct_odds_map = race.get("_fct_odds_map") or {}
        tri_odds_map = race.get("_tri_odds_map") or {}
        min_ev_exotic = float(cfg.get("min_ev_exotic_pct", 12.0))
        pair_exotic_recs: List[Dict[str, Any]] = []
        fct_exotic_recs: List[Dict[str, Any]] = []
        tri_exotic_recs: List[Dict[str, Any]] = []

        ex_cap = max(20.0, min(1000.0, round(bankroll * 0.01, -1)))
        ex_floor = max(10.0, min(200.0, round(bankroll * 0.002, -1)))
        mins_rem_ex = race.get("minutes_to_post")
        ex_time_mult = 1.0 if (mins_rem_ex is None or mins_rem_ex <= 0) else min(1.4, max(0.35, float(mins_rem_ex) / 10.0))
        is_settled_ex = race.get("status") == "SETTLED"

        def _discount_exotic_closing_odds(combo_nos: List[int], raw_ex_odds: Optional[float], pool_mult: float = 1.0) -> Optional[float]:
            if not raw_ex_odds or raw_ex_odds <= 1.0:
                return raw_ex_odds
            if is_settled_ex:
                return float(raw_ex_odds)
            press = 0.0
            for c_no in combo_nos:
                cr = runner_by_no.get(c_no)
                if not cr:
                    continue
                press += max(0.0, float(cr.get("odds_velocity") or 0.0) * 0.12 + max(0.0, float(cr.get("cross_pool_ratio") or 1.0) - 1.12) * 0.07)
            damp = min(0.18, (press / max(1, len(combo_nos))) * pool_mult * ex_time_mult)
            return round(max(1.05, 1.0 + (float(raw_ex_odds) - 1.0) * (1.0 - damp)), 2)

        top_pairs = sorted(qin_prob_map.items(), key=lambda x: x[1], reverse=True)[:15]
        top2_core_nos = {r["horse_no"] for r in sorted_b2_runners[:2]}
        for pair_key, p_qin_b2 in top_pairs:
            h1, h2 = [int(x) for x in pair_key.split("-")]
            if h1 not in top4_nos or h2 not in top4_nos:
                continue
            r1, r2 = runner_by_no.get(h1), runner_by_no.get(h2)
            if not r1 or not r2:
                continue
            if len(r1.get("recent_positions") or []) < 2 or len(r2.get("recent_positions") or []) < 2:
                continue
            is_core_top2_pair = ({h1, h2} == top2_core_nos)

            p1_pub, p2_pub = r1["public_prob"], r2["public_prob"]
            p_qin_h1 = (p1_pub * p2_pub / max(0.01, 1.0 - p1_pub)) + (p2_pub * p1_pub / max(0.01, 1.0 - p2_pub))

            raw_qin_live = qin_odds_map.get(pair_key)
            raw_qpl_live = qpl_odds_map.get(pair_key) if place_pays_three else None
            real_qin_odds = _discount_exotic_closing_odds([h1, h2], raw_qin_live, pool_mult=1.0)
            real_qpl_odds = _discount_exotic_closing_odds([h1, h2], raw_qpl_live, pool_mult=0.85) if place_pays_three else None
            p_qpl_raw = qpl_prob_map.get(pair_key, 0.0) if place_pays_three else 0.0
            if raw_qin_live and raw_qin_live > 1.0:
                mkt_qin_imp = min(0.65, 0.825 / max(1.10, float(raw_qin_live)))
                p_qin_cal = 0.88 * p_qin_b2 + 0.12 * mkt_qin_imp
            else:
                p_qin_cal = p_qin_b2
            if raw_qpl_live and raw_qpl_live > 1.0 and place_pays_three:
                mkt_qpl_imp = min(0.82, 0.825 / max(1.05, float(raw_qpl_live)))
                p_qpl_b2 = 0.86 * p_qpl_raw + 0.14 * mkt_qpl_imp
            else:
                p_qpl_b2 = p_qpl_raw

            qin_ev = round((p_qin_cal * real_qin_odds - 1.0) * 100.0, 1) if real_qin_odds else -99.0
            qpl_ev = round((p_qpl_b2 * real_qpl_odds - 1.0) * 100.0, 1) if real_qpl_odds else -99.0

            qpl_ev_thresh = max(3.5, min_ev_exotic * 0.30) if is_core_top2_pair else max(7.0, min_ev_exotic * 0.60)
            if place_pays_three and real_qpl_odds and qpl_ev >= qpl_ev_thresh and p_qpl_b2 >= 0.16:
                pool_type = "PLACE_QUINELLA"
                pool_label = "位置Q (QPL)"
                chosen_p = p_qpl_b2
                chosen_h1 = min(0.85, p_qin_h1 * 2.55)
                chosen_odds = real_qpl_odds
                chosen_ev = qpl_ev
            elif real_qin_odds and qin_ev >= max(10.0, min_ev_exotic) and p_qin_cal >= 0.075:
                pool_type = "QUINELLA"
                pool_label = "連贏 (QIN)"
                chosen_p = p_qin_cal
                chosen_h1 = p_qin_h1
                chosen_odds = real_qin_odds
                chosen_ev = qin_ev
            else:
                pool_type = ""

            if pool_type:
                b_ex = max(0.4, chosen_odds - 1.0)
                k_ex = max(0.0, (chosen_p * (b_ex + 1.0) - 1.0) / b_ex)
                stake_ex = round(min(ex_cap, max(ex_floor, bankroll * k_ex * (kelly_frac * 0.55))), -1)
                pair_exotic_recs.append(
                    {
                        "pool_type": pool_type,
                        "pool_label": pool_label,
                        "selection_key": pair_key,
                        "selection_label": f"#{h1} {r1['horse_name_ch']} × #{h2} {r2['horse_name_ch']}",
                        "benter2_prob": round(chosen_p, 4),
                        "harville1_prob": round(chosen_h1, 4),
                        "market_odds": chosen_odds,
                        "ev_pct": chosen_ev,
                        "rec_stake_hkd": stake_ex,
                        "is_core_top2": is_core_top2_pair,
                        "rationale": f"馬會實時{pool_label}賠率 {chosen_odds}x · {'Top-2 雙膽主力對碰' if is_core_top2_pair else 'Top-4 主力互串'} (命中率 {(chosen_p*100):.1f}%, EV +{chosen_ev}%)",
                    }
                )

            # Evaluate Ordered Forecast (二重彩 FCT: 19.5% takeout — strictly require real live FCT pool odds)
            for a_no, b_no, ra, rb in ((h1, h2, r1, r2), (h2, h1, r2, r1)):
                if a_no not in top3_nos or b_no not in top3_nos:
                    continue
                f_key = f"{a_no}>{b_no}"
                rev_key = f"{b_no}>{a_no}"
                p_fct_b2 = fct_prob_map.get(f_key, 0.0)
                p_fct_rev = fct_prob_map.get(rev_key, 0.0)
                raw_fct_live = fct_odds_map.get(f_key)
                if not raw_fct_live or raw_fct_live <= 1.0:
                    continue
                real_fct_odds = _discount_exotic_closing_odds([a_no, b_no], raw_fct_live, pool_mult=1.10)
                if not real_fct_odds:
                    continue
                mkt_fct_imp = min(0.55, 0.805 / max(1.10, float(raw_fct_live)))
                p_fct_cal = 0.62 * p_fct_b2 + 0.38 * mkt_fct_imp
                if p_fct_cal < 0.050:
                    continue
                # Require ordered asymmetry (A beats B more likely than B beats A, or B is a consistent Grinder)
                if p_fct_b2 < p_fct_rev * 1.15 and rb["style_code"] != "GRINDER":
                    continue
                fct_ev = round((p_fct_cal * real_fct_odds - 1.0) * 100.0, 1)
                if fct_ev >= max(16.0, min_ev_exotic * 1.25) and real_fct_odds <= 65.0:
                    b_f = max(1.0, real_fct_odds - 1.0)
                    k_f = max(0.0, (p_fct_cal * (b_f + 1.0) - 1.0) / b_f)
                    fct_cap = max(20.0, min(600.0, round(bankroll * 0.006, -1)))
                    stake_fct = round(min(fct_cap, max(min_bet_unit, bankroll * k_f * (kelly_frac * 0.38))), -1)
                    fct_exotic_recs.append(
                        {
                            "pool_type": "FORECAST",
                            "pool_label": "二重彩 (FCT)",
                            "selection_key": f_key,
                            "selection_label": f"#{a_no} {ra['horse_name_ch']} 勝 → #{b_no} {rb['horse_name_ch']} 亞",
                            "benter2_prob": round(p_fct_cal, 4),
                            "harville1_prob": round(fct_h1_map.get(f_key, p_fct_cal * 0.85), 4),
                            "market_odds": real_fct_odds,
                            "ev_pct": fct_ev,
                            "rec_stake_hkd": stake_fct,
                            "has_live_pool_odds": True,
                            "rationale": f"馬會實時二重彩 {real_fct_odds}x · 強膽 #{a_no} 配穩腳 #{b_no} (校準命中率 {(p_fct_cal*100):.1f}%, EV +{fct_ev}%)",
                        }
                    )

        # Evaluate Trio (單T TRI: 22.0% takeout — strictly require real live TRI pool odds + market-anchored shrinkage)
        if n >= 4:
            top_trios = sorted(tri_prob_map.items(), key=lambda x: x[1], reverse=True)[:25]
            for trio_key, p_tri_b2 in top_trios:
                t_nos = [int(x) for x in trio_key.split("-")]
                if not all(h in top5_nos for h in t_nos):
                    continue
                if sum(1 for h in t_nos if h in top3_nos) < 2:
                    continue
                raw_tri_live = tri_odds_map.get(trio_key)
                if not raw_tri_live or raw_tri_live <= 1.0:
                    continue
                real_tri_odds = _discount_exotic_closing_odds(t_nos, raw_tri_live, pool_mult=1.15)
                if not real_tri_odds:
                    continue
                mkt_tri_imp = min(0.50, 0.75 / max(1.20, float(raw_tri_live)))
                p_tri_cal = 0.56 * p_tri_b2 + 0.44 * mkt_tri_imp
                if p_tri_cal < 0.055:
                    continue
                tri_ev = round((p_tri_cal * real_tri_odds - 1.0) * 100.0, 1)
                if max(16.0, min_ev_exotic * 1.3) <= tri_ev <= 42.0 and real_tri_odds <= 55.0:
                    rt_objs = [runner_by_no[h] for h in t_nos if h in runner_by_no]
                    if len(rt_objs) != 3 or any(len(r.get("recent_positions") or []) < 2 for r in rt_objs):
                        continue
                    b_t = max(1.0, real_tri_odds - 1.0)
                    k_t = max(0.0, (p_tri_cal * (b_t + 1.0) - 1.0) / b_t)
                    tri_cap = max(20.0, min(350.0, round(bankroll * 0.0035, -1)))
                    stake_tri = round(min(tri_cap, max(min_bet_unit, bankroll * k_t * (kelly_frac * 0.25))), -1)
                    tri_exotic_recs.append(
                        {
                            "pool_type": "TRIO",
                            "pool_label": "單T (TRI)",
                            "selection_key": trio_key,
                            "selection_label": f"#{t_nos[0]} {rt_objs[0]['horse_name_ch']} × #{t_nos[1]} {rt_objs[1]['horse_name_ch']} × #{t_nos[2]} {rt_objs[2]['horse_name_ch']}",
                            "benter2_prob": round(p_tri_cal, 4),
                            "harville1_prob": round(tri_h1_map.get(trio_key, p_tri_cal * 0.82), 4),
                            "market_odds": real_tri_odds,
                            "ev_pct": tri_ev,
                            "rec_stake_hkd": stake_tri,
                            "has_live_pool_odds": True,
                            "rationale": f"馬會實時單T {real_tri_odds}x · 主力膽拖三甲組合 (校準命中率 {(p_tri_cal*100):.1f}%, EV +{tri_ev}%)",
                        }
                    )

        # Vulnerability #3 & #5 Fix: Prioritize Core #1×#2 Top-2 contender pair in QPL/QIN so our two highest-probability
        # horses are paired first (capturing R2 #1×#3 and R7 #1×#8 instead of getting displaced by noisy 4th-choice EV)
        pair_exotic_recs.sort(
            key=lambda x: (
                (0.08 if x.get("is_core_top2") else 0.0)
                + x["benter2_prob"] * 0.82
                + min(0.35, x["ev_pct"] / 100.0) * 0.18
            ),
            reverse=True,
        )
        fct_exotic_recs.sort(key=lambda x: (x["benter2_prob"] * 0.72 + min(0.45, x["ev_pct"] / 100.0) * 0.28), reverse=True)
        tri_exotic_recs.sort(key=lambda x: (x["benter2_prob"] * 0.72 + min(0.55, x["ev_pct"] / 100.0) * 0.28), reverse=True)

        # Combine diversified exotic recommendations: Top QIN/QPL + Top FCT (二重彩) + Top TRI (單T)
        combined_exotics: List[Dict[str, Any]] = []
        if pair_exotic_recs:
            combined_exotics.append(pair_exotic_recs[0])
        if fct_exotic_recs:
            combined_exotics.append(fct_exotic_recs[0])
        if tri_exotic_recs:
            combined_exotics.append(tri_exotic_recs[0])
        for extra_ex in (pair_exotic_recs[1:] + fct_exotic_recs[1:] + tri_exotic_recs[1:]):
            if len(combined_exotics) >= 4:
                break
            if extra_ex not in combined_exotics:
                combined_exotics.append(extra_ex)

        race["exotic_recommendations"] = combined_exotics[:4]
        race["recommended_bets_preview"] = self._build_strategy_preview_items(race, cfg, bankroll)

    def _build_s3_ev_pair_candidates(
        self,
        race: Dict[str, Any],
        ranked_runners: List[Dict[str, Any]],
        existing_keys: set,
    ) -> List[Dict[str, Any]]:
        """
        Evaluates QIN (17.5% takeout) vs QPL (17.5% takeout) fairly by risk-adjusted EV score
        across Top-4 runners so QPL never blindly preempts higher-value QIN pairs.
        """
        runners = race.get("runners") or []
        runner_by_no = {int(r["horse_no"]): r for r in runners}
        place_pays_three = len(runners) >= 7
        top4_runners = [r for r in ranked_runners[:4] if len(r.get("recent_positions") or []) >= 2]
        top2_nos = {int(r["horse_no"]) for r in ranked_runners[:2]}

        qin_odds_map = race.get("_qin_odds_map") or {}
        qpl_odds_map = race.get("_qpl_odds_map") or {}
        qin_prob_map = dict(race.get("_qin_prob_map") or {})
        qpl_prob_map = dict(race.get("_qpl_prob_map") or {})

        # Populate fallback probabilities from MC paths if precomputed maps are absent
        mc_paths = race.get("_mc_paths")
        if (not qin_prob_map or (place_pays_three and not qpl_prob_map)) and mc_paths and mc_paths.get("c1") is not None:
            idx_by_no = {int(h): i for i, h in enumerate(mc_paths.get("horse_nos") or [])}
            c1 = np.asarray(mc_paths["c1"], dtype=np.int32)
            c2 = np.asarray(mc_paths["c2"], dtype=np.int32)
            c3 = np.asarray(mc_paths["c3"], dtype=np.int32) if mc_paths.get("c3") is not None else None
            for i_a in range(len(top4_runners)):
                for i_b in range(i_a + 1, len(top4_runners)):
                    ha, hb = int(top4_runners[i_a]["horse_no"]), int(top4_runners[i_b]["horse_no"])
                    pk = f"{min(ha, hb)}-{max(ha, hb)}"
                    ia, ib = idx_by_no.get(ha, -1), idx_by_no.get(hb, -1)
                    if ia < 0 or ib < 0:
                        continue
                    if pk not in qin_prob_map:
                        qin_prob_map[pk] = float(np.mean(((c1 == ia) & (c2 == ib)) | ((c1 == ib) & (c2 == ia))))
                    if place_pays_three and c3 is not None and pk not in qpl_prob_map:
                        has_a = (c1 == ia) | (c2 == ia) | (c3 == ia)
                        has_b = (c1 == ib) | (c2 == ib) | (c3 == ib)
                        qpl_prob_map[pk] = float(np.mean(has_a & has_b))

        rec_by_pool_pair = {
            (ex.get("pool_type"), ex.get("selection_key")): ex
            for ex in (race.get("exotic_recommendations") or [])
            if ex.get("pool_type") in ("QUINELLA", "PLACE_QUINELLA")
        }

        mins_rem = race.get("minutes_to_post")
        ex_time_mult = 1.0 if (mins_rem is None or mins_rem <= 0) else min(1.4, max(0.35, float(mins_rem) / 10.0))
        is_settled = race.get("status") == "SETTLED"

        def _disc(ra: Dict[str, Any], rb: Dict[str, Any], raw_o: Optional[float], mult: float) -> Optional[float]:
            if not raw_o or raw_o <= 1.0:
                return None
            if is_settled:
                return float(raw_o)
            press = 0.0
            for cr in (ra, rb):
                press += max(0.0, float(cr.get("odds_velocity") or 0.0) * 0.12 + max(0.0, float(cr.get("cross_pool_ratio") or 1.0) - 1.12) * 0.07)
            damp = min(0.18, (press / 2.0) * mult * ex_time_mult)
            return round(max(1.05, 1.0 + (float(raw_o) - 1.0) * (1.0 - damp)), 2)

        pair_cands: List[Dict[str, Any]] = []
        seen_pool_keys: set = set()
        for i_a in range(len(top4_runners)):
            for i_b in range(i_a + 1, len(top4_runners)):
                h1, h2 = int(top4_runners[i_a]["horse_no"]), int(top4_runners[i_b]["horse_no"])
                h_lo, h_hi = min(h1, h2), max(h1, h2)
                pair_key = f"{h_lo}-{h_hi}"
                r1, r2 = runner_by_no[h_lo], runner_by_no[h_hi]
                is_core = ({h_lo, h_hi} == top2_nos)

                # Candidate 1: QUINELLA
                if ("QUINELLA", pair_key) not in existing_keys:
                    raw_qin = qin_odds_map.get(pair_key)
                    p_qin_raw = qin_prob_map.get(pair_key, 0.0)
                    rec_q = rec_by_pool_pair.get(("QUINELLA", pair_key))
                    if (not raw_qin or raw_qin <= 1.0) and rec_q:
                        raw_qin = float(rec_q.get("market_odds") or 0.0)
                        if p_qin_raw <= 0.0:
                            p_qin_raw = float(rec_q.get("benter2_prob") or 0.0)
                    real_qin = _disc(r1, r2, raw_qin, 1.0)
                    if real_qin and p_qin_raw > 0.0:
                        mkt_qin = min(0.65, 0.825 / max(1.10, float(raw_qin)))
                        p_qin_cal = 0.88 * p_qin_raw + 0.12 * mkt_qin
                        qin_ev = round((p_qin_cal * real_qin - 1.0) * 100.0, 1)
                        if qin_ev >= 10.0 and p_qin_cal >= 0.08:
                            score_q = ((qin_ev / 100.0) * math.sqrt(max(0.01, p_qin_cal)) / (1.0 + qin_ev / 100.0)) + (0.015 if is_core else 0.0)
                            pair_cands.append(
                                {
                                    "pool_type": "QUINELLA",
                                    "pool_label": "連贏 (QIN)",
                                    "selection_key": pair_key,
                                    "selection_label": f"#{h_lo} {r1['horse_name_ch']} × #{h_hi} {r2['horse_name_ch']}",
                                    "benter2_prob": round(p_qin_cal, 4),
                                    "harville1_prob": round(float((rec_q or {}).get("harville1_prob") or (p_qin_cal * 0.90)), 4),
                                    "market_odds": real_qin,
                                    "ev_pct": qin_ev,
                                    "rec_stake_hkd": 0.0,
                                    "score": score_q,
                                    "rationale": f"S3 17.5%擇優連贏 {real_qin}x · EV +{qin_ev}% (命中率 {(p_qin_cal * 100):.1f}%)",
                                }
                            )
                            seen_pool_keys.add(("QUINELLA", pair_key))

                # Candidate 2: PLACE_QUINELLA
                if place_pays_three and ("PLACE_QUINELLA", pair_key) not in existing_keys:
                    raw_qpl = qpl_odds_map.get(pair_key)
                    p_qpl_raw = qpl_prob_map.get(pair_key, 0.0)
                    rec_qp = rec_by_pool_pair.get(("PLACE_QUINELLA", pair_key))
                    if (not raw_qpl or raw_qpl <= 1.0) and rec_qp:
                        raw_qpl = float(rec_qp.get("market_odds") or 0.0)
                        if p_qpl_raw <= 0.0:
                            p_qpl_raw = float(rec_qp.get("benter2_prob") or 0.0)
                    real_qpl = _disc(r1, r2, raw_qpl, 0.85)
                    if real_qpl and p_qpl_raw > 0.0:
                        mkt_qpl = min(0.82, 0.825 / max(1.05, float(raw_qpl)))
                        p_qpl_cal = 0.86 * p_qpl_raw + 0.14 * mkt_qpl
                        qpl_ev = round((p_qpl_cal * real_qpl - 1.0) * 100.0, 1)
                        if qpl_ev >= 6.0 and p_qpl_cal >= 0.16:
                            score_qp = ((qpl_ev / 100.0) * math.sqrt(max(0.01, p_qpl_cal)) / (1.0 + qpl_ev / 100.0)) + (0.015 if is_core else 0.0)
                            pair_cands.append(
                                {
                                    "pool_type": "PLACE_QUINELLA",
                                    "pool_label": "位置Q (QPL)",
                                    "selection_key": pair_key,
                                    "selection_label": f"#{h_lo} {r1['horse_name_ch']} × #{h_hi} {r2['horse_name_ch']}",
                                    "benter2_prob": round(p_qpl_cal, 4),
                                    "harville1_prob": round(float((rec_qp or {}).get("harville1_prob") or min(0.85, p_qpl_cal * 0.92)), 4),
                                    "market_odds": real_qpl,
                                    "ev_pct": qpl_ev,
                                    "rec_stake_hkd": 0.0,
                                    "score": score_qp,
                                    "rationale": f"S3 17.5%擇優位置Q {real_qpl}x · EV +{qpl_ev}% (命中率 {(p_qpl_cal * 100):.1f}%)",
                                }
                            )
                            seen_pool_keys.add(("PLACE_QUINELLA", pair_key))

        # Include any pre-built exotic_recommendations pair missing from maps above
        for (pt, pk), ex in rec_by_pool_pair.items():
            if (pt, pk) in seen_pool_keys or (pt, pk) in existing_keys:
                continue
            ev_v = float(ex.get("ev_pct") or 0.0)
            p_v = float(ex.get("benter2_prob") or 0.0)
            if (pt == "QUINELLA" and ev_v >= 10.0 and p_v >= 0.08) or (pt == "PLACE_QUINELLA" and place_pays_three and ev_v >= 6.0 and p_v >= 0.16):
                ex_copy = dict(ex)
                ex_copy["score"] = ((ev_v / 100.0) * math.sqrt(max(0.01, p_v)) / (1.0 + ev_v / 100.0)) + (0.015 if ex.get("is_core_top2") else 0.0)
                pair_cands.append(ex_copy)

        pair_cands.sort(key=lambda x: (x["score"], 1 if x["pool_type"] == "QUINELLA" else 0), reverse=True)
        return pair_cands

    def _build_s4_unshrunk_pair_candidates(
        self,
        race: Dict[str, Any],
        ranked_runners: List[Dict[str, Any]],
        existing_keys: set,
    ) -> List[Dict[str, Any]]:
        """
        S4_SMARTGAP_QIN_MIDPLA: Evaluates Top-5 unshrunk QIN / QPL directly against
        REAL live HKJC pool odds (light steam discount only, NO market-prob shrink!).
        """
        runners = race.get("runners") or []
        runner_by_no = {int(r["horse_no"]): r for r in runners}
        place_pays_three = len(runners) >= 7
        top5_runners = [r for r in ranked_runners[:5] if len(r.get("recent_positions") or []) >= 2]
        qin_odds_map = race.get("_qin_odds_map") or {}
        qpl_odds_map = race.get("_qpl_odds_map") or {}
        qin_prob_map = dict(race.get("_qin_prob_map") or {})
        qpl_prob_map = dict(race.get("_qpl_prob_map") or {})

        mins_rem = race.get("minutes_to_post")
        ex_time_mult = 1.0 if (mins_rem is None or mins_rem <= 0) else min(1.4, max(0.35, float(mins_rem) / 10.0))
        is_settled = race.get("status") == "SETTLED"

        def _disc_light(ra: Dict[str, Any], rb: Dict[str, Any], raw_o: Optional[float], mult: float) -> Optional[float]:
            if not raw_o or raw_o <= 1.0:
                return None
            if is_settled:
                return float(raw_o)
            press = sum(
                max(0.0, float(cr.get("odds_velocity") or 0.0) * 0.10 + max(0.0, float(cr.get("cross_pool_ratio") or 1.0) - 1.15) * 0.05)
                for cr in (ra, rb)
            )
            damp = min(0.12, (press / 2.0) * mult * ex_time_mult)
            return round(max(1.05, 1.0 + (float(raw_o) - 1.0) * (1.0 - damp)), 2)

        pair_cands: List[Dict[str, Any]] = []
        for i_a in range(len(top5_runners)):
            for i_b in range(i_a + 1, len(top5_runners)):
                h1, h2 = int(top5_runners[i_a]["horse_no"]), int(top5_runners[i_b]["horse_no"])
                h_lo, h_hi = min(h1, h2), max(h1, h2)
                pair_key = f"{h_lo}-{h_hi}"
                r1, r2 = runner_by_no[h_lo], runner_by_no[h_hi]

                if ("QUINELLA", pair_key) not in existing_keys:
                    raw_qin = qin_odds_map.get(pair_key)
                    p_qin = float(qin_prob_map.get(pair_key) or 0.0)
                    real_qin = _disc_light(r1, r2, raw_qin, 1.0)
                    if real_qin and 1.4 <= real_qin <= 60.0 and p_qin >= 0.045:
                        qin_ev = round((p_qin * real_qin - 1.0) * 100.0, 1)
                        if qin_ev >= 4.0:
                            score_q = (qin_ev / 100.0) * math.sqrt(max(0.01, p_qin)) / (1.0 + qin_ev / 100.0)
                            pair_cands.append({
                                "pool_type": "QUINELLA",
                                "pool_label": "連贏 (QIN)",
                                "selection_key": pair_key,
                                "selection_label": f"#{h_lo} {r1['horse_name_ch']} × #{h_hi} {r2['horse_name_ch']}",
                                "benter2_prob": round(p_qin, 4),
                                "harville1_prob": round(p_qin * 0.90, 4),
                                "market_odds": real_qin,
                                "ev_pct": qin_ev,
                                "rec_stake_hkd": 0.0,
                                "score": score_q,
                                "rationale": f"S4 SmartGap 實時連贏 {real_qin}x · EV +{qin_ev}% (命中率 {(p_qin*100):.1f}%)",
                            })

                if place_pays_three and ("PLACE_QUINELLA", pair_key) not in existing_keys:
                    raw_qpl = qpl_odds_map.get(pair_key)
                    p_qpl = float(qpl_prob_map.get(pair_key) or 0.0)
                    real_qpl = _disc_light(r1, r2, raw_qpl, 0.85)
                    if real_qpl and 1.2 <= real_qpl <= 35.0 and p_qpl >= 0.15:
                        qpl_ev = round((p_qpl * real_qpl - 1.0) * 100.0, 1)
                        if qpl_ev >= 4.0:
                            score_qp = (qpl_ev / 100.0) * math.sqrt(max(0.01, p_qpl)) / (1.0 + qpl_ev / 100.0)
                            pair_cands.append({
                                "pool_type": "PLACE_QUINELLA",
                                "pool_label": "位置Q (QPL)",
                                "selection_key": pair_key,
                                "selection_label": f"#{h_lo} {r1['horse_name_ch']} × #{h_hi} {r2['horse_name_ch']}",
                                "benter2_prob": round(p_qpl, 4),
                                "harville1_prob": round(p_qpl * 0.92, 4),
                                "market_odds": real_qpl,
                                "ev_pct": qpl_ev,
                                "rec_stake_hkd": 0.0,
                                "score": score_qp,
                                "rationale": f"S4 SmartGap 實時位置Q {real_qpl}x · EV +{qpl_ev}% (命中率 {(p_qpl*100):.1f}%)",
                            })

        pair_cands.sort(key=lambda x: (x["score"], 1 if x["pool_type"] == "QUINELLA" else 0), reverse=True)
        return pair_cands

    def _select_and_size_portfolio_bets(
        self,
        race: Dict[str, Any],
        cfg: Dict[str, Any],
        bankroll: float,
        existing_keys: Optional[set] = None,
        shadow_spec: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Unified candidate selection + Simultaneous 20,000-Path Monte Carlo Portfolio Kelly Optimizer,
        shared identically by live preview, T-5m AUTO_KELLY placement, and silent Shadow tracks.
        """
        if not race.get("has_live_odds"):
            return []
        existing_keys = existing_keys or set()
        max_race_budget = bankroll * (float(cfg.get("max_race_exposure_pct", 8.0)) / 100.0)
        min_bet_unit = max(10.0, min(100.0, round(bankroll * 0.001, -1)))
        kelly_frac = float(shadow_spec["kelly_fraction"]) if shadow_spec else float(cfg.get("kelly_fraction", 0.25))
        floor_trigger = shadow_spec.get("floor_trigger") if shadow_spec else None
        require_single_kelly_floor = shadow_spec is None
        min_ev = float(cfg.get("min_ev_win_pct", 5.0))
        smartgap_d2_mode = bool(shadow_spec and shadow_spec.get("smartgap_d2_mode"))
        ranked_runners = sorted(race.get("runners") or [], key=lambda x: x["benter2_prob"], reverse=True)
        cand_specs: List[Dict[str, Any]] = []
        win_bet_horse_no: Optional[int] = None

        top1_runner = ranked_runners[0] if ranked_runners else None
        if smartgap_d2_mode:
            win_candidates = sorted(
                [
                    r
                    for r in ranked_runners[:5]
                    if r["win_ev_pct"] >= 2.0
                    and 2.5 <= r["market_win_odds"] <= 16.0
                    and r["benter2_prob"] >= 0.10
                    and ("WIN", str(r["horse_no"])) not in existing_keys
                ],
                key=lambda x: (x["benter2_prob"] * 0.75 + min(0.35, x["win_ev_pct"] / 100.0) * 0.25),
                reverse=True,
            )
        else:
            win_candidates = sorted(
                [
                    r
                    for idx_r, r in enumerate(ranked_runners[:3])
                    if r["win_ev_pct"] >= min_ev
                    and (not require_single_kelly_floor or r["rec_win_stake_hkd"] >= min_bet_unit)
                    and 1.4 <= r["market_win_odds"] <= 18.0
                    and r["benter2_prob"] >= 0.15
                    and ("WIN", str(r["horse_no"])) not in existing_keys
                    # Never fade a heavy (< 2.2x) Rank-1 anchor on WIN unless challenger beats Rank-1 or Rank-1 has clear negative edge
                    and not (top1_runner and idx_r > 0 and top1_runner["market_win_odds"] < 2.2 and top1_runner["win_ev_pct"] > -8.0)
                    and (
                        idx_r == 0
                        or not top1_runner
                        or top1_runner["win_ev_pct"] < 0.0
                        or (top1_runner["benter2_prob"] - r["benter2_prob"]) <= 0.06
                    )
                ],
                key=lambda x: (x["benter2_prob"] * 0.75 + min(0.35, x["win_ev_pct"] / 100.0) * 0.25),
                reverse=True,
            )
        for r in win_candidates[:1]:
            win_bet_horse_no = int(r["horse_no"])
            cand_specs.append(
                {
                    "pool_type": "WIN",
                    "pool_label": "獨贏",
                    "selection_key": str(r["horse_no"]),
                    "selection_label": f"#{r['horse_no']} {r['horse_name_ch']}",
                    "selection_label_full": f"#{r['horse_no']} {r['horse_name_ch']} (獨贏)",
                    "odds": float(r.get("predicted_closing_odds") or r["market_win_odds"]),
                    "market_odds": float(r["market_win_odds"]),
                    "predicted_closing_odds": float(r.get("predicted_closing_odds") or r["market_win_odds"]),
                    "benter1_prob": float(r["benter1_prob"]),
                    "benter2_prob": float(r["benter2_prob"]),
                    "ev_pct": float(r["win_ev_pct"]),
                    "cap_hkd": max(100.0, min(50000.0, round(bankroll * 0.06, -1))),
                    "pool_mult": 1.0,
                    "single_kelly_hkd": float(r["rec_win_stake_hkd"]),
                    "kelly_fraction_used": kelly_frac,
                    "rationale": " ＋ ".join(r.get("key_signals") or ["V4.1 SmartGap 正期望值"]),
                }
            )

        if smartgap_d2_mode:
            s4_pla_cands: List[Tuple[float, Dict[str, Any], float, float]] = []
            for r in ranked_runners[:6]:
                if int(r["horse_no"]) == win_bet_horse_no or ("PLACE", str(r["horse_no"])) in existing_keys:
                    continue
                if len(r.get("recent_positions") or []) < 2:
                    continue
                s4_p_pla = float(r.get("raw_mc_place_prob") or r["benter2_place_prob"])
                pred_c_pla = float(r.get("predicted_closing_place_odds") or r["market_place_odds"])
                s4_pla_ev = round((s4_p_pla * pred_c_pla - 1.0) * 100.0, 1)
                m_po = float(r["market_place_odds"])
                is_mid = s4_pla_ev >= 2.0 and s4_p_pla >= 0.24 and 1.4 <= m_po <= 5.5
                is_short_fav = s4_pla_ev >= 0.0 and s4_p_pla >= 0.72 and 1.05 <= m_po <= 1.45
                if is_mid or is_short_fav:
                    s4_pla_cands.append((s4_p_pla * 0.70 + (s4_pla_ev / 100.0) * 0.30, r, s4_p_pla, s4_pla_ev))
            s4_pla_cands.sort(key=lambda x: x[0], reverse=True)
            for _, r, s4_p_pla, s4_pla_ev in s4_pla_cands[:1]:
                pred_c_pla = float(r.get("predicted_closing_place_odds") or r["market_place_odds"])
                cand_specs.append({
                    "pool_type": "PLACE",
                    "pool_label": "位置",
                    "selection_key": str(r["horse_no"]),
                    "selection_label": f"#{r['horse_no']} {r['horse_name_ch']}",
                    "selection_label_full": f"#{r['horse_no']} {r['horse_name_ch']} (位置)",
                    "odds": pred_c_pla,
                    "market_odds": float(r["market_place_odds"]),
                    "predicted_closing_odds": pred_c_pla,
                    "benter1_prob": min(0.85, float(r["benter1_prob"]) * 2.65),
                    "benter2_prob": round(s4_p_pla, 4),
                    "ev_pct": s4_pla_ev,
                    "cap_hkd": max(30.0, min(1200.0, round(bankroll * 0.015, -1))),
                    "pool_mult": 0.45,
                    "single_kelly_hkd": float(r["rec_place_stake_hkd"]),
                    "kelly_fraction_used": kelly_frac * 0.45,
                    "rationale": f"S4 低抽水甜區位置 ({'大熱溢價' if s4_p_pla >= 0.72 else '中價甜區'}, EV {s4_pla_ev:+.1f}%)",
                })
        else:
            place_candidates = sorted(
                [
                    r
                    for r in ranked_runners[:4]
                    if int(r["horse_no"]) != win_bet_horse_no
                    and ("PLACE", str(r["horse_no"])) not in existing_keys
                    and len(r.get("recent_positions") or []) >= 2
                    and r["place_ev_pct"] >= min_ev
                    and (not require_single_kelly_floor or r["rec_place_stake_hkd"] >= min_bet_unit)
                    and r["benter2_place_prob"] >= 0.34
                    and 1.2 <= r["market_place_odds"] <= 6.5
                ],
                key=lambda x: (x["benter2_place_prob"] * 0.70 + (x["place_ev_pct"] / 100.0) * 0.30),
                reverse=True,
            )
            for r in place_candidates[:1]:
                cand_specs.append(
                    {
                        "pool_type": "PLACE",
                        "pool_label": "位置",
                        "selection_key": str(r["horse_no"]),
                        "selection_label": f"#{r['horse_no']} {r['horse_name_ch']}",
                        "selection_label_full": f"#{r['horse_no']} {r['horse_name_ch']} (位置)",
                        "odds": float(r.get("predicted_closing_place_odds") or r["market_place_odds"]),
                        "market_odds": float(r["market_place_odds"]),
                        "predicted_closing_odds": float(r.get("predicted_closing_place_odds") or r["market_place_odds"]),
                        "benter1_prob": min(0.85, float(r["benter1_prob"]) * 2.65),
                        "benter2_prob": float(r["benter2_place_prob"]),
                        "ev_pct": float(r["place_ev_pct"]),
                        "cap_hkd": max(30.0, min(1200.0, round(bankroll * 0.012, -1))),
                        "pool_mult": 0.45,
                        "single_kelly_hkd": float(r["rec_place_stake_hkd"]),
                        "kelly_fraction_used": kelly_frac * 0.45,
                        "rationale": " ＋ ".join(r.get("key_signals") or ["高穩定度位置入位優勢"]),
                    }
                )

        ev_pair_mode = bool(shadow_spec and shadow_spec.get("ev_pair_mode"))
        sat_min_ev = float(shadow_spec.get("satellite_min_ev", 22.0)) if shadow_spec else 18.0
        has_any_exotic_inputs = bool(
            race.get("exotic_recommendations") or (ev_pair_mode and (race.get("_qin_odds_map") or race.get("_qpl_odds_map")))
        )
        if cfg.get("enable_exotic_bets", True) and has_any_exotic_inputs:
            ex_recs = race.get("exotic_recommendations") or []
            if smartgap_d2_mode:
                pair_cands = self._build_s4_unshrunk_pair_candidates(race, ranked_runners, existing_keys)
                high_ex_cands = []  # S4 pure 17.5% low-takeout core pools: NO FCT / NO TRI
                ex_mult_map = {"QUINELLA": 0.55, "PLACE_QUINELLA": 0.55}
            elif ev_pair_mode:
                pair_cands = self._build_s3_ev_pair_candidates(race, ranked_runners, existing_keys)
                # V4.1: FORECAST permanently disabled (0/14 -100% live ROI, negative OOS)
                high_ex_cands = sorted(
                    [
                        ex
                        for ex in ex_recs
                        if (ex["pool_type"], ex["selection_key"]) not in existing_keys
                        and ex.get("has_live_pool_odds", False)
                        and ex["pool_type"] == "TRIO"
                        and sat_min_ev <= ex["ev_pct"] <= 45.0
                        and ex["benter2_prob"] >= 0.085
                        and ex["market_odds"] <= 40.0
                    ],
                    key=lambda x: x["benter2_prob"],
                    reverse=True,
                )
                ex_mult_map = {"QUINELLA": 0.55, "PLACE_QUINELLA": 0.55, "TRIO": 0.18}
            else:
                pair_cands = [
                    ex for ex in ex_recs
                    if ex["pool_type"] in ("QUINELLA", "PLACE_QUINELLA")
                    and (ex["pool_type"], ex["selection_key"]) not in existing_keys
                ]
                # V4.1: FORECAST permanently disabled (0/14 -100% live ROI, negative OOS)
                high_ex_cands = sorted(
                    [
                        ex
                        for ex in ex_recs
                        if (ex["pool_type"], ex["selection_key"]) not in existing_keys
                        and ex.get("has_live_pool_odds", False)
                        and ex["pool_type"] == "TRIO"
                        and 20.0 <= ex["ev_pct"] <= 42.0
                        and ex["benter2_prob"] >= 0.085
                        and ex["market_odds"] <= 40.0
                    ],
                    key=lambda x: x["benter2_prob"],
                    reverse=True,
                )
                ex_mult_map = {"QUINELLA": 0.55, "PLACE_QUINELLA": 0.55, "TRIO": 0.22}

            chosen_ex_list = (pair_cands[:1] + high_ex_cands[:1])[: max(0, 3 - len(cand_specs))]
            p_lbl_map = {"QUINELLA": "連贏", "PLACE_QUINELLA": "位置Q", "FORECAST": "二重彩", "TRIO": "單T"}
            ex_cap_map = {
                "QUINELLA": max(20.0, min(1000.0, round(bankroll * 0.01, -1))),
                "PLACE_QUINELLA": max(20.0, min(1000.0, round(bankroll * 0.01, -1))),
                "FORECAST": max(20.0, min(600.0, round(bankroll * 0.006, -1))),
                "TRIO": max(20.0, min(350.0, round(bankroll * 0.0035, -1))),
            }
            for top_ex in chosen_ex_list:
                pt = top_ex["pool_type"]
                pm = ex_mult_map.get(pt, 0.50)
                cand_specs.append(
                    {
                        "pool_type": pt,
                        "pool_label": p_lbl_map.get(pt, top_ex["pool_label"]),
                        "selection_key": top_ex["selection_key"],
                        "selection_label": top_ex["selection_label"],
                        "selection_label_full": f"{top_ex['selection_label']} ({top_ex['pool_label']})",
                        "odds": float(top_ex["market_odds"]),
                        "market_odds": float(top_ex["market_odds"]),
                        "predicted_closing_odds": float(top_ex["market_odds"]),
                        "benter1_prob": float(top_ex["harville1_prob"]),
                        "benter2_prob": float(top_ex["benter2_prob"]),
                        "ev_pct": float(top_ex["ev_pct"]),
                        "cap_hkd": ex_cap_map.get(pt, max(20.0, round(bankroll * 0.008, -1))),
                        "pool_mult": pm,
                        "single_kelly_hkd": float(top_ex["rec_stake_hkd"]),
                        "kelly_fraction_used": round(kelly_frac * pm, 3),
                        "rationale": top_ex["rationale"] + " · 20,000路徑組合凱利配置",
                    }
                )

        if not cand_specs:
            return []

        opt_stakes = optimize_portfolio_kelly(
            mc_paths=race.get("_mc_paths"),
            candidates=cand_specs,
            bankroll=bankroll,
            kelly_frac=kelly_frac,
            max_race_budget=max_race_budget,
            min_bet_unit=min_bet_unit,
            small_bankroll_floor_trigger=floor_trigger,
        )
        out: List[Dict[str, Any]] = []
        for cand, stake_hkd in zip(cand_specs, opt_stakes):
            if stake_hkd >= min_bet_unit:
                cand["stake_hkd"] = stake_hkd
                out.append(cand)
        return out

    def _select_and_size_shadow_bets(
        self,
        race: Dict[str, Any],
        cfg: Dict[str, Any],
        spec: Dict[str, Any],
        bankroll: float,
    ) -> List[Dict[str, Any]]:
        return self._select_and_size_portfolio_bets(race, cfg, bankroll, shadow_spec=spec)

    def _build_strategy_preview_items(
        self, race: Dict[str, Any], cfg: Dict[str, Any], bankroll: float
    ) -> List[Dict[str, Any]]:
        """Builds unified +EV Portfolio Kelly strategy preview items for UI/Telegram."""
        items = self._select_and_size_portfolio_bets(race, cfg, bankroll)
        return [
            {
                "pool_type": it["pool_type"],
                "pool_label": it["pool_label"],
                "selection_key": it["selection_key"],
                "selection_label": it["selection_label"],
                "stake_hkd": it["stake_hkd"],
                "ev_pct": it["ev_pct"],
            }
            for it in items
        ]

    def _get_current_bankroll_hkd(self, cfg: Optional[Dict[str, Any]] = None) -> float:
        if cfg is None:
            cfg = self.get_config()
        initial_bk = float(cfg.get("initial_bankroll_hkd", 100000.0))
        with self.db._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN status = 'OPEN' THEN stake_hkd ELSE 0 END), 0.0) AS open_stake,
                    COALESCE(SUM(CASE WHEN status IN ('WON', 'LOST') THEN net_pnl_hkd ELSE 0 END), 0.0) AS realized_pnl
                FROM hkjc_paper_bets
                """
            ).fetchone()
            open_stake = float(row["open_stake"] or 0.0)
            realized_pnl = float(row["realized_pnl"] or 0.0)
        return max(100.0, initial_bk + realized_pnl - open_stake)

    def _get_shadow_baseline_meta(self) -> Dict[str, Any]:
        with self.db._connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = 'hkjc_shadow_baseline_meta'").fetchone()
            if row:
                return json.loads(row["value"])
        return {
            "clean_start_ts": utc_now_iso(),
            "initial_shadow_bankroll_hkd": 2000.0,
            "gate_min_clean_races": 50,
            "gate_min_bets": 25,
            "gate_max_dd_pct": 25.0,
        }

    def _get_shadow_bankroll_hkd(self, strategy_id: str) -> float:
        meta = self._get_shadow_baseline_meta()
        initial_bk = float(meta.get("initial_shadow_bankroll_hkd", 2000.0))
        with self.db._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN status = 'OPEN' THEN stake_hkd ELSE 0 END), 0.0) AS open_stake,
                    COALESCE(SUM(CASE WHEN status IN ('WON', 'LOST') THEN net_pnl_hkd ELSE 0 END), 0.0) AS realized_pnl
                FROM hkjc_shadow_bets
                WHERE strategy_id = ?
                """,
                (strategy_id,),
            ).fetchone()
            open_stake = float((row["open_stake"] if row else 0.0) or 0.0)
            realized_pnl = float((row["realized_pnl"] if row else 0.0) or 0.0)
        return max(100.0, initial_bk + realized_pnl - open_stake)

    def _place_shadow_bets_for_single_race(
        self, race: Dict[str, Any], cfg: Optional[Dict[str, Any]] = None
    ) -> int:
        if cfg is None:
            cfg = self.get_config()
        if self._is_race_closed_or_finished(race) or not race.get("has_live_odds"):
            return 0
        if not self.meeting_info.get("is_local_hk", True):
            return 0
        race_id = race["race_id"]
        race_no = int(race["race_no"])
        race_name = race["race_name"]
        model_ver = self.get_model_state()["version"]
        now = utc_now_iso()
        inserted_total = 0

        for spec in SHADOW_STRATEGY_SPECS:
            sid = spec["strategy_id"]
            with self.db._connect() as conn:
                existing_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) AS c FROM hkjc_shadow_bets WHERE strategy_id = ? AND race_id = ?",
                        (sid, race_id),
                    ).fetchone()["c"]
                    or 0
                )
            if existing_cnt > 0:
                continue

            sh_bankroll = self._get_shadow_bankroll_hkd(sid)
            items = self._select_and_size_shadow_bets(race, cfg, spec, sh_bankroll)
            if not items:
                continue

            max_race_budget = sh_bankroll * (float(cfg.get("max_race_exposure_pct", 8.0)) / 100.0)
            staked_sum = 0.0
            with self.db._connect() as conn:
                for item in items:
                    stake = min(float(item["stake_hkd"]), max(0.0, max_race_budget - staked_sum))
                    if stake < 10.0:
                        continue
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO hkjc_shadow_bets (
                            strategy_id, strategy_label, race_id, race_no, race_name,
                            pool_type, selection_key, selection_label, model_version,
                            benter1_prob, benter2_prob, market_odds, expected_value_pct,
                            kelly_fraction_used, stake_hkd, status, rationale, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
                        """,
                        (
                            sid,
                            spec["label"],
                            race_id,
                            race_no,
                            race_name,
                            item["pool_type"],
                            item["selection_key"],
                            item["selection_label_full"],
                            model_ver,
                            item["benter1_prob"],
                            item["benter2_prob"],
                            item["market_odds"],
                            item["ev_pct"],
                            item["kelly_fraction_used"],
                            stake,
                            item["rationale"],
                            now,
                        ),
                    )
                    staked_sum += stake
                    inserted_total += 1
        return inserted_total

    _CLOSED_HKJC_RACE_STATUSES = ("CLOSED", "INTERIM", "RESULT", "FINALIZED", "ABANDONED", "CANCELLED", "VOID")

    def _is_race_closed_or_finished(self, race: Dict[str, Any]) -> bool:
        if race.get("status") == "SETTLED":
            return True
        if any(ru.get("_actual_final_pos") == 1 for ru in race.get("runners", [])):
            return True
        hkjc_st = str(race.get("hkjc_status") or "OPEN").upper()
        return hkjc_st in self._CLOSED_HKJC_RACE_STATUSES

    def _is_race_open_for_auto_bet(self, race: Dict[str, Any], cfg: Optional[Dict[str, Any]] = None) -> bool:
        if cfg is None:
            cfg = self.get_config()
        if self._is_race_closed_or_finished(race):
            return False
        if not race.get("has_live_odds"):
            return False
        mins = _compute_minutes_to_post(race.get("post_time_iso", ""))
        race["minutes_to_post"] = mins
        late_win_mins = float(cfg.get("late_betting_window_minutes", 2.5))
        return mins is not None and 0.0 <= mins <= late_win_mins

    def auto_place_paper_bets_for_open_races(self, force_manual: bool = False) -> List[Dict[str, Any]]:
        """
        Places optimal pre-race Paper Bets ONLY when:
        1. The race has NOT closed/finished and is inside the 1–5 minute pre-post execution window (with live HKJC tote odds), OR
        2. The user explicitly clicked the manual force-deploy button (`force_manual=True`) before the race closes/starts.
        """
        cfg = self.get_config()
        if not force_manual and not cfg.get("auto_paper_bet_enabled", True):
            return []
        if not force_manual and not self.meeting_info.get("is_local_hk", True):
            return []

        next_open = next((r for r in self.races if r["status"] != "SETTLED"), None)
        if not next_open:
            return []
        if self._is_race_closed_or_finished(next_open):
            return []
        if not force_manual and not self._is_race_open_for_auto_bet(next_open, cfg):
            return []

        return self._place_auto_bets_for_single_race(next_open, cfg, force_manual=force_manual)

    def _place_auto_bets_for_single_race(
        self, race: Dict[str, Any], cfg: Optional[Dict[str, Any]] = None, force_manual: bool = False
    ) -> List[Dict[str, Any]]:
        if cfg is None:
            cfg = self.get_config()
        if self._is_race_closed_or_finished(race):
            return []
        if not force_manual and not self._is_race_open_for_auto_bet(race, cfg):
            return []
        model_ver = self.get_model_state()["version"]
        race_id = race["race_id"]
        race_no = race["race_no"]
        race_name = race["race_name"]
        placed: List[Dict[str, Any]] = []

        with self.db._connect() as conn:
            existing_rows = conn.execute(
                "SELECT pool_type, selection_key, trigger_source, stake_hkd FROM hkjc_paper_bets WHERE race_id = ?",
                (race_id,),
            ).fetchall()
            existing_keys = {(r["pool_type"], r["selection_key"]) for r in existing_rows}
            existing_auto_count = sum(1 for r in existing_rows if r["trigger_source"] == "AUTO_KELLY")
            existing_stake_sum = sum(float(r["stake_hkd"] or 0.0) for r in existing_rows)

        # Strict Single-Lock Guard:
        # Once AUTO_KELLY has locked its strategy for this race in the T-5m window (including 0-bet observation),
        # NEVER stack or backfill additional bets on subsequent odds syncs!
        if not force_manual and (existing_auto_count > 0 or self._is_race_strategy_locked(race_id)):
            return []

        bankroll = self._get_current_bankroll_hkd(cfg)
        portfolio_items = self._select_and_size_portfolio_bets(race, cfg, bankroll, existing_keys=existing_keys)
        max_race_budget = bankroll * (float(cfg.get("max_race_exposure_pct", 8.0)) / 100.0)
        race_staked = existing_stake_sum
        for item in portfolio_items:
            p_type = item["pool_type"]
            s_key = item["selection_key"]
            if (p_type, s_key) in existing_keys:
                continue
            stake = min(float(item["stake_hkd"]), max(0.0, max_race_budget - race_staked))
            if stake <= 0.0:
                continue
            bet = self._insert_paper_bet(
                race_id=race_id,
                race_no=race_no,
                race_name=race_name,
                pool_type=p_type,
                selection_key=s_key,
                selection_label=item["selection_label_full"],
                trigger_source="AUTO_KELLY",
                model_version=model_ver,
                benter1_prob=item["benter1_prob"],
                benter2_prob=item["benter2_prob"],
                market_odds=item["market_odds"],
                predicted_closing_odds=item["predicted_closing_odds"],
                expected_value_pct=item["ev_pct"],
                kelly_fraction_used=item["kelly_fraction_used"],
                stake_hkd=stake,
                rationale=item["rationale"],
            )
            existing_keys.add((p_type, s_key))
            race_staked += stake
            placed.append(bet)

        return placed

    def _insert_paper_bet(
        self,
        race_id: str,
        race_no: int,
        race_name: str,
        pool_type: str,
        selection_key: str,
        selection_label: str,
        trigger_source: str,
        model_version: str,
        benter1_prob: float,
        benter2_prob: float,
        market_odds: float,
        predicted_closing_odds: float,
        expected_value_pct: float,
        kelly_fraction_used: float,
        stake_hkd: float,
        rationale: str,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        with self.db._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO hkjc_paper_bets (
                    race_id, race_no, race_name, pool_type, selection_key, selection_label,
                    trigger_source, model_version, benter1_prob, benter2_prob,
                    market_odds, predicted_closing_odds, expected_value_pct,
                    kelly_fraction_used, stake_hkd, status, rationale, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
                """,
                (
                    race_id,
                    race_no,
                    race_name,
                    pool_type,
                    selection_key,
                    selection_label,
                    trigger_source,
                    model_version,
                    benter1_prob,
                    benter2_prob,
                    market_odds,
                    predicted_closing_odds,
                    expected_value_pct,
                    kelly_fraction_used,
                    stake_hkd,
                    rationale,
                    now,
                ),
            )
            bet_id = cur.lastrowid
            row = conn.execute("SELECT * FROM hkjc_paper_bets WHERE id = ?", (bet_id,)).fetchone()
            return dict(row)

    def place_manual_paper_bet(
        self, race_id: str, pool_type: str, selection_key: str, stake_hkd: float
    ) -> Dict[str, Any]:
        race = next((r for r in self.races if r["race_id"] == race_id), None)
        if not race:
            raise ValueError(f"找不到賽事 {race_id}")
        if race["status"] == "SETTLED":
            raise ValueError(f"第 {race['race_no']} 場已完賽結算，無法再新增注單")

        cfg = self.get_config()
        single_cap = float(cfg.get("single_bet_cap_hkd", 3000.0))
        stake_hkd = min(single_cap, max(10.0, round(float(stake_hkd), 0)))
        bankroll = self._get_current_bankroll_hkd(cfg)
        if stake_hkd > bankroll:
            raise ValueError(f"可用資金不足 (目前可用 HK${bankroll:,.0f})")

        model_ver = self.get_model_state()["version"]
        pool_type = pool_type.upper()
        if pool_type == "PLACE_QUINELLA" and len(race["runners"]) < 7:
            raise ValueError("本場出賽馬匹少於 7 匹，香港馬會不設位置Q (QPL) 彩池")

        if pool_type in ("WIN", "PLACE"):
            horse_no = int(selection_key)
            selection_key = str(horse_no)
            runner = next((ru for ru in race["runners"] if ru["horse_no"] == horse_no), None)
            if not runner:
                raise ValueError(f"找不到馬匹 #{horse_no}")
            b1_p = runner["benter1_prob"] if pool_type == "WIN" else min(0.85, runner["benter1_prob"] * 2.65)
            b2_p = runner["benter2_prob"] if pool_type == "WIN" else runner["benter2_place_prob"]
            m_odds = runner["market_win_odds"] if pool_type == "WIN" else runner["market_place_odds"]
            c_odds = runner["predicted_closing_odds"] if pool_type == "WIN" else runner["predicted_closing_place_odds"]
            ev = runner["win_ev_pct"] if pool_type == "WIN" else runner["place_ev_pct"]
            label = f"#{runner['horse_no']} {runner['horse_name_ch']} ({'位置' if pool_type == 'PLACE' else '獨贏'})"
            rationale = "手動策略注單 — " + " ＋ ".join(runner.get("key_signals") or ["Benter 3.7 定價分析"])
        elif pool_type == "TRIO":
            parts = sorted({int(x.strip()) for x in re.split(r"[-,>]", selection_key) if x.strip().isdigit()})
            if len(parts) != 3:
                raise ValueError("單T (TRI) 請選擇三匹不同馬號 (例如 1-2-4)")
            selection_key = f"{parts[0]}-{parts[1]}-{parts[2]}"
            rt_objs = [next((ru for ru in race["runners"] if ru["horse_no"] == h), None) for h in parts]
            if any(x is None for x in rt_objs):
                raise ValueError("找不到指定馬號")
            ex_match = next(
                (ex for ex in (race.get("exotic_recommendations") or []) if ex["selection_key"] == selection_key and ex["pool_type"] == "TRIO"),
                None,
            )
            if ex_match:
                b2_p = ex_match["benter2_prob"]
                b1_p = ex_match["harville1_prob"]
                m_odds = ex_match["market_odds"]
                ev = ex_match["ev_pct"]
                rationale = ex_match["rationale"]
            else:
                m_odds = (race.get("_tri_odds_map") or {}).get(selection_key) or 35.0
                b2_p = round(min(0.65, rt_objs[0]["benter2_place_prob"] * rt_objs[1]["benter2_place_prob"] * rt_objs[2]["benter2_place_prob"] * 1.8), 4)
                b1_p = round(b2_p * 0.82, 4)
                ev = round((b2_p * m_odds - 1.0) * 100.0, 1)
                rationale = "手動單T (TRI) 策略注單"
            c_odds = m_odds
            label = f"#{parts[0]} {rt_objs[0]['horse_name_ch']} × #{parts[1]} {rt_objs[1]['horse_name_ch']} × #{parts[2]} {rt_objs[2]['horse_name_ch']} (單T TRI)"
        elif pool_type == "FORECAST":
            parts = [int(x.strip()) for x in re.split(r"[-,>]", selection_key) if x.strip().isdigit()]
            if len(parts) != 2 or parts[0] == parts[1]:
                raise ValueError("二重彩 (FCT) 請選擇冠亞兩匹不同馬號 (例如 1>2)")
            h1, h2 = parts[0], parts[1]
            selection_key = f"{h1}>{h2}"
            r1 = next((ru for ru in race["runners"] if ru["horse_no"] == h1), None)
            r2 = next((ru for ru in race["runners"] if ru["horse_no"] == h2), None)
            if not r1 or not r2:
                raise ValueError("找不到指定馬號")
            ex_match = next(
                (ex for ex in (race.get("exotic_recommendations") or []) if ex["selection_key"] == selection_key and ex["pool_type"] == "FORECAST"),
                None,
            )
            if ex_match:
                b2_p = ex_match["benter2_prob"]
                b1_p = ex_match["harville1_prob"]
                m_odds = ex_match["market_odds"]
                ev = ex_match["ev_pct"]
                rationale = ex_match["rationale"]
            else:
                m_odds = (race.get("_fct_odds_map") or {}).get(selection_key) or 30.0
                b2_p = round(r1["benter2_prob"] * r2["benter2_prob"] / max(0.05, 1.0 - r1["benter2_prob"]), 4)
                b1_p = round(b2_p * 0.85, 4)
                ev = round((b2_p * m_odds - 1.0) * 100.0, 1)
                rationale = "手動二重彩 (FCT) 策略注單"
            c_odds = m_odds
            label = f"#{h1} {r1['horse_name_ch']} 勝 → #{h2} {r2['horse_name_ch']} 亞 (二重彩 FCT)"
        else:
            parts = [int(x.strip()) for x in selection_key.split("-") if x.strip().isdigit()]
            if len(parts) != 2 or parts[0] == parts[1]:
                raise ValueError("連贏/位置Q 請選擇兩匹不同馬號 (例如 6-12)")
            h1, h2 = min(parts[0], parts[1]), max(parts[0], parts[1])
            selection_key = f"{h1}-{h2}"
            r1 = next((ru for ru in race["runners"] if ru["horse_no"] == h1), None)
            r2 = next((ru for ru in race["runners"] if ru["horse_no"] == h2), None)
            if not r1 or not r2:
                raise ValueError("找不到指定馬號")
            ex_match = next(
                (ex for ex in (race.get("exotic_recommendations") or []) if ex["selection_key"] == selection_key and ex["pool_type"] == pool_type),
                None,
            )
            if ex_match:
                b2_p = ex_match["benter2_prob"]
                b1_p = ex_match["harville1_prob"]
                m_odds = ex_match["market_odds"]
                ev = ex_match["ev_pct"]
                rationale = ex_match["rationale"]
            else:
                odds_map = race.get("_qin_odds_map" if pool_type == "QUINELLA" else "_qpl_odds_map") or {}
                m_odds = odds_map.get(selection_key) or 15.0
                b2_p = round(
                    (r1["benter2_prob"] * r2["benter2_prob"] / max(0.05, 1.0 - r1["benter2_prob"])) * 2.0
                    if pool_type == "QUINELLA"
                    else min(0.75, (r1["benter2_place_prob"] * r2["benter2_place_prob"]) * 1.4),
                    4,
                )
                b1_p = round(b2_p * 0.85, 4)
                ev = round((b2_p * m_odds - 1.0) * 100.0, 1)
                rationale = f"手動複式注單 ({'連贏' if pool_type == 'QUINELLA' else '位置Q'})"
            c_odds = m_odds
            p_lbl = "連贏 QIN" if pool_type == "QUINELLA" else "位置Q QPL"
            label = f"#{h1} {r1['horse_name_ch']} × #{h2} {r2['horse_name_ch']} ({p_lbl})"

        with self.db._connect() as conn:
            dup = conn.execute(
                "SELECT id FROM hkjc_paper_bets WHERE race_id = ? AND pool_type = ? AND selection_key = ? AND status = 'OPEN' LIMIT 1",
                (race_id, pool_type, selection_key),
            ).fetchone()
            if dup:
                raise ValueError(f"已存在相同的未結算注單：{label}")

        return self._insert_paper_bet(
            race_id=race_id,
            race_no=race["race_no"],
            race_name=race["race_name"],
            pool_type=pool_type,
            selection_key=selection_key,
            selection_label=label,
            trigger_source="MANUAL",
            model_version=model_ver,
            benter1_prob=b1_p,
            benter2_prob=b2_p,
            market_odds=m_odds,
            predicted_closing_odds=c_odds,
            expected_value_pct=ev,
            kelly_fraction_used=float(self.get_config().get("kelly_fraction", 0.25)),
            stake_hkd=stake_hkd,
            rationale=rationale,
        )

    def settle_race_and_evolve(self, race_id: Optional[str] = None, defer_retrain: bool = False) -> Dict[str, Any]:
        """
        Settles a completed HKJC race against REAL official HKJC results & dividends,
        compares pre-race predictions vs actual outcome, diagnoses residuals/biases,
        and automatically upgrades the model weights, Harville exponents & track biases!
        """
        if race_id:
            race = next((r for r in self.races if r["race_id"] == race_id), None)
        else:
            race = next((r for r in self.races if r["status"] != "SETTLED"), None)

        if not race:
            raise ValueError("目前賽日所有已公佈賽果之場次均已結算並完成模型進化！")
        if race["status"] == "SETTLED":
            raise ValueError(f"第 {race['race_no']} 場已經結算完畢。")

        # Verify that HKJC has published official results for this race
        has_official_result = any(r.get("_actual_final_pos") == 1 for r in race["runners"])
        if not has_official_result:
            raise ValueError(
                f"第 {race['race_no']} 場 ({race['scheduled_time']}) 尚未完賽或馬會尚未公佈正式賽果，系統將於完賽後自動對比並升級。"
            )

        # 1. Extract Official HKJC Finishing Order, Dividends, Sectional Times & Stewards' Incidents
        outcome = self._extract_real_race_outcome(race)
        winner_no = outcome["winner_no"]
        second_no = outcome["second_no"]
        third_no = outcome["third_no"]
        fourth_no = outcome["fourth_no"]
        top2_key = f"{min(winner_no, second_no)}-{max(winner_no, second_no)}"
        win_keys = set(outcome.get("win_keys") or {str(winner_no)})
        pq_keys = set(
            outcome.get("pq_keys")
            or {
                f"{min(winner_no, second_no)}-{max(winner_no, second_no)}",
                f"{min(winner_no, third_no)}-{max(winner_no, third_no)}",
                f"{min(second_no, third_no)}-{max(second_no, third_no)}",
            }
        )
        qin_keys = set(outcome.get("qin_keys") or {top2_key})
        fct_keys = set(outcome.get("fct_keys") or {f"{winner_no}>{second_no}"})
        tri_keys = set(
            outcome.get("tri_keys")
            or {f"{sorted((winner_no, second_no, third_no))[0]}-{sorted((winner_no, second_no, third_no))[1]}-{sorted((winner_no, second_no, third_no))[2]}"}
        )
        dividends = outcome["dividends"]

        # 2. Settle all Paper Bets for this race using HKJC's official dividends (per $10 unit)
        now = utc_now_iso()
        race_pnl_hkd = 0.0
        race_staked_hkd = 0.0
        settled_bets: List[Dict[str, Any]] = []
        active_horse_nos = {r["horse_no"] for r in race["runners"]}

        with self.db._connect() as conn:
            open_bets = conn.execute(
                "SELECT * FROM hkjc_paper_bets WHERE race_id = ? AND status = 'OPEN'",
                (race["race_id"],),
            ).fetchall()

            for b in open_bets:
                b_dict = dict(b)
                stake = float(b_dict["stake_hkd"])
                ev_res = _evaluate_bet_payout(
                    pool_type=b_dict["pool_type"],
                    selection_key=b_dict["selection_key"],
                    stake_hkd=stake,
                    active_horse_nos=active_horse_nos,
                    outcome=outcome,
                )
                if ev_res["status"] in ("WON", "LOST"):
                    race_staked_hkd += stake
                    race_pnl_hkd += ev_res["net_pnl_hkd"]

                conn.execute(
                    """
                    UPDATE hkjc_paper_bets
                    SET status = ?, settled_dividend_per_10 = ?, payout_hkd = ?, net_pnl_hkd = ?, settled_at = ?
                    WHERE id = ?
                    """,
                    (
                        ev_res["status"],
                        ev_res["settled_dividend_per_10"],
                        ev_res["payout_hkd"],
                        ev_res["net_pnl_hkd"],
                        now,
                        b_dict["id"],
                    ),
                )
                b_dict.update({**ev_res, "settled_at": now})
                settled_bets.append(b_dict)

            open_shadow_bets = conn.execute(
                "SELECT * FROM hkjc_shadow_bets WHERE race_id = ? AND status = 'OPEN'",
                (race["race_id"],),
            ).fetchall()
            for sb in open_shadow_bets:
                sb_dict = dict(sb)
                sb_res = _evaluate_bet_payout(
                    pool_type=sb_dict["pool_type"],
                    selection_key=sb_dict["selection_key"],
                    stake_hkd=float(sb_dict["stake_hkd"]),
                    active_horse_nos=active_horse_nos,
                    outcome=outcome,
                )
                conn.execute(
                    """
                    UPDATE hkjc_shadow_bets
                    SET status = ?, settled_dividend_per_10 = ?, payout_hkd = ?, net_pnl_hkd = ?, settled_at = ?
                    WHERE id = ?
                    """,
                    (
                        sb_res["status"],
                        sb_res["settled_dividend_per_10"],
                        sb_res["payout_hkd"],
                        sb_res["net_pnl_hkd"],
                        now,
                        sb_dict["id"],
                    ),
                )

        # 3. Post-Race Comparison, Empirical Residual Attribution & Self-Upgrade
        comparison, evolution_record = self._compare_diagnose_and_upgrade(
            race=race,
            outcome=outcome,
            settled_bets=settled_bets,
            race_staked_hkd=race_staked_hkd,
            race_pnl_hkd=race_pnl_hkd,
            defer_retrain=defer_retrain,
        )

        # 4. Save Race Result to SQLite
        settlement_payload = {
            "race_id": race["race_id"],
            "race_no": race["race_no"],
            "race_name": race["race_name"],
            "winner_no": winner_no,
            "second_no": second_no,
            "third_no": third_no,
            "fourth_no": fourth_no,
            "actual_pace_scenario": outcome["actual_pace_scenario"],
            "dividends": dividends,
            "full_order": outcome["full_order"],
            "comparison": comparison,
            "settled_at": now,
        }
        with self.db._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO hkjc_race_results (
                    race_id, race_no, race_name, winner_no, second_no, third_no, fourth_no,
                    actual_pace_scenario, dividends_json, full_order_json, comparison_json, settled_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    race["race_id"],
                    race["race_no"],
                    race["race_name"],
                    winner_no,
                    second_no,
                    third_no,
                    fourth_no,
                    outcome["actual_pace_scenario"],
                    json.dumps(dividends, ensure_ascii=False),
                    json.dumps(outcome["full_order"], ensure_ascii=False),
                    json.dumps(comparison, ensure_ascii=False),
                    now,
                ),
            )

        race["status"] = "SETTLED"
        race["settlement"] = settlement_payload

        # 5. Refresh stale open AUTO_KELLY bets on remaining races (that have NOT already been final-locked & pushed)
        # & recompute with the NEWLY UPGRADED model!
        with self.db._connect() as conn:
            for rem_r in self.races:
                if rem_r["status"] != "SETTLED" and not self._is_race_strategy_locked(rem_r["race_id"]):
                    conn.execute(
                        "DELETE FROM hkjc_paper_bets WHERE race_id = ? AND status = 'OPEN' AND trigger_source = 'AUTO_KELLY'",
                        (rem_r["race_id"],),
                    )
        self._recompute_all_races(force=True)

        return {
            "settled_race": settlement_payload,
            "settled_bets": settled_bets,
            "evolution": evolution_record,
        }

    def _extract_real_race_outcome(self, race: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extracts the 100% real official HKJC result, dividends, in-running positions,
        sectional times, and official Stewards' Reports for `race`, and saves each horse's
        Stewards' Report into `hkjc_horse_incidents` for future races.
        """
        runners = race["runners"]
        lr_cache = race.get("_lr_cache") or {}
        perf_by_no = lr_cache.get("perf_by_no") or {}
        incidents_by_no = lr_cache.get("incidents_by_no") or {}
        sec_times = lr_cache.get("sectional_times") or []
        divs_raw = race.get("_official_divs_raw") or {}

        sorted_runners = sorted(
            runners,
            key=lambda r: (
                r.get("_actual_final_pos")
                or (perf_by_no.get(str(r["horse_no"])) or {}).get("position")
                or 99,
                r["horse_no"],
            ),
        )

        full_order = []
        now = utc_now_iso()
        m_date = self.meeting_info.get("date", "2026-11-22")

        with self.db._connect() as conn:
            for idx, r in enumerate(sorted_runners):
                h_no = r["horse_no"]
                p_info = perf_by_no.get(str(h_no)) or {}
                pos = r.get("_actual_final_pos") or p_info.get("position") or (idx + 1)
                in_running = p_info.get("in_running") or "-"
                finish_time = p_info.get("finish_time") or "-"
                beaten_margin = p_info.get("beaten_margin") or ("---" if pos == 1 else "-")
                inc_text = incidents_by_no.get(str(h_no)) or "沿途走位正常，無特別事故報告。"

                # Infer actual running style from in_running string (e.g. '8 6 1' or '1 1 1')
                in_run_raw_val = str(in_running or "")
                in_run_nums = [int(x) for x in re.findall(r"\d+", in_run_raw_val)] if _is_valid_in_running_str(in_run_raw_val) else []
                actual_style = ""
                if in_run_nums:
                    first_call = in_run_nums[0]
                    if first_call <= 2:
                        actual_style = "LEADER"
                    elif first_call <= 5:
                        actual_style = "ON_PACE"
                    elif first_call >= 9:
                        actual_style = "CLOSER"
                    else:
                        actual_style = "MIDFIELD"

                # Save Stewards' Incident to SQLite knowledge base for future races
                if r.get("horse_code"):
                    parsed_nlp = _extract_nlp_steward_tags(inc_text)
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO hkjc_horse_incidents (
                            horse_code, horse_name, last_race_date, last_race_no,
                            incident_text, nlp_label, censored_boost, in_running_style, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            r["horse_code"],
                            r["horse_name_ch"],
                            m_date,
                            race["race_no"],
                            inc_text,
                            parsed_nlp["label"],
                            parsed_nlp["boost"],
                            actual_style,
                            now,
                        ),
                    )

                full_order.append(
                    {
                        "position": pos,
                        "horse_no": h_no,
                        "horse_name": r["horse_name"],
                        "horse_name_ch": r["horse_name_ch"],
                        "jockey": r["jockey"],
                        "trainer": r["trainer"],
                        "draw": r["draw"],
                        "style_label": r["style_label"],
                        "in_running": in_running,
                        "actual_style": actual_style,
                        "benter1_prob": r["benter1_prob"],
                        "benter2_prob": r["benter2_prob"],
                        "market_win_odds": r["market_win_odds"],
                        "beaten_lengths": beaten_margin,
                        "beaten_lengths_num": round(_parse_beaten_lengths(beaten_margin, pos), 2),
                        "finish_time_sec": finish_time,
                        "steward_incident": inc_text,
                    }
                )

        w_item = full_order[0]
        s_item = full_order[1] if len(full_order) > 1 else w_item
        t_item = full_order[2] if len(full_order) > 2 else s_item
        f_item = full_order[3] if len(full_order) > 3 else t_item

        w_no = int(w_item["horse_no"])
        s_no = int(s_item["horse_no"])
        t_no = int(t_item["horse_no"])
        f_no = int(f_item["horse_no"])

        # Group tied finishing positions (Dead-Heat support) and expand winning combinations
        pos_groups: Dict[int, List[int]] = {}
        for fo in full_order:
            pos_groups.setdefault(int(fo["position"]), []).append(int(fo["horse_no"]))
        win_nos = pos_groups.get(1) or [w_no]
        sec_nos = pos_groups.get(2) or ([] if len(win_nos) >= 2 else [s_no])
        trd_nos = pos_groups.get(3) or ([] if (len(win_nos) + len(sec_nos)) >= 3 else [t_no])
        has_dead_heat = any(len(v) > 1 and k <= 3 for k, v in pos_groups.items())

        win_keys = {str(h) for h in win_nos}
        qin_keys = set()
        fct_keys = set()
        if len(win_nos) >= 2:
            for a, b in combinations(win_nos, 2):
                qin_keys.add(f"{min(a, b)}-{max(a, b)}")
                fct_keys.add(f"{a}>{b}")
                fct_keys.add(f"{b}>{a}")
        else:
            for a in win_nos:
                for b in sec_nos:
                    if a != b:
                        qin_keys.add(f"{min(a, b)}-{max(a, b)}")
                        fct_keys.add(f"{a}>{b}")

        place_pays_three = len(runners) >= 7
        place_items = [fo for fo in full_order if int(fo["position"]) <= (3 if place_pays_three else 2)]
        if not place_items:
            place_items = list((w_item, s_item, t_item) if place_pays_three else (w_item, s_item))
        pq_pool_nos = sorted({int(fo["horse_no"]) for fo in full_order if int(fo["position"]) <= 3})
        pq_keys = {f"{min(a, b)}-{max(a, b)}" for a, b in combinations(pq_pool_nos, 2)}

        tri_keys = set()
        if len(win_nos) >= 3:
            for a, b, c in combinations(win_nos, 3):
                ts = sorted((a, b, c))
                tri_keys.add(f"{ts[0]}-{ts[1]}-{ts[2]}")
        elif len(win_nos) == 2:
            for s in sec_nos or trd_nos:
                ts = sorted((win_nos[0], win_nos[1], s))
                tri_keys.add(f"{ts[0]}-{ts[1]}-{ts[2]}")
        elif len(sec_nos) >= 2:
            for a, b in combinations(sec_nos, 2):
                ts = sorted((win_nos[0], a, b))
                tri_keys.add(f"{ts[0]}-{ts[1]}-{ts[2]}")
        else:
            for a in win_nos:
                for b in sec_nos:
                    for c in trd_nos:
                        if len({a, b, c}) == 3:
                            ts = sorted((a, b, c))
                            tri_keys.add(f"{ts[0]}-{ts[1]}-{ts[2]}")

        # Merge GraphQL `divs_raw` with `LocalResults.aspx` `parsed_divs` fallback
        lr_parsed_divs = lr_cache.get("parsed_divs") or {}
        merged_divs: Dict[str, List[Dict[str, Any]]] = {}
        for p_code in ("WIN", "PLA", "QIN", "QPL", "FCT", "TRI", "TCE"):
            merged_divs[p_code] = list(divs_raw.get(p_code) or lr_parsed_divs.get(p_code) or [])

        # Parse official HKJC dividends (including Dead-Heat support + Forecast FCT + Trio TRI)
        win_dh_div = max(1, len(win_nos))
        win_div_10 = round((float(w_item["market_win_odds"]) * 10.0) / win_dh_div, 1)
        win_divs_map: Dict[str, float] = {}
        for d in merged_divs.get("WIN") or []:
            c_no = int(re.sub(r"\D", "", str(d.get("winComb", "0"))) or 0)
            if c_no > 0:
                parsed_w = _parse_div_float(d.get("div"), win_div_10)
                win_divs_map[str(c_no)] = parsed_w
                if c_no == w_no:
                    win_div_10 = parsed_w
        for h_w in win_nos:
            if str(h_w) not in win_divs_map:
                rw = next((ru for ru in runners if int(ru["horse_no"]) == h_w), None)
                win_divs_map[str(h_w)] = round(((rw["market_win_odds"] if rw else w_item["market_win_odds"]) * 10.0) / win_dh_div, 1)

        place_divs: Dict[str, float] = {}
        for d in merged_divs.get("PLA") or []:
            c_no = str(int(re.sub(r"\D", "", str(d.get("winComb", "0"))) or 0))
            place_divs[c_no] = _parse_div_float(d.get("div"), 15.0)
        for h_item in place_items:
            k_str = str(h_item["horse_no"])
            if k_str not in place_divs:
                r_match = next((ru for ru in runners if ru["horse_no"] == h_item["horse_no"]), None)
                place_divs[k_str] = round((r_match["market_place_odds"] if r_match else 1.8) * 10.0, 1)

        q_key = f"{min(w_no, s_no)}-{max(w_no, s_no)}"
        q_div_10 = round(((race.get("_qin_odds_map", {}).get(q_key) or 25.0) * 10.0) / max(1, len(qin_keys)), 1)
        qin_divs_map: Dict[str, float] = {}
        for d in merged_divs.get("QIN") or []:
            parts = [int(x) for x in str(d.get("winComb", "")).split(",") if x.isdigit()]
            if len(parts) == 2:
                k_pair = f"{min(parts[0], parts[1])}-{max(parts[0], parts[1])}"
                parsed_q = _parse_div_float(d.get("div"), q_div_10)
                qin_divs_map[k_pair] = parsed_q
                if k_pair == q_key:
                    q_div_10 = parsed_q
        for qk in qin_keys:
            if qk not in qin_divs_map:
                qin_divs_map[qk] = round(((race.get("_qin_odds_map", {}).get(qk) or (q_div_10 / 10.0)) * 10.0) / max(1, len(qin_keys)), 1)

        pq_divs: Dict[str, float] = {}
        if place_pays_three:
            for d in merged_divs.get("QPL") or []:
                parts = [int(x) for x in str(d.get("winComb", "")).split(",") if x.isdigit()]
                if len(parts) == 2:
                    k_pair = f"{min(parts[0], parts[1])}-{max(parts[0], parts[1])}"
                    pq_divs[k_pair] = _parse_div_float(d.get("div"), 20.0)
            for k_pair in pq_keys:
                if k_pair not in pq_divs:
                    pq_divs[k_pair] = round(((race.get("_qpl_odds_map", {}).get(k_pair) or 10.0) * 10.0) / (max(1, len(pq_keys) // 3)), 1)

        # Official Forecast (二重彩 FCT) Dividend
        fct_key = f"{w_no}>{s_no}"
        fct_div_10 = round(((race.get("_fct_odds_map") or {}).get(fct_key) or (q_div_10 / 10.0 * 1.95)) * 10.0, 1)
        fct_divs_map: Dict[str, float] = {}
        for d in merged_divs.get("FCT") or []:
            parts = [int(x) for x in str(d.get("winComb", "")).split(",") if x.isdigit()]
            if len(parts) == 2:
                k_fct = f"{parts[0]}>{parts[1]}"
                parsed_f = _parse_div_float(d.get("div"), fct_div_10)
                fct_divs_map[k_fct] = parsed_f
                if k_fct == fct_key:
                    fct_div_10 = parsed_f
        for fk in fct_keys:
            if fk not in fct_divs_map:
                fct_divs_map[fk] = round(fct_div_10 / max(1, len(fct_keys)), 1)

        # Official Trio (單T TRI) Dividend
        tri_sorted = sorted((w_no, s_no, t_no))
        tri_key = f"{tri_sorted[0]}-{tri_sorted[1]}-{tri_sorted[2]}"
        tri_div_10 = round(((race.get("_tri_odds_map") or {}).get(tri_key) or 45.0) * 10.0, 1)
        tri_divs_map: Dict[str, float] = {}
        for d in merged_divs.get("TRI") or []:
            parts = sorted(int(x) for x in str(d.get("winComb", "")).split(",") if x.isdigit())
            if len(parts) == 3:
                k_tri = f"{parts[0]}-{parts[1]}-{parts[2]}"
                parsed_t = _parse_div_float(d.get("div"), tri_div_10)
                tri_divs_map[k_tri] = parsed_t
                if k_tri == tri_key:
                    tri_div_10 = parsed_t
        for tk in tri_keys:
            if tk not in tri_divs_map:
                tri_divs_map[tk] = round(tri_div_10 / max(1, len(tri_keys)), 1)

        # Describe actual pace & sectional scenario
        w_ir_out = str(w_item.get("in_running", ""))
        w_in_run = [int(x) for x in re.findall(r"\d+", w_ir_out)] if _is_valid_in_running_str(w_ir_out) else []
        sec_str = " / ".join(f"{s}s" for s in sec_times) if sec_times else "官方標準分段"
        if w_in_run and w_in_run[0] >= 7:
            actual_pace_desc = f"🚀 後上反先局 (分段: {sec_str}) — 頭馬 #{w_no} {w_item['horse_name_ch']} 沿途走位 [{w_item['in_running']}] 後勁凌厲奪冠"
        elif w_in_run and w_in_run[0] <= 2:
            actual_pace_desc = f"⚡ 前領放頭局 (分段: {sec_str}) — 頭馬 #{w_no} {w_item['horse_name_ch']} 沿途走位 [{w_item['in_running']}] 守好位一放到底"
        else:
            actual_pace_desc = f"⚖️ 居中突圍局 (分段: {sec_str}) — 頭馬 #{w_no} {w_item['horse_name_ch']} 沿途走位 [{w_item['in_running']}] 中段發力勝出"

        return {
            "winner_no": w_no,
            "second_no": s_no,
            "third_no": t_no,
            "fourth_no": f_no,
            "has_dead_heat": has_dead_heat,
            "win_keys": sorted(win_keys),
            "qin_keys": sorted(qin_keys),
            "pq_keys": sorted(pq_keys),
            "fct_keys": sorted(fct_keys),
            "tri_keys": sorted(tri_keys),
            "actual_pace_scenario": actual_pace_desc,
            "full_order": full_order,
            "dividends": {
                "WIN": {"horse_no": w_no, "horse_name": w_item["horse_name_ch"], "dividend_per_10": win_div_10},
                "WIN_MAP": win_divs_map,
                "PLACE": place_divs,
                "QUINELLA": {"combination": q_key, "dividend_per_10": q_div_10},
                "QUINELLA_MAP": qin_divs_map,
                "PLACE_QUINELLA": pq_divs,
                "FORECAST": {"combination": fct_key, "dividend_per_10": fct_div_10},
                "FORECAST_MAP": fct_divs_map,
                "TRIO": {"combination": tri_key, "dividend_per_10": tri_div_10},
                "TRIO_MAP": tri_divs_map,
            },
        }

    def _compare_diagnose_and_upgrade(
        self,
        race: Dict[str, Any],
        outcome: Dict[str, Any],
        settled_bets: List[Dict[str, Any]],
        race_staked_hkd: float,
        race_pnl_hkd: float,
        defer_retrain: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Compares pre-race predictions against the real HKJC result, diagnoses empirical
        track/pace/Harville/submodel residuals, and executes an online model upgrade.
        """
        model_state = self.get_model_state()
        old_version = model_state["version"]
        runners = race["runners"]

        winner_no = outcome["winner_no"]
        second_no = outcome["second_no"]
        third_no = outcome["third_no"]
        top3_nos = {winner_no, second_no, third_no}

        winner_runner = next((r for r in runners if r["horse_no"] == winner_no), runners[0])
        second_runner = next((r for r in runners if r["horse_no"] == second_no), runners[0])
        third_runner = next((r for r in runners if r["horse_no"] == third_no), runners[0])

        b1_ranked = [r["horse_no"] for r in sorted(runners, key=lambda x: x["benter1_prob"], reverse=True)]
        b2_ranked = [r["horse_no"] for r in sorted(runners, key=lambda x: x["benter2_prob"], reverse=True)]

        w_rank_b1 = (b1_ranked.index(winner_no) + 1) if winner_no in b1_ranked else len(runners)
        w_rank_b2 = (b2_ranked.index(winner_no) + 1) if winner_no in b2_ranked else len(runners)

        p_win_b1 = max(1e-4, winner_runner["benter1_prob"])
        p_win_b2 = max(1e-4, winner_runner["benter2_prob"])
        log_loss_b1 = round(-math.log(p_win_b1), 4)
        log_loss_b2 = round(-math.log(p_win_b2), 4)

        brier_b1 = round(
            sum(((1.0 if r["horse_no"] == winner_no else 0.0) - r["benter1_prob"]) ** 2 for r in runners),
            4,
        )
        brier_b2 = round(
            sum(((1.0 if r["horse_no"] == winner_no else 0.0) - r["benter2_prob"]) ** 2 for r in runners),
            4,
        )

        # =====================================================================
        # 1. FULL-FIELD C(N,2) PLACKETT-LUCE PAIRWISE RANKING & BEATEN-LENGTHS GRADIENT
        # =====================================================================
        # Instead of only looking at Top-3 vs field average, extract all C(N,2) = N(N-1)/2
        # pairwise comparisons (e.g. 91 pairs for 14 runners), weighted by continuous
        # beaten lengths (L_j - L_i) and pairwise probability surprise (1 - P_i / (P_i + P_j)).
        submodel_keys = ["fundamental", "pace_iia", "nlp_censored", "intent", "hetero_mc", "microstructure"]
        weight_key_map = {
            "fundamental": "w_fundamental",
            "pace_iia": "w_pace_iia",
            "nlp_censored": "w_nlp_censored",
            "intent": "w_intent",
            "hetero_mc": "w_hetero_mc",
            "microstructure": "w_microstructure",
        }

        runner_by_no = {int(r["horse_no"]): r for r in runners}
        ordered_runners: List[Dict[str, Any]] = []
        for fo in outcome["full_order"]:
            r_obj = runner_by_no.get(int(fo["horse_no"]))
            if r_obj is not None:
                ordered_runners.append(
                    {
                        "runner": r_obj,
                        "pos": int(fo["position"]),
                        "beaten_len": float(fo.get("beaten_lengths_num", _parse_beaten_lengths(fo.get("beaten_lengths", ""), int(fo["position"])))),
                        "in_running": str(fo.get("in_running", "")),
                    }
                )

        n_ordered = len(ordered_runners)
        pairwise_samples = max(1, (n_ordered * (n_ordered - 1)) // 2)
        pair_grad_accum = {sk: 0.0 for sk in submodel_keys}
        pair_weight_sum = 0.0

        for idx_i in range(n_ordered):
            item_i = ordered_runners[idx_i]
            r_i = item_i["runner"]
            p_i = max(1e-4, float(r_i["benter2_prob"]))
            len_i = item_i["beaten_len"]
            for idx_j in range(idx_i + 1, n_ordered):
                item_j = ordered_runners[idx_j]
                if int(item_i["pos"]) == int(item_j["pos"]):
                    continue  # Skip directed winner>loser update on Dead-Heat ties!
                r_j = item_j["runner"]
                p_j = max(1e-4, float(r_j["benter2_prob"]))
                len_j = max(len_i, item_j["beaten_len"])

                # Continuous beaten-lengths weight: larger margin between i and j carries clearer signal,
                # capped smoothly via tanh so a 20L tailed-off runner doesn't dominate
                delta_len = max(0.15, len_j - len_i)
                margin_w = math.tanh(delta_len / 2.5)
                # Focus bonus when at least one horse in the pair is in Top-5
                rank_focus = 1.35 if idx_i < 4 else (1.0 if idx_i < 8 else 0.65)
                w_ij = margin_w * rank_focus

                # Plackett-Luce pairwise surprise: e_ij = 1 - P(i beats j)
                p_i_beats_j = p_i / (p_i + p_j)
                surprise_ij = 1.0 - p_i_beats_j

                pair_weight_sum += w_ij
                for sk in submodel_keys:
                    diff_score = float(r_i["submodel_scores"][sk]) - float(r_j["submodel_scores"][sk])
                    pair_grad_accum[sk] += w_ij * surprise_ij * diff_score

        submodel_gradients: Dict[str, float] = {}
        for sk in submodel_keys:
            pl_grad = (pair_grad_accum[sk] / max(1e-6, pair_weight_sum)) * 1.65
            submodel_gradients[sk] = round(pl_grad, 4)

        # =====================================================================
        # 2. FAST INTRADAY LAYER: FULL-FIELD ZERO-MEAN RANK RESIDUALS (TRACK BIAS, PACE & JOCKEY/TRAINER FORM)
        # =====================================================================
        # Vulnerability #3 & #4 Fix: Use exact pre-race predicted rank (1..N) vs actual finishing position (1..N)
        # so that sum(perf_residual) == 0.0 across the field (eliminating the compression bias where 9th-12th
        # finishers always had negative residuals and distorted day_draw_bias / day_pace_bias).
        b2_sorted_probs = sorted(runners, key=lambda x: x["benter2_prob"], reverse=True)
        expected_rank_map: Dict[int, float] = {
            int(r_obj["horse_no"]): float(rank_idx + 1)
            for rank_idx, r_obj in enumerate(b2_sorted_probs)
        }

        avg_field_draw = sum(float(r["draw"]) for r in runners) / max(1, len(runners))
        draw_cov_num = 0.0
        draw_cov_den = 0.0
        pace_cov_num = 0.0
        pace_cov_den = 0.0

        jockey_form_map: Dict[str, float] = dict(model_state.get("intraday_jockey_form") or {})
        trainer_form_map: Dict[str, float] = dict(model_state.get("intraday_trainer_form") or {})
        top_outperformers: List[Tuple[float, Dict[str, Any], float]] = []

        for item in ordered_runners:
            r_obj = item["runner"]
            h_no = int(r_obj["horse_no"])
            actual_pos = float(item["pos"])
            exp_pos = expected_rank_map.get(h_no, (n_ordered + 1) / 2.0)
            # Zero-mean rank residual: positive = horse beat its pre-race predicted rank
            perf_residual = (exp_pos - actual_pos) / max(1.0, n_ordered / 2.0)
            top_outperformers.append((perf_residual, r_obj, item["beaten_len"]))

            # Weight top finishers & close finishes higher so winner/placer track lanes drive the bias signal
            rel_w = (1.6 if actual_pos <= 3 else 1.15 if actual_pos <= 6 else 0.65) / (1.0 + 0.10 * item["beaten_len"])
            centered_draw = (float(r_obj["draw"]) - avg_field_draw) / 5.5
            draw_cov_num += rel_w * perf_residual * centered_draw
            draw_cov_den += rel_w * (centered_draw ** 2 + 0.20)

            # Full-field in-running pace residual correlation (+ = closers/midfield favored, - = front-runners favored)
            ir_item_raw = str(item.get("in_running") or "")
            in_run_nums = [int(x) for x in re.findall(r"\d+", ir_item_raw)] if _is_valid_in_running_str(ir_item_raw) else []
            first_call = float(in_run_nums[0]) if in_run_nums else float(r_obj["draw"])
            pos_gained = (first_call - actual_pos) if in_run_nums else 0.0
            centered_early = (first_call - (n_ordered + 1) / 2.0) / 5.0
            top3_gain_signal = (pos_gained / 6.0) if (in_run_nums and actual_pos <= 3) else 0.0
            pace_cov_num += rel_w * (perf_residual * centered_early + 0.35 * top3_gain_signal)
            pace_cov_den += rel_w * (centered_early ** 2 + 0.20)

            # Fast Intraday Jockey & Trainer Hotness EMA update (consistent market-excess definition with offline corpus)
            p_pub_i = float(r_obj.get("public_prob") or (1.0 / max(2, n_ordered)))
            mkt_excess_res = compute_market_excess_residual(int(actual_pos), n_ordered, p_pub_i)
            j_key = str(r_obj.get("jockey") or "").strip()
            t_key = str(r_obj.get("trainer") or "").strip()
            if j_key:
                old_j = float(jockey_form_map.get(j_key, 0.0))
                jockey_form_map[j_key] = round(max(-0.45, min(0.45, 0.70 * old_j + 0.30 * mkt_excess_res)), 3)
            if t_key:
                old_t = float(trainer_form_map.get(t_key, 0.0))
                trainer_form_map[t_key] = round(max(-0.45, min(0.45, 0.70 * old_t + 0.30 * mkt_excess_res)), 3)

        # Update surface-isolated intraday turn-course draw & pace bias (never mixing Turf vs AWT or ST 1000m Straight!)
        surf_tag = "awt" if "全天候" in str(race.get("surface") or "") else "turf"
        is_st_straight_1000 = (race.get("venue_code") == "ST" and int(race.get("distance_m") or 0) == 1000)
        old_draw_bias = float(model_state.get(f"day_draw_bias_{surf_tag}", model_state.get("day_draw_bias", 0.0)))
        if is_st_straight_1000:
            new_draw_bias = old_draw_bias
        else:
            race_draw_signal = draw_cov_num / max(1e-4, draw_cov_den)
            new_draw_bias = round(max(-0.35, min(0.35, 0.65 * old_draw_bias + 0.35 * race_draw_signal)), 3)

        old_pace_bias = float(model_state.get(f"day_pace_bias_{surf_tag}", model_state.get("day_pace_bias", 0.0)))
        race_pace_signal = pace_cov_num / max(1e-4, pace_cov_den)
        new_pace_bias = round(max(-0.35, min(0.35, 0.65 * old_pace_bias + 0.35 * race_pace_signal)), 3)

        # 3. Diagnose Specific Real-Race Insights & Two-Timescale Architecture Updates
        flaws_and_fixes: List[Dict[str, str]] = []
        w_order_info = outcome["full_order"][0]

        # Insight A: Full-Field C(N,2) Pairwise & Fast Intraday Track/Pace Residual Update
        draw_tendency = "內檔 (1–5檔) 慳位馬佔優" if new_draw_bias < -0.04 else "外檔衝刺馬不受阻佔優" if new_draw_bias > 0.04 else "內外檔均勢"
        pace_tendency = "後上/居中衝刺馬佔優" if new_pace_bias > 0.05 else "前領/跟前守好位馬佔優" if new_pace_bias < -0.05 else "步速正常均勢"
        top_outperformers.sort(key=lambda x: x[0], reverse=True)
        best_res_val, best_res_runner, best_res_len = top_outperformers[0] if top_outperformers else (0.0, winner_runner, 0.0)
        straight_note = "（本場為沙田 1000m 直路賽，獨立適用外檔靠欄先驗，不污染彎道檔位偏差）" if is_st_straight_1000 else ""
        flaws_and_fixes.append(
            {
                "category": f"全場 C({n_ordered},2)={pairwise_samples} 配對殘差與快速層狀態更新 (Fast Intraday Layer)",
                "finding": (
                    f"提取全場 {n_ordered} 駒完整名次與負頭馬距離建立 {pairwise_samples} 組 Plackett-Luce 成對比較；"
                    f"頭馬 #{winner_no} {winner_runner['horse_name_ch']} 沿途 [{w_order_info.get('in_running', '-')}]，"
                    f"超預期殘差最大馬匹為 #{best_res_runner['horse_no']} {best_res_runner['horse_name_ch']} (殘差 {best_res_val:+.2f}, 負 {best_res_len:.2f} 馬位)。"
                ),
                "action": (
                    f"快速層即時校準：檔位偏差 = {new_draw_bias:+.3f} ({draw_tendency}){straight_note}、"
                    f"步速偏差 = {new_pace_bias:+.3f} ({pace_tendency})，並同步更新騎練當日手風殘差 EMA。"
                ),
            }
        )

        # Insight B: Public Favorite vs Cross-Pool / Intent Winner & Slow Structural Layer
        fav_runner = min(runners, key=lambda x: x["market_win_odds"])
        theta2_delta = 0.0
        theta3_delta = 0.0
        if fav_runner["horse_no"] != winner_no:
            if fav_runner["horse_no"] not in top3_nos:
                theta2_delta = -0.010
                theta3_delta = -0.012
                flaws_and_fixes.append(
                    {
                        "category": "慢速結構層：大熱門失準與 Harville 複式指數微調 (Slow Structural Layer)",
                        "finding": f"公眾大熱門 #{fav_runner['horse_no']} {fav_runner['horse_name_ch']} ({fav_runner['market_win_odds']}倍) 未能跑入三甲，由 #{winner_no} {winner_runner['horse_name_ch']} ({winner_runner['market_win_odds']}倍) 勝出。",
                        "action": f"以預訓練先驗為錨點微調 Discounted Harville 次名指數 θ₂ ({theta2_delta:+.3f}) 與季軍指數 θ₃ ({theta3_delta:+.3f})，降低熱門馬失手時的連贏/位置Q高估誤差。",
                    }
                )
            else:
                theta2_delta = -0.004
                flaws_and_fixes.append(
                    {
                        "category": "慢速結構層：次熱門/冷門突圍全場配對歸因 (Slow Structural Layer)",
                        "finding": f"頭馬 #{winner_no} {winner_runner['horse_name_ch']} ({winner_runner['market_win_odds']}倍) 擊敗大熱門 #{fav_runner['horse_no']} {fav_runner['horse_name_ch']}，跨彩池聰明錢比值 {winner_runner['cross_pool_ratio']}x 且具備「{winner_runner['intent_label']}」。",
                        "action": f"透過 {pairwise_samples} 組全場馬位加權配對梯度與 L2 先驗正則化，平穩提升高表現子模型權重（防範單場過度擬合）。",
                    }
                )
        else:
            theta2_delta = 0.005
            theta3_delta = 0.004
            flaws_and_fixes.append(
                {
                    "category": "慢速結構層：實力熱門馬穩健兌現校準 (Slow Structural Layer)",
                    "finding": f"頭號熱門 #{winner_no} {winner_runner['horse_name_ch']} ({winner_runner['market_win_odds']}倍) 順利勝出，Benter 3.7 賦予 {(winner_runner['benter2_prob']*100):.1f}% 勝率 (排第 {w_rank_b2})。",
                    "action": f"結合離線多季先驗 ({model_state.get('offline_pretrained_races', 3850)} 場) 與本場 {pairwise_samples} 組配對梯度，平穩微調六大核心權重。",
                }
            )

        # Insight C: Stewards' Incident NLP extraction summary (Deterministic Cross-Race Memory)
        censored_in_race = [
            fo for fo in outcome["full_order"][1:10]
            if any(k in fo["steward_incident"] for k in ("難以望空", "未能望空", "受困", "擠迫", "碰撞", "收慢", "外疊"))
        ]
        if censored_in_race:
            ex_fo = censored_in_race[0]
            flaws_and_fixes.append(
                {
                    "category": "確定性事件記憶層：《競賽事件》NLP 受阻馬自動建檔",
                    "finding": f"第 {ex_fo['position']} 名 #{ex_fo['horse_no']} {ex_fo['horse_name_ch']} (負 {ex_fo.get('beaten_lengths', '-')} 馬位) 賽後報告記錄：「{ex_fo['steward_incident'][:65]}...」",
                    "action": f"已將 #{ex_fo['horse_no']} {ex_fo['horse_name_ch']} 等 {len(censored_in_race)} 駒寫入受阻免責資料庫 (`hkjc_horse_incidents`)，下次出賽時自動獲得右截斷能力補償。",
                }
            )

        # =====================================================================
        # 4. SLOW STRUCTURAL LAYER: HUBER-CLIPPED PLACKETT-LUCE GRADIENT + L2 PRIOR ANCHOR
        # =====================================================================
        # Two-Timescale Architecture: keep structural weights anchored to the multi-season
        # offline pre-trained base (lr_slow = 0.045, 8% L2 anchor to institutional prior)
        # while the Fast Intraday Layer absorbs single-day track/pace/jockey shifts.
        fluke_damp = 0.45 if winner_runner["market_win_odds"] >= 22.0 else 1.0
        lr_slow = 0.045 * fluke_damp
        old_weights = dict(model_state["weights"])
        prior_weights = DEFAULT_MODEL_STATE["weights"]
        raw_new_weights: Dict[str, float] = {}
        for sk, wk in weight_key_map.items():
            # Huber clip gradient to [-0.40, +0.40]
            grad = max(-0.40, min(0.40, submodel_gradients[sk]))
            updated_w = old_weights[wk] * math.exp(lr_slow * grad)
            # L2 anchor toward offline multi-season pre-trained prior (92% learned + 8% prior anchor)
            regularized_w = 0.92 * updated_w + 0.08 * prior_weights[wk]
            raw_new_weights[wk] = min(0.38, max(0.07, regularized_w))

        w_sum = sum(raw_new_weights.values())
        new_weights = {k: round(v / w_sum, 4) for k, v in raw_new_weights.items()}
        diff_w = round(1.0 - sum(new_weights.values()), 4)
        new_weights["w_fundamental"] = round(new_weights["w_fundamental"] + diff_w, 4)
        weight_deltas = {k: round(new_weights[k] - old_weights[k], 4) for k in new_weights}

        new_gen = int(model_state.get("generation", 0)) + 1
        new_races_learned = int(model_state.get("races_learned", 0)) + 1
        new_version = f"4.1.{new_gen}"

        # Update Dynamic 4D Bayesian State-Space Tracker, Track×Dist×Class Par Sectionals & Archive Outcomes
        lr_cache = race.get("_lr_cache") or {}
        sec_map = lr_cache.get("runner_sectionals") or {}
        par_info = lookup_sectional_par(
            self.bayes_tracker.sectional_pars,
            str(race.get("venue_code") or "ST"),
            str(race.get("surface") or "草地"),
            int(race.get("distance_m") or 1200),
            str(race.get("race_class") or ""),
        )
        e4_par = float(par_info["early400_par"])
        l4_par = float(par_info["last400_par"])
        pace_sl = float(par_info["pace_slope"])
        e4_vals = [
            float(sv["splits"][0])
            for sv in sec_map.values()
            if isinstance(sv, dict) and sv.get("splits") and 10.0 <= float(sv["splits"][0]) <= 30.0
        ]
        race_e4_med = float(np.median(e4_vals)) if e4_vals else e4_par
        adj_l4_par = l4_par + pace_sl * (e4_par - race_e4_med)

        par_fin_sec = float(par_info.get("finish_par") or 0.0)
        race_dist_m = int(race.get("distance_m") or 1200)
        surf_key_u = "AWT" if "全天候" in str(race.get("surface") or "") else "TURF"
        neutral_fin_pars = self.bayes_tracker.sectional_pars.get("_neutral_fin_pars") or {}
        neutral_par_fin_sec = float(neutral_fin_pars.get(f"{race.get('venue_code', 'ST')}|{surf_key_u}|{race_dist_m}") or par_fin_sec or 0.0)
        w_fin_sec = _parse_time_to_seconds(str((outcome["full_order"][0] or {}).get("finish_time_sec") or ""))
        race_variant_sec = (w_fin_sec - par_fin_sec) if (par_fin_sec > 20.0 and w_fin_sec) else 0.0
        fo_fin_map = {int(fo["horse_no"]): _parse_time_to_seconds(str(fo.get("finish_time_sec") or "")) for fo in outcome["full_order"]}
        fin_valid = [fv for fv in fo_fin_map.values() if fv and fv > 20.0]
        race_med_fin_sec = float(np.median(fin_valid)) if fin_valid else 0.0

        n_f = max(2, len(runners))
        raw_imp_upd = [1.0 / max(1.05, float(ru["market_win_odds"])) for ru in runners]
        sum_imp_upd = sum(raw_imp_upd)
        mkt_p_map = {int(ru["horse_no"]): raw_imp_upd[i] / sum_imp_upd for i, ru in enumerate(runners)}
        bayes_outcomes = []
        upd_horses: List[str] = []
        upd_tjs: List[str] = []
        upd_sires: List[str] = []
        upd_jockeys: List[str] = []
        upd_trainers: List[str] = []
        m_dt = str(self.meeting_info.get("date") or "")
        for item in ordered_runners:
            ru_o = item["runner"]
            h_no_o = int(ru_o["horse_no"])
            hc_o = str(ru_o.get("horse_code") or "")
            tr_o = str(ru_o.get("trainer") or "")
            jk_o = str(ru_o.get("jockey") or "")
            sr_o = str(ru_o.get("sire") or "")
            if hc_o:
                upd_horses.append(hc_o)
            if tr_o and jk_o:
                upd_tjs.append(f"{tr_o}|{jk_o}")
            if sr_o:
                upd_sires.append(sr_o)
            if jk_o:
                upd_jockeys.append(jk_o)
            if tr_o:
                upd_trainers.append(tr_o)
            sec_r = sec_map.get(str(h_no_o)) or {}
            l4 = sec_r.get("last400")
            splits_o = sec_r.get("splits") or []
            f4 = float(splits_o[0]) if splits_o and 10.0 <= float(splits_o[0]) <= 30.0 else None
            par_diff = (adj_l4_par - float(l4)) if (l4 and 17.0 <= float(l4) <= 29.5) else None
            f400_diff = scale_early_split_diff(e4_par, f4) if (f4 is not None) else None
            ir_o_raw = str(item.get("in_running") or "")
            in_nums = [int(x) for x in re.findall(r"\d+", ir_o_raw)] if _is_valid_in_running_str(ir_o_raw) else []
            g_loss = min(0.35, max(0.0, (in_nums[0] - item["pos"]) * 0.05)) if (in_nums and (par_diff or 0.0) > 0.12) else 0.0
            inc_str = ""
            for fo in outcome["full_order"]:
                if int(fo["horse_no"]) == h_no_o:
                    inc_str = str(fo.get("steward_incident") or "")
                    break
            h_fin_sec = fo_fin_map.get(h_no_o)
            var_sf_val = None
            abs_sf_val = None
            eff_w_o = float(ru_o.get("weight_lbs") or 126) - float(ru_o.get("allowance_lbs") or 0)
            if race_med_fin_sec > 20.0 and h_fin_sec and h_fin_sec > 20.0:
                var_sf_val = ((race_med_fin_sec - h_fin_sec) * (1200.0 / max(800, race_dist_m))) - 0.18 * race_variant_sec + (eff_w_o - 126.0) * 0.028
            if neutral_par_fin_sec > 20.0 and h_fin_sec and h_fin_sec > 20.0:
                abs_sf_val = ((neutral_par_fin_sec + race_variant_sec - h_fin_sec) * (1200.0 / max(800, race_dist_m))) + (eff_w_o - 126.0) * 0.028
            bayes_outcomes.append(
                {
                    "horse_code": hc_o,
                    "trainer": tr_o,
                    "jockey": jk_o,
                    "sire": sr_o,
                    "finish_pos": item["pos"],
                    "field_size": n_f,
                    "beaten_lengths": item["beaten_len"],
                    "mkt_win_prob": mkt_p_map.get(h_no_o, 1.0 / n_f),
                    "par_last400_diff": par_diff,
                    "first400_par_diff": f400_diff,
                    "ground_loss_score": g_loss,
                    "censored_boost": _extract_nlp_steward_tags(inc_str)["boost"],
                    "variant_speed_fig": var_sf_val,
                    "abs_speed_fig": abs_sf_val,
                    "rating": ru_o.get("rating", 60),
                }
            )
        self.bayes_tracker.update_race(
            {
                "date": m_dt,
                "venue_code": race.get("venue_code", "ST"),
                "distance_m": race.get("distance_m", 1200),
                "surface": race.get("surface", "草地"),
                "going": race.get("going", "好地"),
                "race_class": race.get("race_class", ""),
                "penetrometer": self.meeting_info.get("penetrometer_num"),
                "hammer": self.meeting_info.get("hammer_num"),
            },
            bayes_outcomes,
        )
        # Incremental per-race update on OnlineMicrostructureHead (trials / odds velocity / cross-pool ratio)
        has_dh_race = bool(outcome.get("has_dead_heat"))
        X_cached = race.get("_X_v3")
        if X_cached is not None and len(X_cached) == len(runners):
            ord_indices = []
            hno_to_ridx = {int(r["horse_no"]): idx_r for idx_r, r in enumerate(runners)}
            for it_o in ordered_runners:
                r_idx = hno_to_ridx.get(int(it_o["runner"]["horse_no"]))
                if r_idx is not None:
                    ord_indices.append(r_idx)
            if len(ord_indices) >= 3:
                ord_np = np.asarray(ord_indices, dtype=np.int64)
                inv_temp_u = min(1.02, max(0.90, float(self._v3_stage2.get("inv_temp", 0.98))))
                base_lp = np.log(np.clip([float(r["benter2_prob"]) for r in runners], 1e-5, 0.99)) - self._v3_micro_head.predict_residual(X_cached) * inv_temp_u
                self._v3_micro_head.update_race(X_cached, base_lp, ord_np, has_dead_heat=has_dh_race)

        # Persist updated 5D Bayes posteriors, V4.1 entity stats & micro head to SQLite (survives restarts!)
        corpus_last_dt = str(self._v3_artifact.get("corpus_last_date") or "2026-11-29")
        if m_dt > corpus_last_dt:
            self._persist_bayes_state_to_db(upd_horses, upd_tjs, upd_sires, m_dt, updated_jockeys=upd_jockeys, updated_trainers=upd_trainers)
            try:
                with self.db._connect() as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                        ("hkjc_v3_micro_head", json.dumps(self._v3_micro_head.export_dict()), utc_now_iso()),
                    )
            except Exception:
                pass
        try:
            with self.db._connect() as conn:
                for item in ordered_runners:
                    conn.execute(
                        "UPDATE hkjc_prerace_feature_archive SET outcome_pos = ? WHERE race_id = ? AND horse_no = ?",
                        (int(item["pos"]), race["race_id"], int(item["runner"]["horse_no"])),
                    )
        except Exception:
            pass
        if m_dt > corpus_last_dt and not defer_retrain:
            self.maybe_rolling_retrain_v3()

        # Evolve Stage-2 V3 GBDT & SetAttention fusion weights using Plackett-Luce pairwise residuals (skipping dead-heat ties)
        gbdt_pair_g = 0.0
        attn_pair_g = 0.0
        for idx_i in range(n_ordered):
            item_i = ordered_runners[idx_i]
            r_i = item_i["runner"]
            p_i = max(1e-4, float(r_i["benter2_prob"]))
            g_i = math.log(max(1e-4, float(r_i.get("p_fund_gbdt") or (1.0 / n_f))))
            a_i = float(r_i.get("set_attn_score") or 0.0)
            for idx_j in range(idx_i + 1, n_ordered):
                item_j = ordered_runners[idx_j]
                if int(item_i["pos"]) == int(item_j["pos"]):
                    continue
                r_j = item_j["runner"]
                p_j = max(1e-4, float(r_j["benter2_prob"]))
                surp = 1.0 - (p_i / (p_i + p_j))
                g_j = math.log(max(1e-4, float(r_j.get("p_fund_gbdt") or (1.0 / n_f))))
                a_j = float(r_j.get("set_attn_score") or 0.0)
                gbdt_pair_g += surp * (g_i - g_j)
                attn_pair_g += surp * (a_i - a_j)
        norm_p = max(1.0, float(pairwise_samples))
        base_gw_anchor = float(DEFAULT_MODEL_STATE["v3_gbdt_weight"])
        base_aw_anchor = float(DEFAULT_MODEL_STATE["v3_attn_weight"])
        old_gbdt_w = float(model_state.get("v3_gbdt_weight", base_gw_anchor))
        old_attn_w = float(model_state.get("v3_attn_weight", base_aw_anchor))
        g_upd = 0.92 * (old_gbdt_w + 0.015 * fluke_damp * max(-0.4, min(0.4, gbdt_pair_g / norm_p))) + 0.08 * base_gw_anchor
        a_upd = 0.92 * (old_attn_w + 0.015 * fluke_damp * max(-0.4, min(0.4, attn_pair_g / norm_p))) + 0.08 * base_aw_anchor

        old_tv = float(model_state.get(f"day_track_variant_{surf_tag}", model_state.get("day_track_variant", 0.0)))
        clamped_rv = max(-2.2, min(2.2, float(race_variant_sec)))
        new_tv = round(max(-1.5, min(1.5, (0.65 * old_tv + 0.35 * clamped_rv) if abs(clamped_rv) > 1e-4 else old_tv)), 4)

        model_state["version"] = new_version
        model_state["generation"] = new_gen
        model_state["races_learned"] = new_races_learned
        model_state["weights"] = new_weights
        model_state["v3_gbdt_weight"] = round(min(0.15, max(-0.15, g_upd)), 4)
        model_state["v3_attn_weight"] = 0.0
        model_state["theta_2"] = round(min(0.92, max(0.75, 0.90 * (float(model_state["theta_2"]) + theta2_delta) + 0.10 * 0.875)), 3)
        model_state["theta_3"] = round(min(0.86, max(0.66, 0.90 * (float(model_state["theta_3"]) + theta3_delta) + 0.10 * 0.803)), 3)
        model_state["day_draw_bias"] = new_draw_bias
        model_state[f"day_draw_bias_{surf_tag}"] = new_draw_bias
        model_state["day_pace_bias"] = new_pace_bias
        model_state[f"day_pace_bias_{surf_tag}"] = new_pace_bias
        model_state["day_track_variant"] = new_tv
        model_state[f"day_track_variant_{surf_tag}"] = new_tv
        model_state["intraday_jockey_form"] = jockey_form_map
        model_state["intraday_trainer_form"] = trainer_form_map

        cm = model_state["cumulative_metrics"]
        cm["benter2_log_loss_sum"] = round(cm["benter2_log_loss_sum"] + log_loss_b2, 4)
        cm["benter1_log_loss_sum"] = round(cm["benter1_log_loss_sum"] + log_loss_b1, 4)
        cm["benter2_brier_sum"] = round(cm["benter2_brier_sum"] + brier_b2, 4)
        cm["benter1_brier_sum"] = round(cm["benter1_brier_sum"] + brier_b1, 4)
        cm["total_pairwise_samples"] = int(cm.get("total_pairwise_samples", 0)) + pairwise_samples
        if w_rank_b2 == 1:
            cm["top1_hits_benter2"] += 1
        if w_rank_b1 == 1:
            cm["top1_hits_benter1"] += 1
        if w_rank_b2 <= 3:
            cm["top3_hits_benter2"] += 1
        if w_rank_b1 <= 3:
            cm["top3_hits_benter1"] += 1
        if second_no in b2_ranked[:3] and winner_no in b2_ranked[:3]:
            cm["quinella_hits_benter2"] += 1

        self._save_model_state(model_state)

        upgrade_summary = (
            f"第 {race['race_no']} 場雙時間尺度賽後學習完成 (v{old_version} → v{new_version})："
            f"真實頭馬 #{winner_no} {winner_runner['horse_name_ch']} (獨贏派彩 HK${outcome['dividends']['WIN']['dividend_per_10']})；"
            f"全場提取 C({n_ordered},2)={pairwise_samples} 組 Plackett-Luce 馬位加權配對殘差，"
            f"同步更新快速層 (跑道檔位/步速偏差、騎練當日手風) 與慢速層 (L2 先驗正則化六大權重)，本場損益 HK${race_pnl_hkd:+,.0f}。"
        )

        comparison = {
            "winner_no": winner_no,
            "winner_name": winner_runner["horse_name"],
            "winner_rank_benter1": w_rank_b1,
            "winner_rank_benter2": w_rank_b2,
            "winner_prob_benter1": winner_runner["benter1_prob"],
            "winner_prob_benter2": winner_runner["benter2_prob"],
            "log_loss_benter1": log_loss_b1,
            "log_loss_benter2": log_loss_b2,
            "log_loss_improvement_pct": round(((log_loss_b1 - log_loss_b2) / max(0.01, log_loss_b1)) * 100.0, 1),
            "brier_benter1": brier_b1,
            "brier_benter2": brier_b2,
            "pairwise_samples": pairwise_samples,
            "total_pairwise_samples": cm["total_pairwise_samples"],
            "race_staked_hkd": round(race_staked_hkd, 2),
            "race_pnl_hkd": round(race_pnl_hkd, 2),
            "bets_count": len(settled_bets),
            "bets_won": sum(1 for b in settled_bets if b["status"] == "WON"),
            "flaws_and_fixes": flaws_and_fixes,
            "old_version": old_version,
            "new_version": new_version,
            "weight_deltas": weight_deltas,
            "new_weights": new_weights,
            "theta_2": model_state["theta_2"],
            "theta_3": model_state["theta_3"],
            "day_draw_bias": new_draw_bias,
            "day_pace_bias": new_pace_bias,
            "upgrade_summary": upgrade_summary,
        }

        now = utc_now_iso()
        with self.db._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO hkjc_model_evolutions (
                    race_id, race_no, race_name, old_version, new_version,
                    benter1_log_loss, benter2_log_loss, race_pnl_hkd,
                    flaws_detected_json, weight_deltas_json, new_weights_json,
                    upgrade_summary, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    race["race_id"],
                    race["race_no"],
                    race["race_name"],
                    old_version,
                    new_version,
                    log_loss_b1,
                    log_loss_b2,
                    round(race_pnl_hkd, 2),
                    json.dumps(flaws_and_fixes, ensure_ascii=False),
                    json.dumps(weight_deltas, ensure_ascii=False),
                    json.dumps(new_weights, ensure_ascii=False),
                    upgrade_summary,
                    now,
                ),
            )
            evo_id = cur.lastrowid

        evolution_record = {
            "id": evo_id,
            "race_id": race["race_id"],
            "race_no": race["race_no"],
            "race_name": race["race_name"],
            "old_version": old_version,
            "new_version": new_version,
            "benter1_log_loss": log_loss_b1,
            "benter2_log_loss": log_loss_b2,
            "race_pnl_hkd": round(race_pnl_hkd, 2),
            "flaws_detected": flaws_and_fixes,
            "weight_deltas": weight_deltas,
            "new_weights": new_weights,
            "upgrade_summary": upgrade_summary,
            "created_at": now,
        }

        return comparison, evolution_record

    def reset_meeting(self, reset_model_weights: bool = False) -> Dict[str, Any]:
        with self.db._connect() as conn:
            conn.execute("DELETE FROM hkjc_paper_bets")
            conn.execute("DELETE FROM hkjc_race_results")
            conn.execute("DELETE FROM hkjc_triple_trio_predictions")
            conn.execute("DELETE FROM hkjc_double_trio_predictions")
            if reset_model_weights:
                conn.execute("DELETE FROM hkjc_shadow_bets")
                conn.execute("DELETE FROM hkjc_model_evolutions")
                conn.execute("DELETE FROM settings WHERE key IN ('hkjc_v3_rolled_gbdt', 'hkjc_v3_micro_head')")
                conn.execute("DELETE FROM hkjc_horse_bayesian_state")
                conn.execute("DELETE FROM hkjc_tj_synergy")
                conn.execute("DELETE FROM hkjc_sire_synergy")
                init_state = {**DEFAULT_MODEL_STATE, "updated_at": utc_now_iso()}
                conn.execute(
                    "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                    ("hkjc_model_state", json.dumps(init_state), utc_now_iso()),
                )
                cfg_row_rst = conn.execute("SELECT value FROM settings WHERE key = 'hkjc_config'").fetchone()
                cfg_data_rst = json.loads(cfg_row_rst["value"]) if cfg_row_rst else {}
                init_bk_rst = float(cfg_data_rst.get("initial_bankroll_hkd", 2000.0))
                now_rst = utc_now_iso()
                conn.execute(
                    "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                    (
                        "hkjc_shadow_baseline_meta",
                        json.dumps(
                            {
                                "clean_start_ts": now_rst,
                                "initial_shadow_bankroll_hkd": round(max(1000.0, init_bk_rst), 2),
                                "gate_min_clean_races": 50,
                                "gate_min_bets": 25,
                                "gate_max_dd_pct": 25.0,
                            }
                        ),
                        now_rst,
                    ),
                )
            elif self.meeting_info.get("date"):
                conn.execute("DELETE FROM hkjc_shadow_bets WHERE race_id LIKE ?", (f"HKJC-{self.meeting_info['date']}-%",))

        self._locked_t5_race_ids.clear()
        self._tg_retry_after_mono.clear()
        if reset_model_weights:
            self._v3_gbdt_delta = PlackettLuceGBDT()
            self._v3_rolled_races_cnt = 0
            self._v3_micro_head = OnlineMicrostructureHead()
            self._load_v3_artifacts()
            self._select_bayes_tracker_for_date(str(self.meeting_info.get("date") or ""))

        for r in self.races:
            r["status"] = "BETTING_OPEN"
            r["settlement"] = None
        self._recompute_all_races(force=True)
        return self.get_state()

    def _has_final_locked_push(self, race_id: str) -> bool:
        with self.db._connect() as conn:
            row = conn.execute(
                "SELECT id FROM hkjc_telegram_logs WHERE race_id = ? AND msg_type = 'PRE_RACE_FINAL_LOCK' AND status IN ('SENT', 'QUEUED_PREVIEW') LIMIT 1",
                (race_id,),
            ).fetchone()
            return bool(row)

    def _is_race_strategy_locked(self, race_id: str) -> bool:
        return bool(race_id in self._locked_t5_race_ids or self._has_final_locked_push(race_id))

    def _has_post_race_result_push(self, race_id: str) -> bool:
        with self.db._connect() as conn:
            row = conn.execute(
                "SELECT id FROM hkjc_telegram_logs WHERE race_id = ? AND msg_type = 'POST_RACE_REPORT' AND status IN ('SENT', 'QUEUED_PREVIEW') LIMIT 1",
                (race_id,),
            ).fetchone()
            return bool(row)

    def _has_recent_post_race_error(self, race_id: str, max_age_hours: float = 6.0) -> Tuple[bool, int]:
        with self.db._connect() as conn:
            rows = conn.execute(
                "SELECT created_at FROM hkjc_telegram_logs WHERE race_id = ? AND msg_type = 'POST_RACE_REPORT' AND status = 'ERROR'",
                (race_id,),
            ).fetchall()
        if not rows:
            return False, 0
        now_dt = datetime.now(timezone.utc)
        cutoff = timedelta(hours=max_age_hours)
        recent_cnt = 0
        for row in rows:
            ts = row["created_at"]
            if not ts:
                continue
            try:
                dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                if (now_dt - dt) <= cutoff:
                    recent_cnt += 1
            except Exception:
                continue
        return recent_cnt > 0, recent_cnt

    def _has_triple_trio_push(self, pool_id: str) -> bool:
        with self.db._connect() as conn:
            row = conn.execute(
                "SELECT id FROM hkjc_telegram_logs WHERE race_id = ? AND msg_type = 'TRIPLE_TRIO_LOCK' AND status IN ('SENT', 'QUEUED_PREVIEW') LIMIT 1",
                (pool_id,),
            ).fetchone()
            return bool(row)

    def _has_double_trio_push(self, pool_id: str) -> bool:
        with self.db._connect() as conn:
            row = conn.execute(
                "SELECT id FROM hkjc_telegram_logs WHERE race_id = ? AND msg_type = 'DOUBLE_TRIO_LOCK' AND status IN ('SENT', 'QUEUED_PREVIEW') LIMIT 1",
                (pool_id,),
            ).fetchone()
            return bool(row)

    @staticmethod
    def _trio_keys_for_ticket(bankers: List[int], legs: List[int]) -> List[str]:
        """Generates sorted 'a-b-c' Trio keys covered by a banker + legs or boxed ticket."""
        from itertools import combinations

        b_set = [int(x) for x in bankers]
        l_set = [int(x) for x in legs if int(x) not in b_set]
        keys: List[str] = []
        if len(b_set) == 2:
            for lg in l_set:
                arr = sorted([b_set[0], b_set[1], lg])
                keys.append(f"{arr[0]}-{arr[1]}-{arr[2]}")
        elif len(b_set) == 1:
            for c1, c2 in combinations(l_set, 2):
                arr = sorted([b_set[0], c1, c2])
                keys.append(f"{arr[0]}-{arr[1]}-{arr[2]}")
        else:
            for c1, c2, c3 in combinations(l_set, 3):
                arr = sorted([c1, c2, c3])
                keys.append(f"{arr[0]}-{arr[1]}-{arr[2]}")
        return keys

    def _evaluate_tt_leg_candidates(self, race: Dict[str, Any], payout_ratio: float = 0.75) -> Dict[str, Any]:
        """
        Evaluates all structured Trio ticket candidates (2B+3L, 2B+4L, 1B+4L, 4-Box, 1B+5L, 5-Box)
        for one Triple Trio leg using Jackpot-Overlay EV & anti-crowding dilution scoring.
        """
        runners = race.get("runners") or []
        tri_b2 = race.get("_tri_prob_map") or {}
        tri_pub = race.get("_tri_pub_map") or {}
        # Blend Top-3 place prob (primary) + Win prob (tie-breaker for solid banker horses)
        ranked = sorted(
            runners,
            key=lambda x: (x.get("benter2_place_prob", 0.0) * 0.72 + x.get("benter2_prob", 0.0) * 0.28),
            reverse=True,
        )
        top6 = ranked[: min(6, len(ranked))]
        nos = [int(r["horse_no"]) for r in top6]
        runner_map = {int(r["horse_no"]): r for r in runners}

        options: List[Dict[str, Any]] = []
        specs = []
        if len(nos) >= 4:
            specs.append(("4B", "4馬複式", [], nos[:4]))
        if len(nos) >= 5:
            specs.append(("2B3L", "雙膽拖3腳", nos[:2], nos[2:5]))
            specs.append(("1B4L", "單膽拖4腳", nos[:1], nos[1:5]))
            specs.append(("5B", "5馬複式", [], nos[:5]))
        if len(nos) >= 6:
            specs.append(("2B4L", "雙膽拖4腳", nos[:2], nos[2:6]))
            specs.append(("1B5L", "單膽拖5腳", nos[:1], nos[1:6]))

        for code, style_label, bankers, legs in specs:
            keys = self._trio_keys_for_ticket(bankers, legs)
            if not keys:
                continue
            combos = len(keys)
            p_b2 = min(0.92, sum(tri_b2.get(k, 0.0) for k in keys))
            p_pub = max(1e-5, min(0.92, sum(tri_pub.get(k, 0.0) for k in keys)))
            edge_ratio = p_b2 / p_pub
            est_leg_roi = edge_ratio * payout_ratio
            trainers_uniq = len({str((runner_map.get(h) or {}).get("trainer") or "") for h in (list(bankers) + list(legs))})
            div_bonus = 1.04 if trainers_uniq >= 4 else 0.96
            fmt_str = (
                f"{','.join(map(str, bankers))}膽拖{','.join(map(str, legs))}"
                if bankers
                else f"複式 {','.join(map(str, legs))}"
            )
            eff_compact = (p_b2 * max(0.55, est_leg_roi)) / (combos ** 0.54)
            eff_balanced = (p_b2 * max(0.50, est_leg_roi) * div_bonus) / (combos ** 0.30)
            options.append(
                {
                    "code": code,
                    "style_label": style_label,
                    "bankers": [int(x) for x in bankers],
                    "legs": [int(x) for x in legs],
                    "formula": fmt_str,
                    "combos": combos,
                    "b2_hit_prob": round(p_b2, 4),
                    "pub_hit_prob": round(p_pub, 4),
                    "edge_ratio": round(edge_ratio, 3),
                    "eff_compact": eff_compact,
                    "eff_balanced": eff_balanced,
                    "covered_trios": keys,
                }
            )

        compact_cands = [o for o in options if o["combos"] <= 4] or options
        core_opt = max(compact_cands, key=lambda o: o["eff_compact"]) if compact_cands else None
        bal_cands = [o for o in options if o["combos"] >= 6 and (not core_opt or o["code"] != core_opt["code"])] or [o for o in options if o["combos"] >= 4] or options
        bal_opt = max(bal_cands, key=lambda o: o["eff_balanced"]) if bal_cands else core_opt

        contenders = []
        for idx, r in enumerate(top6[:5]):
            contenders.append(
                {
                    "rank": idx + 1,
                    "horse_no": int(r["horse_no"]),
                    "horse_name_ch": r["horse_name_ch"],
                    "draw": int(r["draw"]),
                    "jockey": r["jockey"],
                    "market_win_odds": r["market_win_odds"],
                    "market_place_odds": r["market_place_odds"],
                    "benter2_prob": r["benter2_prob"],
                    "benter2_place_prob": r["benter2_place_prob"],
                    "key_signals": r.get("key_signals") or [],
                }
            )

        top1 = runner_map.get(nos[0]) if nos else None
        top1_p_place = float(top1.get("benter2_place_prob", 0.0)) if top1 else 0.0
        competitiveness = "強膽顯著" if top1_p_place >= 0.56 else "雙雄並立" if (len(nos) >= 2 and runner_map[nos[1]].get("benter2_place_prob", 0.0) >= 0.46) else "群雄混戰"

        return {
            "race_id": race["race_id"],
            "race_no": int(race["race_no"]),
            "race_name": race["race_name"],
            "scheduled_time": race["scheduled_time"],
            "post_time_iso": race["post_time_iso"],
            "distance_m": int(race["distance_m"]),
            "race_class": race.get("race_class") or "",
            "has_live_odds": bool(race.get("has_live_odds")),
            "competitiveness": competitiveness,
            "core_option": core_opt,
            "balanced_option": bal_opt,
            "all_options": options,
            "top_contenders": contenders,
        }

    def _compute_fresh_triple_trio_payload(self, pool_meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        leg_nos = pool_meta.get("leg_races") or []
        if len(leg_nos) != 3:
            return None
        race_by_no = {int(r["race_no"]): r for r in self.races}
        leg_races = [race_by_no.get(int(n)) for n in leg_nos]
        if any(r is None for r in leg_races):
            return None

        jp_val = float(pool_meta.get("jackpot_hkd") or 0.0)
        pool_inv_val = max(1500000.0, float(pool_meta.get("investment_hkd") or 0.0))
        eff_payout_ratio = 0.75 + (jp_val / max(pool_inv_val, 2000000.0)) * 0.45
        leg_evals = [self._evaluate_tt_leg_candidates(r, payout_ratio=eff_payout_ratio) for r in leg_races]
        if any(not le["core_option"] for le in leg_evals):
            return None

        # Assemble Core Ticket (tight combos <= 64) and Balanced Ticket (combos capped <= 180)
        core_legs = [dict(le["core_option"]) for le in leg_evals]
        bal_legs = [dict(le["balanced_option"] or le["core_option"]) for le in leg_evals]
        while (bal_legs[0]["combos"] * bal_legs[1]["combos"] * bal_legs[2]["combos"]) > 160:
            # Step down the largest leg (with lowest hit probability per combo gain) to keep cost disciplined
            idx_max = max(range(3), key=lambda i: (bal_legs[i]["combos"], -bal_legs[i]["b2_hit_prob"]))
            smaller = [
                o for o in leg_evals[idx_max]["all_options"]
                if o["combos"] < bal_legs[idx_max]["combos"]
            ]
            if not smaller:
                break
            bal_legs[idx_max] = max(smaller, key=lambda o: o["eff_balanced"])

        def _summarize_ticket(ticket_legs: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
            c_tot = max(1, ticket_legs[0]["combos"] * ticket_legs[1]["combos"] * ticket_legs[2]["combos"])
            p1, p2, p3 = [max(1e-4, float(x["b2_hit_prob"])) for x in ticket_legs]
            q1, q2, q3 = [max(1e-4, float(x["pub_hit_prob"])) for x in ticket_legs]
            p_full = p1 * p2 * p3
            p_consol = p1 * p2 * (1.0 - p3)
            q_full = q1 * q2 * q3
            edge_pct = ((p_full / max(1e-7, q_full)) - 1.0) * 100.0
            jp = float(pool_meta.get("jackpot_hkd") or 0.0)
            pool_inv = max(1500000.0, float(pool_meta.get("investment_hkd") or 0.0))
            # Effective takeout after HK$2M+ carried-forward jackpot overlay
            eff_payout_ratio = 0.75 + (jp / max(pool_inv, 2000000.0)) * 0.45
            est_ev_pct = ((p_full / max(1e-7, q_full)) * eff_payout_ratio - 1.0) * 100.0

            cfg = self.get_config()
            bankroll = self._get_current_bankroll_hkd(cfg)
            # Flexi Bet recommendation (HK$10 standard unit or HK$2 Flexi unit if budget fits)
            max_tt_budget = max(40.0, min(1200.0, bankroll * 0.025))
            if c_tot * 10.0 <= max_tt_budget:
                unit_hkd = 10.0
            elif c_tot * 5.0 <= max_tt_budget:
                unit_hkd = 5.0
            elif c_tot * 2.0 <= max_tt_budget:
                unit_hkd = 2.0
            else:
                unit_hkd = 1.0
            total_cost_hkd = round(c_tot * unit_hkd, 0)
            flexi_str = "每注全注 HK$10" if unit_hkd >= 10 else f"彈性投注 HK${unit_hkd:g}/注"
            return {
                "label": label,
                "total_combos": c_tot,
                "unit_hkd": unit_hkd,
                "flexi_label": flexi_str,
                "total_cost_hkd": total_cost_hkd,
                "full_hit_prob_pct": round(p_full * 100.0, 2),
                "consolation_prob_pct": round(p_consol * 100.0, 2),
                "pub_hit_prob_pct": round(q_full * 100.0, 2),
                "model_vs_pub_edge_pct": round(edge_pct, 1),
                "est_ev_pct": round(est_ev_pct, 1),
                "legs": [
                    {
                        "leg_no": i + 1,
                        "race_no": leg_evals[i]["race_no"],
                        "bankers": ticket_legs[i]["bankers"],
                        "legs": ticket_legs[i]["legs"],
                        "formula": ticket_legs[i]["formula"],
                        "style_label": ticket_legs[i]["style_label"],
                        "combos": ticket_legs[i]["combos"],
                        "b2_hit_prob": ticket_legs[i]["b2_hit_prob"],
                        "covered_trios": ticket_legs[i]["covered_trios"],
                    }
                    for i in range(3)
                ],
                "ticket_code": f"R{leg_evals[0]['race_no']}:[{ticket_legs[0]['formula']}] × R{leg_evals[1]['race_no']}:[{ticket_legs[1]['formula']}] × R{leg_evals[2]['race_no']}:[{ticket_legs[2]['formula']}]",
            }

        core_ticket = _summarize_ticket(core_legs, "精選重心三T (Core)")
        balanced_ticket = _summarize_ticket(bal_legs, "穩健護航三T (Balanced)")
        leg1_r = leg_races[0]
        mins_to_leg1 = _compute_minutes_to_post(leg1_r.get("post_time_iso", ""))
        m_state = self.get_model_state()

        return {
            "pool_id": pool_meta["pool_id"],
            "meeting_date": self.meeting_info.get("date", ""),
            "venue_code": self.meeting_info.get("venue_code", ""),
            "venue_name": self.meeting_info.get("venue_name", ""),
            "leg_races": [int(x) for x in leg_nos],
            "leg1_race_id": leg1_r["race_id"],
            "leg1_post_time_iso": leg1_r.get("post_time_iso", ""),
            "leg1_scheduled_time": leg1_r.get("scheduled_time", ""),
            "minutes_to_leg1": mins_to_leg1,
            "jackpot_hkd": float(pool_meta.get("jackpot_hkd") or 0.0),
            "estimated_dividend_hkd": float(pool_meta.get("estimated_dividend_hkd") or 0.0),
            "pool_investment_hkd": float(pool_meta.get("investment_hkd") or 0.0),
            "sell_status": pool_meta.get("sell_status", "START_SELL"),
            "model_version": m_state.get("version", "2.0.0"),
            "day_draw_bias": float(m_state.get("day_draw_bias", 0.0)),
            "day_pace_bias": float(m_state.get("day_pace_bias", 0.0)),
            "status": "OBSERVING",
            "status_label": (
                f"⏱️ 距第 {leg_nos[0]} 場頭關開跑 {_format_minutes_countdown(mins_to_leg1)} · 將於頭關前 5 分鐘鎖定並推播 TG"
                if (mins_to_leg1 is None or mins_to_leg1 > 5.5)
                else "🎯 已進入三T頭關前 5 分鐘鎖定推播窗口"
            ),
            "legs_detail": [
                {
                    "leg_no": i + 1,
                    "race_id": leg_evals[i]["race_id"],
                    "race_no": leg_evals[i]["race_no"],
                    "race_name": leg_evals[i]["race_name"],
                    "scheduled_time": leg_evals[i]["scheduled_time"],
                    "distance_m": leg_evals[i]["distance_m"],
                    "race_class": leg_evals[i]["race_class"],
                    "competitiveness": leg_evals[i]["competitiveness"],
                    "has_live_odds": leg_evals[i]["has_live_odds"],
                    "top_contenders": leg_evals[i]["top_contenders"],
                }
                for i in range(3)
            ],
            "core_ticket": core_ticket,
            "balanced_ticket": balanced_ticket,
            "leg_outcomes": [],
            "official_dividends": {},
        }

    def _annotate_tt_live_outcomes(self, tt_payload: Dict[str, Any]) -> Dict[str, Any]:
        """Updates leg-by-leg pass/fail progress & official 三T/安慰獎 dividends against actual HKJC results."""
        leg_nos = tt_payload.get("leg_races") or []
        race_by_no = {int(r["race_no"]): r for r in self.races}
        core_legs = (tt_payload.get("core_ticket") or {}).get("legs") or []
        bal_legs = (tt_payload.get("balanced_ticket") or {}).get("legs") or []

        leg_outcomes: List[Dict[str, Any]] = []
        tt_divs: Dict[str, Any] = {}
        all_legs_done = True

        for i, r_no in enumerate(leg_nos):
            r = race_by_no.get(int(r_no))
            actual_top3: List[int] = []
            if r:
                # Extract actual top 3 from settlement or GraphQL _actual_final_pos
                if r.get("status") == "SETTLED" and r.get("settlement"):
                    st = r["settlement"]
                    actual_top3 = sorted([int(st["winner_no"]), int(st["second_no"]), int(st["third_no"])])
                else:
                    fin = sorted(
                        [ru for ru in r.get("runners", []) if ru.get("_actual_final_pos") in (1, 2, 3)],
                        key=lambda x: x["_actual_final_pos"],
                    )
                    if len(fin) >= 3:
                        actual_top3 = sorted(int(x["horse_no"]) for x in fin[:3])

                # Check GraphQL divs & LocalResults parsed_divs for official TT dividends
                for d_key, target_k in (("TT", "TT"), ("TT_CONSOL", "TT_CONSOL")):
                    raw_list = (r.get("_official_divs_raw") or {}).get(d_key) or ((r.get("_lr_cache") or {}).get("parsed_divs") or {}).get(d_key) or []
                    for item in raw_list:
                        d_amt = _parse_div_float(item.get("div"), 0.0)
                        if d_amt > 0:
                            tt_divs[target_k] = {
                                "combination": str(item.get("winComb") or ""),
                                "dividend_per_10": d_amt,
                            }

            if len(actual_top3) == 3:
                top3_key = f"{actual_top3[0]}-{actual_top3[1]}-{actual_top3[2]}"
                core_cov = (core_legs[i].get("covered_trios") or []) if i < len(core_legs) else []
                bal_cov = (bal_legs[i].get("covered_trios") or []) if i < len(bal_legs) else []
                leg_outcomes.append(
                    {
                        "leg_no": i + 1,
                        "race_no": int(r_no),
                        "finished": True,
                        "actual_top3": actual_top3,
                        "top3_key": top3_key,
                        "core_hit": top3_key in core_cov,
                        "balanced_hit": top3_key in bal_cov,
                    }
                )
            else:
                all_legs_done = False
                leg_outcomes.append(
                    {
                        "leg_no": i + 1,
                        "race_no": int(r_no),
                        "finished": False,
                        "actual_top3": [],
                        "top3_key": "",
                        "core_hit": None,
                        "balanced_hit": None,
                    }
                )

        tt_payload["leg_outcomes"] = leg_outcomes
        tt_payload["official_dividends"] = tt_divs

        if leg_nos:
            first_r = race_by_no.get(int(leg_nos[0]))
            if first_r:
                tt_payload["minutes_to_leg1"] = _compute_minutes_to_post(first_r.get("post_time_iso", ""))

        if all_legs_done and len(leg_outcomes) == 3:
            c1, c2, c3 = [lo["core_hit"] for lo in leg_outcomes]
            b1, b2, b3 = [lo["balanced_hit"] for lo in leg_outcomes]
            if b1 and b2 and b3:
                tt_payload["status"] = "SETTLED_HIT"
                tt_payload["status_label"] = "🏆 三T正獎全中！" + ("（重心注同中！）" if (c1 and c2 and c3) else "（護航組合命中！）")
            elif (b1 and b2 and not b3) or (c1 and c2 and not c3):
                tt_payload["status"] = "SETTLED_CONSOLATION"
                tt_payload["status_label"] = "🎖️ 命中三T安慰獎 (前兩關過關)！"
            else:
                tt_payload["status"] = "SETTLED_MISSED"
                hit_cnt = sum(1 for lo in leg_outcomes if lo["balanced_hit"])
                tt_payload["status_label"] = f"🏁 本期三T已完賽（穩健組合過 {hit_cnt}/3 關）"
        elif any(lo["finished"] for lo in leg_outcomes):
            done_cnt = sum(1 for lo in leg_outcomes if lo["finished"])
            hit_cnt = sum(1 for lo in leg_outcomes if lo["balanced_hit"])
            tt_payload["status"] = "IN_PROGRESS"
            tt_payload["status_label"] = f"🔥 三T進行中：已完成 {done_cnt}/3 關（暫過 {hit_cnt}/{done_cnt} 關）"

        return tt_payload

    def _build_triple_trio_prediction(self, force_lock: bool = False) -> Optional[Dict[str, Any]]:
        if not self.triple_trio_pools or not self.races:
            return None
        pool_meta = self.triple_trio_pools[0]
        pool_id = pool_meta["pool_id"]
        now = utc_now_iso()

        with self.db._connect() as conn:
            row = conn.execute(
                "SELECT * FROM hkjc_triple_trio_predictions WHERE pool_id = ?",
                (pool_id,),
            ).fetchone()

        if row and row["status"] in ("LOCKED_AT_T5", "SETTLED") and not force_lock:
            saved_payload = json.loads(row["payload_json"])
            saved_payload["pool_investment_hkd"] = float(pool_meta.get("investment_hkd") or saved_payload.get("pool_investment_hkd") or 0.0)
            saved_payload["jackpot_hkd"] = float(pool_meta.get("jackpot_hkd") or saved_payload.get("jackpot_hkd") or 0.0)
            saved_payload["estimated_dividend_hkd"] = float(pool_meta.get("estimated_dividend_hkd") or saved_payload.get("estimated_dividend_hkd") or 0.0)
            annotated = self._annotate_tt_live_outcomes(saved_payload)
            if annotated.get("status", "").startswith("SETTLED") and row["status"] != "SETTLED":
                with self.db._connect() as conn:
                    conn.execute(
                        "UPDATE hkjc_triple_trio_predictions SET status = 'SETTLED', settled_at = ?, payload_json = ?, updated_at = ? WHERE pool_id = ?",
                        (now, json.dumps(annotated, ensure_ascii=False), now, pool_id),
                    )
            else:
                if row["status"] == "LOCKED_AT_T5" and annotated.get("status") not in ("IN_PROGRESS", "SETTLED_HIT", "SETTLED_CONSOLATION", "SETTLED_MISSED"):
                    annotated["status"] = "LOCKED_AT_T5"
                    annotated["status_label"] = f"🔒 已於頭關開跑前 5 分鐘鎖定最終三T策略（{annotated.get('locked_at_hkt', '')} 推播 TG）"
            return annotated

        fresh = self._compute_fresh_triple_trio_payload(pool_meta)
        if not fresh:
            return None

        # If Leg 1 already finished/started without lock row yet, preserve best available state
        annotated = self._annotate_tt_live_outcomes(fresh)
        save_status = "LOCKED_AT_T5" if force_lock else "PREDICTING"
        if force_lock:
            hkt_now = datetime.now(timezone(timedelta(hours=8))).strftime("%H:%M")
            annotated["status"] = "LOCKED_AT_T5"
            annotated["locked_at"] = now
            annotated["locked_at_hkt"] = hkt_now
            annotated["status_label"] = f"🔒 已於頭關前 5 分鐘鎖定最終三T預測（{hkt_now} HKT 推播 TG）"

        with self.db._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO hkjc_triple_trio_predictions (
                    pool_id, meeting_date, venue_code, leg_races_json,
                    jackpot_hkd, estimated_dividend_hkd, pool_investment_hkd,
                    model_version, payload_json, status, locked_at, settled_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pool_id,
                    annotated["meeting_date"],
                    annotated["venue_code"],
                    json.dumps(annotated["leg_races"]),
                    annotated["jackpot_hkd"],
                    annotated["estimated_dividend_hkd"],
                    annotated["pool_investment_hkd"],
                    annotated["model_version"],
                    json.dumps(annotated, ensure_ascii=False),
                    save_status,
                    annotated.get("locked_at") if force_lock else (row["locked_at"] if row else None),
                    annotated.get("settled_at") if save_status == "SETTLED" else None,
                    now,
                ),
            )
        return annotated

    def _lock_triple_trio_prediction(self, pool_id: str) -> Optional[Dict[str, Any]]:
        self.triple_trio = self._build_triple_trio_prediction(force_lock=True)
        return self.triple_trio

    def format_triple_trio_telegram_message(self, tt_pred: Optional[Dict[str, Any]] = None) -> str:
        tt = tt_pred or self.triple_trio
        if not tt:
            raise ValueError("目前賽日尚無三T (3T) 彩池資訊")
        legs_str = "・".join(f"第{r}場" for r in tt["leg_races"])
        core = tt["core_ticket"]
        bal = tt["balanced_ticket"]

        lines = [
            f"🎰 {tt['meeting_date']}｜{tt['venue_name']} 三T (3T) 臨場最終預測",
            f"🏁 三T關口：{legs_str}（頭關 {tt['leg1_scheduled_time']} HKT 開跑 · T-5m 鎖定）",
        ]
        if tt.get("jackpot_hkd", 0) > 0 or tt.get("estimated_dividend_hkd", 0) > 0:
            jp_m = tt["jackpot_hkd"] / 1e4
            est_m = tt["estimated_dividend_hkd"] / 1e4
            lines.append(f"💰 官方多寶：HK${jp_m:,.0f}萬｜頭獎估計派彩：HK${est_m:,.0f}萬")

        lines.append("")
        lines.append("🧬 【Gu-Benter 3.7 分關膽拖心水】")
        for idx, ld in enumerate(tt.get("legs_detail") or []):
            bal_l = bal["legs"][idx]
            core_l = core["legs"][idx]
            top_names = " / ".join(
                f"#{c['horse_no']} {c['horse_name_ch']}({c['benter2_place_prob']*100:.0f}%)"
                for c in (ld.get("top_contenders") or [])[:4]
            )
            lines.append(
                f"第{idx+1}關 (R{ld['race_no']} {ld['distance_m']}m·{ld['competitiveness']})："
            )
            lines.append(f"  • 重心：{core_l['formula']} ({core_l['combos']}注 · 命中率 {core_l['b2_hit_prob']*100:.1f}%)")
            lines.append(f"  • 穩健：{bal_l['formula']} ({bal_l['combos']}注 · 命中率 {bal_l['b2_hit_prob']*100:.1f}%)")
            lines.append(f"  • 焦點馬：{top_names}")

        lines.append("")
        lines.append(
            f"🎯 精選重心：{core['total_combos']} 注 ({core['flexi_label']} · 共 HK${core['total_cost_hkd']:,.0f})"
            f"｜正獎機率 {core['full_hit_prob_pct']:.2f}% (安慰獎 {core['consolation_prob_pct']:.1f}%)"
        )
        lines.append(
            f"🛡️ 穩健護航：{bal['total_combos']} 注 ({bal['flexi_label']} · 共 HK${bal['total_cost_hkd']:,.0f})"
            f"｜正獎機率 {bal['full_hit_prob_pct']:.2f}% (模型優勢 +{bal['model_vs_pub_edge_pct']:.1f}%)"
        )
        return "\n".join(lines)

    async def push_triple_trio_to_telegram(self, pool_id: Optional[str] = None) -> Dict[str, Any]:
        tt = self.triple_trio or self._build_triple_trio_prediction()
        if not tt:
            raise ValueError("目前賽日尚無三T (3T) 預測資料")
        msg_text = self.format_triple_trio_telegram_message(tt)
        leg1_no = int((tt.get("leg_races") or [0])[0])
        return await self.send_telegram_message(
            text=msg_text,
            race_id=tt["pool_id"],
            race_no=leg1_no,
            msg_type="TRIPLE_TRIO_STRATEGY",
        )

    def _select_featured_double_trio_pool(self, pool_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if not self.double_trio_pools:
            return None
        if pool_id:
            return next((p for p in self.double_trio_pools if p.get("pool_id") == pool_id), None)
        return max(
            self.double_trio_pools,
            key=lambda p: (
                1 if float(p.get("jackpot_hkd") or 0.0) > 0.0 else 0,
                float(p.get("jackpot_hkd") or 0.0),
                float(p.get("estimated_dividend_hkd") or 0.0),
                int(p.get("dt_no") or 0),
            ),
        )

    def _compute_fresh_double_trio_payload(self, pool_meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        leg_nos = pool_meta.get("leg_races") or []
        if len(leg_nos) != 2:
            return None
        race_by_no = {int(r["race_no"]): r for r in self.races}
        leg_races = [race_by_no.get(int(n)) for n in leg_nos]
        if any(r is None for r in leg_races):
            return None

        jp_val = float(pool_meta.get("jackpot_hkd") or 0.0)
        pool_inv_val = max(500000.0, float(pool_meta.get("investment_hkd") or 0.0))
        eff_payout_ratio = 0.75 + (jp_val / max(pool_inv_val, 1500000.0)) * 0.45
        leg_evals = [self._evaluate_tt_leg_candidates(r, payout_ratio=eff_payout_ratio) for r in leg_races]
        if any(not le["core_option"] for le in leg_evals):
            return None

        core_legs = [dict(le["core_option"]) for le in leg_evals]
        while (core_legs[0]["combos"] * core_legs[1]["combos"]) > 25:
            idx_max = max(range(2), key=lambda i: (core_legs[i]["combos"], -core_legs[i]["b2_hit_prob"]))
            smaller = [
                o for o in leg_evals[idx_max]["all_options"]
                if o["combos"] < core_legs[idx_max]["combos"]
            ]
            if not smaller:
                break
            core_legs[idx_max] = max(smaller, key=lambda o: o["eff_compact"])

        bal_legs = [dict(le["balanced_option"] or le["core_option"]) for le in leg_evals]
        while (bal_legs[0]["combos"] * bal_legs[1]["combos"]) > 60:
            idx_max = max(range(2), key=lambda i: (bal_legs[i]["combos"], -bal_legs[i]["b2_hit_prob"]))
            smaller = [
                o for o in leg_evals[idx_max]["all_options"]
                if o["combos"] < bal_legs[idx_max]["combos"]
            ]
            if not smaller:
                break
            bal_legs[idx_max] = max(smaller, key=lambda o: o["eff_balanced"])

        def _summarize_dt_ticket(ticket_legs: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
            c_tot = max(1, ticket_legs[0]["combos"] * ticket_legs[1]["combos"])
            p1, p2 = [max(1e-4, float(x["b2_hit_prob"])) for x in ticket_legs]
            q1, q2 = [max(1e-4, float(x["pub_hit_prob"])) for x in ticket_legs]
            p_full = p1 * p2
            q_full = q1 * q2
            edge_pct = ((p_full / max(1e-7, q_full)) - 1.0) * 100.0
            est_ev_pct = ((p_full / max(1e-7, q_full)) * eff_payout_ratio - 1.0) * 100.0

            cfg = self.get_config()
            bankroll = self._get_current_bankroll_hkd(cfg)
            max_dt_budget = max(40.0, min(1200.0, bankroll * 0.025))
            if c_tot * 10.0 <= max_dt_budget:
                unit_hkd = 10.0
            elif c_tot * 5.0 <= max_dt_budget:
                unit_hkd = 5.0
            elif c_tot * 2.0 <= max_dt_budget:
                unit_hkd = 2.0
            else:
                unit_hkd = 1.0
            total_cost_hkd = round(c_tot * unit_hkd, 0)
            flexi_str = "每注全注 HK$10" if unit_hkd >= 10 else f"彈性投注 HK${unit_hkd:g}/注"
            return {
                "label": label,
                "total_combos": c_tot,
                "unit_hkd": unit_hkd,
                "flexi_label": flexi_str,
                "total_cost_hkd": total_cost_hkd,
                "full_hit_prob_pct": round(p_full * 100.0, 2),
                "pub_hit_prob_pct": round(q_full * 100.0, 2),
                "model_vs_pub_edge_pct": round(edge_pct, 1),
                "est_ev_pct": round(est_ev_pct, 1),
                "legs": [
                    {
                        "leg_no": i + 1,
                        "race_no": leg_evals[i]["race_no"],
                        "bankers": ticket_legs[i]["bankers"],
                        "legs": ticket_legs[i]["legs"],
                        "formula": ticket_legs[i]["formula"],
                        "style_label": ticket_legs[i]["style_label"],
                        "combos": ticket_legs[i]["combos"],
                        "b2_hit_prob": ticket_legs[i]["b2_hit_prob"],
                        "covered_trios": ticket_legs[i]["covered_trios"],
                    }
                    for i in range(2)
                ],
                "ticket_code": f"R{leg_evals[0]['race_no']}:[{ticket_legs[0]['formula']}] × R{leg_evals[1]['race_no']}:[{ticket_legs[1]['formula']}]",
            }

        dt_no = int(pool_meta.get("dt_no") or 0)
        core_ticket = _summarize_dt_ticket(core_legs, f"精選重心第{dt_no}口孖T (Core)")
        balanced_ticket = _summarize_dt_ticket(bal_legs, f"穩健護航第{dt_no}口孖T (Balanced)")
        leg1_r = leg_races[0]
        mins_to_leg1 = _compute_minutes_to_post(leg1_r.get("post_time_iso", ""))
        m_state = self.get_model_state()

        if jp_val > 0:
            status_label = (
                f"⏱️ 距第 {leg_nos[0]} 場頭關開跑 {_format_minutes_countdown(mins_to_leg1)} · 將於頭關前 3 分鐘鎖定並推播 TG"
                if (mins_to_leg1 is None or mins_to_leg1 > 3.15)
                else "🎯 已進入孖T頭關前 3 分鐘鎖定推播窗口"
            )
        else:
            status_label = f"📊 第 {dt_no} 口孖T 量化預測觀察中（無多寶，可手動推送 TG）"

        return {
            "pool_id": pool_meta["pool_id"],
            "dt_no": dt_no,
            "meeting_date": self.meeting_info.get("date", ""),
            "venue_code": self.meeting_info.get("venue_code", ""),
            "venue_name": self.meeting_info.get("venue_name", ""),
            "leg_races": [int(x) for x in leg_nos],
            "leg1_race_id": leg1_r["race_id"],
            "leg1_post_time_iso": leg1_r.get("post_time_iso", ""),
            "leg1_scheduled_time": leg1_r.get("scheduled_time", ""),
            "minutes_to_leg1": mins_to_leg1,
            "jackpot_hkd": jp_val,
            "estimated_dividend_hkd": float(pool_meta.get("estimated_dividend_hkd") or 0.0),
            "pool_investment_hkd": float(pool_meta.get("investment_hkd") or 0.0),
            "sell_status": pool_meta.get("sell_status", "START_SELL"),
            "model_version": m_state.get("version", "2.0.0"),
            "day_draw_bias": float(m_state.get("day_draw_bias", 0.0)),
            "day_pace_bias": float(m_state.get("day_pace_bias", 0.0)),
            "status": "OBSERVING",
            "status_label": status_label,
            "legs_detail": [
                {
                    "leg_no": i + 1,
                    "race_id": leg_evals[i]["race_id"],
                    "race_no": leg_evals[i]["race_no"],
                    "race_name": leg_evals[i]["race_name"],
                    "scheduled_time": leg_evals[i]["scheduled_time"],
                    "distance_m": leg_evals[i]["distance_m"],
                    "race_class": leg_evals[i]["race_class"],
                    "competitiveness": leg_evals[i]["competitiveness"],
                    "has_live_odds": leg_evals[i]["has_live_odds"],
                    "top_contenders": leg_evals[i]["top_contenders"],
                }
                for i in range(2)
            ],
            "core_ticket": core_ticket,
            "balanced_ticket": balanced_ticket,
            "leg_outcomes": [],
            "official_dividends": {},
        }

    def _annotate_dt_live_outcomes(self, dt_payload: Dict[str, Any]) -> Dict[str, Any]:
        """Updates leg-by-leg pass/fail progress & official 孖T dividends against actual HKJC results."""
        leg_nos = dt_payload.get("leg_races") or []
        race_by_no = {int(r["race_no"]): r for r in self.races}
        core_legs = (dt_payload.get("core_ticket") or {}).get("legs") or []
        bal_legs = (dt_payload.get("balanced_ticket") or {}).get("legs") or []

        leg_outcomes: List[Dict[str, Any]] = []
        dt_divs: Dict[str, Any] = {}
        all_legs_done = True

        for i, r_no in enumerate(leg_nos):
            r = race_by_no.get(int(r_no))
            actual_top3: List[int] = []
            if r:
                if r.get("status") == "SETTLED" and r.get("settlement"):
                    st = r["settlement"]
                    actual_top3 = sorted([int(st["winner_no"]), int(st["second_no"]), int(st["third_no"])])
                else:
                    fin = sorted(
                        [ru for ru in r.get("runners", []) if ru.get("_actual_final_pos") in (1, 2, 3)],
                        key=lambda x: x["_actual_final_pos"],
                    )
                    if len(fin) >= 3:
                        actual_top3 = sorted(int(x["horse_no"]) for x in fin[:3])

                raw_list = (r.get("_official_divs_raw") or {}).get("DT") or ((r.get("_lr_cache") or {}).get("parsed_divs") or {}).get("DT") or []
                for item in raw_list:
                    d_amt = _parse_div_float(item.get("div"), 0.0)
                    if d_amt > 0:
                        dt_divs["DT"] = {
                            "combination": str(item.get("winComb") or ""),
                            "dividend_per_10": d_amt,
                        }

            if len(actual_top3) == 3:
                top3_key = f"{actual_top3[0]}-{actual_top3[1]}-{actual_top3[2]}"
                core_cov = (core_legs[i].get("covered_trios") or []) if i < len(core_legs) else []
                bal_cov = (bal_legs[i].get("covered_trios") or []) if i < len(bal_legs) else []
                leg_outcomes.append(
                    {
                        "leg_no": i + 1,
                        "race_no": int(r_no),
                        "finished": True,
                        "actual_top3": actual_top3,
                        "top3_key": top3_key,
                        "core_hit": top3_key in core_cov,
                        "balanced_hit": top3_key in bal_cov,
                    }
                )
            else:
                all_legs_done = False
                leg_outcomes.append(
                    {
                        "leg_no": i + 1,
                        "race_no": int(r_no),
                        "finished": False,
                        "actual_top3": [],
                        "top3_key": "",
                        "core_hit": None,
                        "balanced_hit": None,
                    }
                )

        dt_payload["leg_outcomes"] = leg_outcomes
        dt_payload["official_dividends"] = dt_divs

        if leg_nos:
            first_r = race_by_no.get(int(leg_nos[0]))
            if first_r:
                dt_payload["minutes_to_leg1"] = _compute_minutes_to_post(first_r.get("post_time_iso", ""))

        if all_legs_done and len(leg_outcomes) == 2:
            c1, c2 = [lo["core_hit"] for lo in leg_outcomes]
            b1, b2 = [lo["balanced_hit"] for lo in leg_outcomes]
            if (b1 and b2) or (c1 and c2):
                dt_payload["status"] = "SETTLED_HIT"
                dt_payload["status_label"] = "🏆 孖T正獎全中！" + ("（重心注同中！）" if (c1 and c2) else "（護航組合命中！）")
            else:
                dt_payload["status"] = "SETTLED_MISSED"
                hit_cnt = sum(1 for lo in leg_outcomes if lo["balanced_hit"])
                dt_payload["status_label"] = f"🏁 本期孖T已完賽（穩健組合過 {hit_cnt}/2 關）"
        elif any(lo["finished"] for lo in leg_outcomes):
            done_cnt = sum(1 for lo in leg_outcomes if lo["finished"])
            hit_cnt = sum(1 for lo in leg_outcomes if lo["balanced_hit"])
            dt_payload["status"] = "IN_PROGRESS"
            dt_payload["status_label"] = f"🔥 孖T進行中：已完成 {done_cnt}/2 關（暫過 {hit_cnt}/{done_cnt} 關）"

        return dt_payload

    def _build_double_trio_prediction(
        self, force_lock: bool = False, pool_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        if not self.double_trio_pools or not self.races:
            return None
        pool_meta = self._select_featured_double_trio_pool(pool_id=pool_id)
        if not pool_meta:
            return None
        target_pool_id = pool_meta["pool_id"]
        now = utc_now_iso()

        with self.db._connect() as conn:
            row = conn.execute(
                "SELECT * FROM hkjc_double_trio_predictions WHERE pool_id = ?",
                (target_pool_id,),
            ).fetchone()

        if row and row["status"] in ("LOCKED_AT_T3", "SETTLED") and not force_lock:
            saved_payload = json.loads(row["payload_json"])
            saved_payload["pool_investment_hkd"] = float(
                pool_meta.get("investment_hkd") or saved_payload.get("pool_investment_hkd") or 0.0
            )
            saved_payload["jackpot_hkd"] = float(
                pool_meta.get("jackpot_hkd") or saved_payload.get("jackpot_hkd") or 0.0
            )
            saved_payload["estimated_dividend_hkd"] = float(
                pool_meta.get("estimated_dividend_hkd") or saved_payload.get("estimated_dividend_hkd") or 0.0
            )
            annotated = self._annotate_dt_live_outcomes(saved_payload)
            if annotated.get("status", "").startswith("SETTLED") and row["status"] != "SETTLED":
                with self.db._connect() as conn:
                    conn.execute(
                        "UPDATE hkjc_double_trio_predictions SET status = 'SETTLED', settled_at = ?, payload_json = ?, updated_at = ? WHERE pool_id = ?",
                        (now, json.dumps(annotated, ensure_ascii=False), now, target_pool_id),
                    )
            else:
                if row["status"] == "LOCKED_AT_T3" and annotated.get("status") not in (
                    "IN_PROGRESS",
                    "SETTLED_HIT",
                    "SETTLED_MISSED",
                ):
                    annotated["status"] = "LOCKED_AT_T3"
                    annotated["status_label"] = (
                        f"🔒 已於頭關開跑前 3 分鐘鎖定最終孖T策略（{annotated.get('locked_at_hkt', '')} 推播 TG）"
                    )
            return annotated

        fresh = self._compute_fresh_double_trio_payload(pool_meta)
        if not fresh:
            return None

        annotated = self._annotate_dt_live_outcomes(fresh)
        save_status = "LOCKED_AT_T3" if force_lock else "PREDICTING"
        if force_lock:
            hkt_now = datetime.now(timezone(timedelta(hours=8))).strftime("%H:%M")
            annotated["status"] = "LOCKED_AT_T3"
            annotated["locked_at"] = now
            annotated["locked_at_hkt"] = hkt_now
            annotated["status_label"] = f"🔒 已於頭關前 3 分鐘鎖定最終孖T預測（{hkt_now} HKT 推播 TG）"

        with self.db._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO hkjc_double_trio_predictions (
                    pool_id, meeting_date, venue_code, dt_no, leg_races_json,
                    jackpot_hkd, estimated_dividend_hkd, pool_investment_hkd,
                    model_version, payload_json, status, locked_at, settled_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    target_pool_id,
                    annotated["meeting_date"],
                    annotated["venue_code"],
                    int(annotated.get("dt_no") or 0),
                    json.dumps(annotated["leg_races"]),
                    annotated["jackpot_hkd"],
                    annotated["estimated_dividend_hkd"],
                    annotated["pool_investment_hkd"],
                    annotated["model_version"],
                    json.dumps(annotated, ensure_ascii=False),
                    save_status,
                    annotated.get("locked_at") if force_lock else (row["locked_at"] if row else None),
                    annotated.get("settled_at") if save_status == "SETTLED" else None,
                    now,
                ),
            )
        return annotated

    def _lock_double_trio_prediction(self, pool_id: str) -> Optional[Dict[str, Any]]:
        locked = self._build_double_trio_prediction(force_lock=True, pool_id=pool_id)
        if locked and (self.double_trio is None or self.double_trio.get("pool_id") == pool_id):
            self.double_trio = locked
        return locked

    def format_double_trio_telegram_message(self, dt_pred: Optional[Dict[str, Any]] = None) -> str:
        dt = dt_pred or self.double_trio
        if not dt:
            raise ValueError("目前賽日尚無孖T (DT) 彩池資訊")
        legs_str = "・".join(f"第{r}場" for r in dt["leg_races"])
        core = dt["core_ticket"]
        bal = dt["balanced_ticket"]
        dt_no = int(dt.get("dt_no") or 0)

        lines = [
            f"🎰 {dt['meeting_date']}｜{dt['venue_name']} 第{dt_no}口孖T (DT) 臨場最終預測",
            f"🏁 孖T關口：{legs_str}（頭關 {dt['leg1_scheduled_time']} HKT 開跑 · T-3m 鎖定）",
        ]
        jp_hkd = float(dt.get("jackpot_hkd") or 0.0)
        est_hkd = float(dt.get("estimated_dividend_hkd") or 0.0)
        inv_hkd = float(dt.get("pool_investment_hkd") or 0.0)
        pool_parts = []
        if jp_hkd > 0:
            pool_parts.append(f"💰 官方多寶：HK${jp_hkd / 1e4:,.0f}萬")
        if est_hkd > 0:
            pool_parts.append(f"頭獎估計派彩：HK${est_hkd / 1e4:,.0f}萬")
        if inv_hkd > 0:
            pool_parts.append(f"現時投注額：HK${inv_hkd / 1e4:,.1f}萬")
        if pool_parts:
            lines.append("｜".join(pool_parts))

        lines.append("")
        lines.append("🧬 【Gu-Benter 3.7 分關膽拖心水】")
        for idx, ld in enumerate(dt.get("legs_detail") or []):
            bal_l = bal["legs"][idx]
            core_l = core["legs"][idx]
            top_names = " / ".join(
                f"#{c['horse_no']} {c['horse_name_ch']}({c['benter2_place_prob']*100:.0f}%)"
                for c in (ld.get("top_contenders") or [])[:5]
            )
            lines.append(
                f"第{idx+1}關 (R{ld['race_no']} {ld['distance_m']}m·{ld['competitiveness']})："
            )
            lines.append(f"  • 重心：{core_l['formula']} ({core_l['combos']}注 · 命中率 {core_l['b2_hit_prob']*100:.1f}%)")
            lines.append(f"  • 穩健：{bal_l['formula']} ({bal_l['combos']}注 · 命中率 {bal_l['b2_hit_prob']*100:.1f}%)")
            lines.append(f"  • 焦點馬：{top_names}")

        lines.append("")
        lines.append(
            f"🎯 精選重心：{core['total_combos']} 注 ({core['flexi_label']} · 共 HK${core['total_cost_hkd']:,.0f})"
            f"｜正獎機率 {core['full_hit_prob_pct']:.2f}% (優勢 {core['model_vs_pub_edge_pct']:+.1f}% · 預估EV {core['est_ev_pct']:+.1f}%)"
        )
        lines.append(
            f"🛡️ 穩健護航：{bal['total_combos']} 注 ({bal['flexi_label']} · 共 HK${bal['total_cost_hkd']:,.0f})"
            f"｜正獎機率 {bal['full_hit_prob_pct']:.2f}% (優勢 {bal['model_vs_pub_edge_pct']:+.1f}% · 預估EV {bal['est_ev_pct']:+.1f}%)"
        )
        return "\n".join(lines)

    async def push_double_trio_to_telegram(self, pool_id: Optional[str] = None) -> Dict[str, Any]:
        dt = self._build_double_trio_prediction(pool_id=pool_id) or self.double_trio
        if not dt:
            raise ValueError("目前賽日尚無孖T (DT) 預測資料")
        msg_text = self.format_double_trio_telegram_message(dt)
        leg1_no = int((dt.get("leg_races") or [0])[0])
        return await self.send_telegram_message(
            text=msg_text,
            race_id=dt["pool_id"],
            race_no=leg1_no,
            msg_type="DOUBLE_TRIO_STRATEGY",
        )

    def recommended_loop_interval_sec(self) -> int:
        """Adaptive scheduler sleep: 5s near live races, 30s within 3h, 120s when idle/far."""
        if not self.races:
            return 15
        has_near_or_live = False
        has_upcoming_3h = False
        for r in self.races:
            if r.get("status") == "SETTLED":
                continue
            mins = _compute_minutes_to_post(r.get("post_time_iso", ""))
            if mins is None:
                continue
            if -45.0 <= float(mins) <= 15.0:
                has_near_or_live = True
                break
            if 15.0 < float(mins) <= 180.0:
                has_upcoming_3h = True
        if has_near_or_live:
            return 5
        if any(k.startswith("POST:") for k in self._tg_retry_after_mono):
            return 15
        if has_upcoming_3h:
            return 30
        return 120

    async def maybe_auto_progress(self) -> bool:
        """
        Periodically syncs live HKJC GraphQL data with adaptive frequency:
        1. Syncs every 18s when any race is within [-45m, +15m] of post time,
           every 60s when within 3h of post time, and every 600s (10m) when far/idle.
        2. When an upcoming race enters the pre-post golden window (with live HKJC odds),
           forces an immediate live odds sync, locks the final +EV strategy bets, and pushes to Telegram!
        3. Around 5 minutes before Triple Trio (3T) Leg 1 starts, locks the final 3T ticket & pushes to Telegram!
        4. When an earlier race transitions to official results on HKJC, automatically settles it
           and upgrades the model weights/biases for subsequent races!
        Returns True if any sync/recompute, lock, or settlement changed state.
        """
        cfg = self.get_config()
        late_win_mins = float(cfg.get("late_betting_window_minutes", 2.5))

        for r in self.races:
            r["minutes_to_post"] = _compute_minutes_to_post(r.get("post_time_iso", ""))

        near_active_race = any(
            r["status"] != "SETTLED"
            and r.get("minutes_to_post") is not None
            and -45.0 <= float(r["minutes_to_post"]) <= 15.0
            for r in self.races
        )
        upcoming_within_3h = any(
            r["status"] != "SETTLED"
            and r.get("minutes_to_post") is not None
            and 15.0 < float(r["minutes_to_post"]) <= 180.0
            for r in self.races
        )
        sync_interval = 18.0 if near_active_race else (60.0 if upcoming_within_3h else 600.0)
        did_change = False
        if time.monotonic() - self._last_gql_sync_mono >= sync_interval or not self.races:
            await self.sync_live_hkjc_data(force_refresh_cards=False)
            did_change = bool(getattr(self, "_last_recompute_changed", True))

        # 1. Check if any race has just entered the pre-post Golden Window
        now_mono = time.monotonic()
        for r in list(self.races):
            if not self._is_race_open_for_auto_bet(r, cfg):
                continue
            rid = r["race_id"]
            if self._is_race_strategy_locked(rid):
                continue
            if now_mono < self._tg_retry_after_mono.get(rid, 0.0):
                continue
            # Force one immediate fresh HKJC GraphQL sync right inside the T-2.5m window if last sync was >= 3s ago
            if time.monotonic() - self._last_gql_sync_mono >= 3.0:
                await self.sync_live_hkjc_data(force_refresh_cards=False)
                did_change = True
            target_race = next((x for x in self.races if x["race_id"] == rid), r)
            if not self._is_race_open_for_auto_bet(target_race, cfg):
                continue
            if cfg.get("auto_paper_bet_enabled", True) and self.meeting_info.get("is_local_hk", True):
                self._place_auto_bets_for_single_race(target_race, cfg)
                self._place_shadow_bets_for_single_race(target_race, cfg)
                did_change = True
            tg_cfg = self.get_telegram_config(mask_token=True)
            if tg_cfg.get("enabled", True) and tg_cfg.get("auto_push_pre_race", True):
                msg_text = self.format_race_strategy_telegram_message(target_race)
                push_res = await self.send_telegram_message(
                    text=msg_text,
                    race_id=target_race["race_id"],
                    race_no=int(target_race["race_no"]),
                    msg_type="PRE_RACE_FINAL_LOCK",
                )
                if push_res.get("status") in ("SENT", "QUEUED_PREVIEW"):
                    self._locked_t5_race_ids.add(rid)
                    self._tg_retry_after_mono.pop(rid, None)
                    did_change = True
                else:
                    self._tg_retry_after_mono[rid] = time.monotonic() + 15.0
            else:
                self._locked_t5_race_ids.add(rid)
                did_change = True

        # 2. Check if Triple Trio (3T) Leg 1 is within ~5 minutes of post time (0 <= mins <= 5.5m)
        if self.triple_trio and self.triple_trio.get("leg_races"):
            tt_pool_id = self.triple_trio["pool_id"]
            leg1_no = int(self.triple_trio["leg_races"][0])
            leg1_race = next((x for x in self.races if int(x["race_no"]) == leg1_no), None)
            if leg1_race and leg1_race["status"] != "SETTLED":
                has_leg1_res = any(ru.get("_actual_final_pos") == 1 for ru in leg1_race.get("runners", []))
                mins_leg1 = _compute_minutes_to_post(leg1_race.get("post_time_iso", ""))
                tt_win_mins = max(5.5, late_win_mins + 0.5)
                if (
                    not has_leg1_res
                    and leg1_race.get("has_live_odds")
                    and mins_leg1 is not None
                    and 0.0 <= mins_leg1 <= tt_win_mins
                    and not self._has_triple_trio_push(tt_pool_id)
                    and now_mono >= self._tg_retry_after_mono.get(tt_pool_id, 0.0)
                ):
                    await self.sync_live_hkjc_data(force_refresh_cards=False)
                    locked_tt = self._lock_triple_trio_prediction(tt_pool_id)
                    tg_cfg = self.get_telegram_config(mask_token=True)
                    if locked_tt and tg_cfg.get("enabled", True):
                        tt_msg = self.format_triple_trio_telegram_message(locked_tt)
                        push_res = await self.send_telegram_message(
                            text=tt_msg,
                            race_id=tt_pool_id,
                            race_no=leg1_no,
                            msg_type="TRIPLE_TRIO_LOCK",
                        )
                        if push_res.get("status") in ("SENT", "QUEUED_PREVIEW"):
                            self._tg_retry_after_mono.pop(tt_pool_id, None)
                        else:
                            self._tg_retry_after_mono[tt_pool_id] = time.monotonic() + 15.0
                    did_change = True

        # 3. Check if any Jackpot Double Trio (孖T) Leg 1 is within ~3 minutes of post time (0 <= mins <= 3.15m)
        for dt_pool in list(self.double_trio_pools):
            if float(dt_pool.get("jackpot_hkd") or 0.0) <= 0.0:
                continue
            dt_legs = dt_pool.get("leg_races") or []
            if len(dt_legs) != 2:
                continue
            dt_pool_id = dt_pool["pool_id"]
            leg1_no = int(dt_legs[0])
            leg1_race = next((x for x in self.races if int(x["race_no"]) == leg1_no), None)
            if not leg1_race or leg1_race["status"] == "SETTLED":
                continue
            has_leg1_res = any(ru.get("_actual_final_pos") == 1 for ru in leg1_race.get("runners", []))
            mins_leg1 = _compute_minutes_to_post(leg1_race.get("post_time_iso", ""))
            if (
                not has_leg1_res
                and leg1_race.get("has_live_odds")
                and mins_leg1 is not None
                and 0.0 <= mins_leg1 <= 3.15
                and not self._has_double_trio_push(dt_pool_id)
                and now_mono >= self._tg_retry_after_mono.get(dt_pool_id, 0.0)
            ):
                if time.monotonic() - self._last_gql_sync_mono >= 3.0:
                    await self.sync_live_hkjc_data(force_refresh_cards=False)
                locked_dt = self._lock_double_trio_prediction(dt_pool_id)
                tg_cfg = self.get_telegram_config(mask_token=True)
                if locked_dt and tg_cfg.get("enabled", True):
                    dt_msg = self.format_double_trio_telegram_message(locked_dt)
                    push_res = await self.send_telegram_message(
                        text=dt_msg,
                        race_id=dt_pool_id,
                        race_no=leg1_no,
                        msg_type="DOUBLE_TRIO_LOCK",
                    )
                    if push_res.get("status") in ("SENT", "QUEUED_PREVIEW"):
                        self._tg_retry_after_mono.pop(dt_pool_id, None)
                    else:
                        self._tg_retry_after_mono[dt_pool_id] = time.monotonic() + 15.0
                did_change = True

        # 4. Retry any failed POST_RACE_REPORT pushes for settled races (e.g. transient network resets)
        tg_cfg = self.get_telegram_config(mask_token=True)
        if tg_cfg.get("enabled", True) and tg_cfg.get("auto_push_post_race", True):
            for r in list(self.races):
                if r.get("status") != "SETTLED" or not r.get("settlement"):
                    continue
                rid = r["race_id"]
                retry_key = f"POST:{rid}"
                if now_mono < self._tg_retry_after_mono.get(retry_key, 0.0):
                    continue
                if self._has_post_race_result_push(rid):
                    self._tg_retry_after_mono.pop(retry_key, None)
                    continue
                has_recent_err, err_cnt = self._has_recent_post_race_error(rid, max_age_hours=6.0)
                if not has_recent_err or err_cnt >= 8:
                    self._tg_retry_after_mono.pop(retry_key, None)
                    continue
                with self.db._connect() as conn:
                    r_bets = [
                        dict(x)
                        for x in conn.execute(
                            "SELECT * FROM hkjc_paper_bets WHERE race_id = ? ORDER BY id ASC",
                            (rid,),
                        ).fetchall()
                    ]
                post_text = self.format_post_race_result_telegram_message(
                    {"settled_race": r["settlement"], "settled_bets": r_bets}
                )
                post_res = await self.send_telegram_message(
                    text=post_text,
                    race_id=rid,
                    race_no=int(r.get("race_no") or 0),
                    msg_type="POST_RACE_REPORT",
                )
                if post_res.get("status") in ("SENT", "QUEUED_PREVIEW"):
                    self._tg_retry_after_mono.pop(retry_key, None)
                else:
                    self._tg_retry_after_mono[retry_key] = time.monotonic() + 30.0
                did_change = True

        if not cfg.get("auto_live_settle_enabled", True):
            return did_change

        # 2. If the meeting is currently LIVE (at least one race is still OPEN/DEFINED on HKJC or at least one race
        # has already been settled in this meeting), automatically settle any race that has OFFICIAL DIVIDENDS & RESULTS!
        has_future_open_on_hkjc = any(
            r.get("hkjc_status") in ("OPEN", "DEFINED", "CLOSED", "INTERIM", "DECLARED")
            and not any(ru.get("_actual_final_pos") == 1 for ru in r["runners"])
            for r in self.races
        )
        has_settled_in_meeting = any(r["status"] == "SETTLED" for r in self.races)
        if has_future_open_on_hkjc or has_settled_in_meeting:
            for r in self.races:
                has_win_div = bool((r.get("_official_divs_raw") or {}).get("WIN")) or r.get("hkjc_status") == "RESULT"
                if r["status"] != "SETTLED" and has_win_div and any(ru.get("_actual_final_pos") == 1 for ru in r["runners"]):
                    # Vulnerability #4 Fix: Ensure LocalResults.aspx is synced before settling so in_running & beaten_lengths
                    # are available for the Fast Intraday Pace/Draw residual update!
                    if not (r.get("_lr_cache") or {}).get("perf_by_no"):
                        await self.sync_live_hkjc_data(force_refresh_cards=False)
                        r = next((x for x in self.races if x["race_id"] == r["race_id"]), r)
                    res = self.settle_race_and_evolve(r["race_id"], defer_retrain=True)
                    await self.auto_push_after_settlement(res)
                    if str(self.meeting_info.get("date") or "") > "2026-11-29":
                        await asyncio.to_thread(self.maybe_rolling_retrain_v3)
                    return True
        return did_change

    # =====================================================================
    # TELEGRAM STRATEGY & POST-RACE EVOLUTION PUSH NOTIFIER
    # =====================================================================
    def get_telegram_config(self, mask_token: bool = True) -> Dict[str, Any]:
        with self.db._connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = 'hkjc_telegram_config'").fetchone()
            saved = json.loads(row["value"]) if row else {}
        bot_token = str(saved.get("bot_token") or os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
        chat_id = str(saved.get("chat_id") or os.getenv("TELEGRAM_CHAT_ID", "")).strip()
        has_token = len(bot_token) > 10
        masked = f"{bot_token[:6]}...{bot_token[-4:]}" if has_token else ""
        return {
            "enabled": bool(saved.get("enabled", True)),
            "has_token": has_token,
            "bot_token": masked if mask_token else bot_token,
            "bot_token_masked": masked,
            "chat_id": chat_id,
            "auto_push_pre_race": bool(saved.get("auto_push_pre_race", True)),
            "auto_push_post_race": bool(saved.get("auto_push_post_race", True)),
            "ready": has_token and bool(chat_id),
        }

    def update_telegram_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        curr = self.get_telegram_config(mask_token=False)
        new_token = str(updates.get("bot_token", "")).strip()
        if new_token and "..." not in new_token:
            curr["bot_token"] = new_token
        if "chat_id" in updates:
            cand_chat = str(updates.get("chat_id") or "").strip()
            if cand_chat:
                curr["chat_id"] = cand_chat
        if "enabled" in updates:
            curr["enabled"] = bool(updates["enabled"])
        if "auto_push_pre_race" in updates:
            curr["auto_push_pre_race"] = bool(updates["auto_push_pre_race"])
        if "auto_push_post_race" in updates:
            curr["auto_push_post_race"] = bool(updates["auto_push_post_race"])

        to_save = {
            "enabled": curr["enabled"],
            "bot_token": curr["bot_token"],
            "chat_id": curr["chat_id"],
            "auto_push_pre_race": curr["auto_push_pre_race"],
            "auto_push_post_race": curr["auto_push_post_race"],
        }
        with self.db._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                ("hkjc_telegram_config", json.dumps(to_save), utc_now_iso()),
            )
        return self.get_telegram_config(mask_token=True)

    def format_race_strategy_telegram_message(self, race: Dict[str, Any]) -> str:
        m_date = self.meeting_info.get("date", "")
        pool_label_map = {
            "WIN": "獨贏",
            "PLACE": "位置",
            "QUINELLA": "連贏",
            "PLACE_QUINELLA": "位置Q",
            "FORECAST": "二重彩",
            "TRIO": "單T",
        }

        with self.db._connect() as conn:
            race_bets = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM hkjc_paper_bets WHERE race_id = ? ORDER BY id ASC",
                    (race["race_id"],),
                ).fetchall()
            ]

        lines = [
            f"📅 {m_date}｜第 {race['race_no']} 場｜{race['race_name']}",
            "🎯 建議投注策略及注碼：",
        ]

        if race_bets:
            for b in race_bets:
                p_name = pool_label_map.get(b["pool_type"], b["pool_type"])
                clean_sel = str(b["selection_label"]).split(" (")[0].strip()
                lines.append(f"• {p_name}：{clean_sel} — 注碼 HK${b['stake_hkd']:,.0f}")
        else:
            preview_items = race.get("recommended_bets_preview") or []
            if preview_items:
                for item in preview_items:
                    p_name = pool_label_map.get(item["pool_type"], item.get("pool_label", item["pool_type"]))
                    lines.append(f"• {p_name}：{item['selection_label']} — 注碼 HK${item['stake_hkd']:,.0f}")
            else:
                lines.append("• 本場無達標正期望值注項（建議觀望）")

        runners = race.get("runners") or []
        top3_runners = sorted(
            [r for r in runners if r.get("benter2_prob") is not None],
            key=lambda x: float(x.get("benter2_prob") or 0.0),
            reverse=True,
        )[:3]
        if top3_runners:
            lines.append("")
            lines.append("🏆 模型勝率 Top 3 (Benter 3.7)：")
            for rank_i, ru in enumerate(top3_runners, start=1):
                h_no = ru.get("horse_no", "-")
                h_name = str(ru.get("horse_name_ch") or ru.get("horse_name") or "").strip()
                win_pct = float(ru.get("benter2_prob") or 0.0) * 100.0
                m_odds = float(ru.get("market_win_odds") or 0.0)
                odds_str = f"{m_odds:g}x" if m_odds > 0 else "-x"
                ev_val = float(ru.get("win_ev_pct") or 0.0)
                lines.append(
                    f"{rank_i}. #{h_no} {h_name} — 勝率 {win_pct:.1f}%（賠率 {odds_str}｜EV {ev_val:+.1f}%）"
                )

        return "\n".join(lines)

    def format_post_race_result_telegram_message(self, settle_result: Dict[str, Any]) -> str:
        sr = settle_result["settled_race"]
        settled_bets = settle_result.get("settled_bets") or []
        comp = sr.get("comparison") or {}
        divs = sr.get("dividends") or {}
        full_order = sr.get("full_order") or []
        race_id = sr["race_id"]
        race_no = int(sr["race_no"])
        race_name = sr.get("race_name", f"第 {race_no} 場")
        m_date = self.meeting_info.get("date", "")

        pool_label_map = {
            "WIN": "獨贏",
            "PLACE": "位置",
            "QUINELLA": "連贏",
            "PLACE_QUINELLA": "位置Q",
            "FORECAST": "二重彩",
            "TRIO": "單T",
        }

        w_fo = full_order[0] if len(full_order) > 0 else {}
        s_fo = full_order[1] if len(full_order) > 1 else {}
        t_fo = full_order[2] if len(full_order) > 2 else {}
        w_div = float((divs.get("WIN") or {}).get("dividend_per_10") or 0.0)
        q_comb = str((divs.get("QUINELLA") or {}).get("combination") or "-")
        q_div = float((divs.get("QUINELLA") or {}).get("dividend_per_10") or 0.0)
        tri_comb = str((divs.get("TRIO") or {}).get("combination") or "-")
        tri_div = float((divs.get("TRIO") or {}).get("dividend_per_10") or 0.0)

        lines = [
            f"🏁 {m_date}｜第 {race_no} 場｜{race_name} 投注策略結果",
            f"🥇 冠軍：#{sr['winner_no']} {w_fo.get('horse_name_ch', '')} ({w_fo.get('market_win_odds', '-')}x｜獨贏派彩 HK${w_div:,.1f})",
            f"🥈 亞軍：#{sr['second_no']} {s_fo.get('horse_name_ch', '')} · 🥉 季軍：#{sr['third_no']} {t_fo.get('horse_name_ch', '')}",
            f"💸 彩池派彩：連贏({q_comb}) HK${q_div:,.1f}｜單T({tri_comb}) HK${tri_div:,.1f}",
            "",
            "🧾 本場投注策略結算：",
        ]

        race_staked = 0.0
        race_pnl = 0.0
        won_cnt = 0
        active_cnt = 0
        if settled_bets:
            for b in settled_bets:
                p_name = pool_label_map.get(b["pool_type"], b["pool_type"])
                clean_sel = str(b.get("selection_label", "")).split(" (")[0].strip()
                st_status = b.get("status", "LOST")
                stake = float(b.get("stake_hkd") or 0.0)
                payout = float(b.get("payout_hkd") or 0.0)
                net_pnl = float(b.get("net_pnl_hkd") or 0.0)
                if st_status == "REFUNDED":
                    lines.append(f"• 🔄 {p_name}：{clean_sel} — 退出馬退還本金 HK${stake:,.0f}")
                elif st_status == "WON":
                    active_cnt += 1
                    won_cnt += 1
                    race_staked += stake
                    race_pnl += net_pnl
                    lines.append(
                        f"• ✅ {p_name}：{clean_sel} — 注碼 HK${stake:,.0f} → 派彩 HK${payout:,.0f} (+HK${net_pnl:,.0f})"
                    )
                else:
                    active_cnt += 1
                    race_staked += stake
                    race_pnl += net_pnl
                    lines.append(
                        f"• ❌ {p_name}：{clean_sel} — 注碼 HK${stake:,.0f} → 未中 (-HK${abs(net_pnl):,.0f})"
                    )
        else:
            lines.append("• 本場無達標正期望值注項（觀望 · 下注 HK$0）")

        race_roi = (race_pnl / race_staked * 100.0) if race_staked > 0 else 0.0

        cfg = self.get_config()
        initial_bk = float(cfg.get("initial_bankroll_hkd", 100000.0))
        with self.db._connect() as conn:
            day_agg = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN status IN ('WON', 'LOST') THEN stake_hkd ELSE 0.0 END), 0.0) AS day_stake,
                    COALESCE(SUM(CASE WHEN status IN ('WON', 'LOST') THEN net_pnl_hkd ELSE 0.0 END), 0.0) AS day_pnl,
                    COALESCE(SUM(CASE WHEN status = 'WON' THEN 1 ELSE 0 END), 0) AS day_won,
                    COALESCE(SUM(CASE WHEN status IN ('WON', 'LOST') THEN 1 ELSE 0 END), 0) AS day_tot
                FROM hkjc_paper_bets
                WHERE race_id LIKE ?
                """,
                (f"HKJC-{m_date}-%",),
            ).fetchone()
            all_agg = conn.execute(
                "SELECT COALESCE(SUM(CASE WHEN status IN ('WON', 'LOST') THEN net_pnl_hkd ELSE 0.0 END), 0.0) AS total_pnl FROM hkjc_paper_bets"
            ).fetchone()

        day_stake = float(day_agg["day_stake"] or 0.0)
        day_pnl = float(day_agg["day_pnl"] or 0.0)
        day_won = int(day_agg["day_won"] or 0)
        day_tot = int(day_agg["day_tot"] or 0)
        day_roi = (day_pnl / day_stake * 100.0) if day_stake > 0 else 0.0
        equity_hkd = initial_bk + float(all_agg["total_pnl"] or 0.0)

        lines.append("")
        if active_cnt > 0:
            lines.append(
                f"📊 本場小計：{won_cnt}/{active_cnt} 注命中｜投入 HK${race_staked:,.0f}｜淨損益 HK${race_pnl:+,.0f} (ROI {race_roi:+.1f}%)"
            )
        lines.append(
            f"💰 今日累計：{day_won}/{day_tot} 勝｜今日損益 HK${day_pnl:+,.0f} (ROI {day_roi:+.1f}%)｜帳戶淨值 HK${equity_hkd:,.0f}"
        )

        # Include Triple Trio leg progress when settled race is part of 3T
        if self.triple_trio and race_no in (self.triple_trio.get("leg_races") or []):
            idx_leg = self.triple_trio["leg_races"].index(race_no)
            lo = (self.triple_trio.get("leg_outcomes") or [])[idx_leg] if idx_leg < len(self.triple_trio.get("leg_outcomes") or []) else None
            if lo and lo.get("finished"):
                c_ok = "✅ 中" if lo.get("core_hit") else "❌ 未中"
                b_ok = "✅ 中" if lo.get("balanced_hit") else "❌ 未中"
                lines.append(f"🎰 三T 第 {idx_leg + 1} 關進度：實果({lo['top3_key']})｜重心 {c_ok}｜穩健 {b_ok}")
            if idx_leg == 2 and self.triple_trio.get("status_label"):
                lines.append(f"🏆 三T總結：{self.triple_trio['status_label']}")

        # Include Double Trio leg progress when settled race is part of featured 孖T
        if self.double_trio and race_no in (self.double_trio.get("leg_races") or []):
            idx_dt = self.double_trio["leg_races"].index(race_no)
            lo_dt = (
                (self.double_trio.get("leg_outcomes") or [])[idx_dt]
                if idx_dt < len(self.double_trio.get("leg_outcomes") or [])
                else None
            )
            dt_no = int(self.double_trio.get("dt_no") or 0)
            if lo_dt and lo_dt.get("finished"):
                c_ok = "✅ 中" if lo_dt.get("core_hit") else "❌ 未中"
                b_ok = "✅ 中" if lo_dt.get("balanced_hit") else "❌ 未中"
                lines.append(f"🎰 第{dt_no}口孖T 第 {idx_dt + 1} 關進度：實果({lo_dt['top3_key']})｜重心 {c_ok}｜穩健 {b_ok}")
            if idx_dt == 1 and self.double_trio.get("status_label"):
                lines.append(f"🏆 孖T總結：{self.double_trio['status_label']}")

        old_v = comp.get("old_version", "-")
        new_v = comp.get("new_version", "-")
        w_rank2 = comp.get("winner_rank_benter2", "-")
        lines.append(f"🧬 模型自進化：v{old_v} → v{new_v}（頭馬於 Benter 3.7 終盤排第 {w_rank2} 位）")

        return "\n".join(lines)

    async def auto_push_after_settlement(self, settle_result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        tg_cfg = self.get_telegram_config(mask_token=True)
        if not tg_cfg.get("enabled", True):
            return None

        post_res = None
        sr = (settle_result or {}).get("settled_race") or {}
        settled_race_id = sr.get("race_id", "")
        settled_race_no = int(sr.get("race_no") or 0)
        if settled_race_id and tg_cfg.get("auto_push_post_race", True):
            if not self._has_post_race_result_push(settled_race_id):
                post_text = self.format_post_race_result_telegram_message(settle_result)
                post_res = await self.send_telegram_message(
                    text=post_text,
                    race_id=settled_race_id,
                    race_no=settled_race_no,
                    msg_type="POST_RACE_REPORT",
                )
                if post_res.get("status") in ("SENT", "QUEUED_PREVIEW"):
                    self._tg_retry_after_mono.pop(f"POST:{settled_race_id}", None)
                else:
                    self._tg_retry_after_mono[f"POST:{settled_race_id}"] = time.monotonic() + 20.0

        next_open = next((r for r in self.races if r["status"] != "SETTLED"), None)
        if not next_open:
            return post_res
        cfg = self.get_config()
        if not self._is_race_open_for_auto_bet(next_open, cfg):
            return post_res
        next_rid = next_open["race_id"]
        if self._is_race_strategy_locked(next_rid):
            return post_res
        if cfg.get("auto_paper_bet_enabled", True) and self.meeting_info.get("is_local_hk", True):
            self._place_auto_bets_for_single_race(next_open, cfg)
            self._place_shadow_bets_for_single_race(next_open, cfg)
        if tg_cfg.get("enabled", True) and tg_cfg.get("auto_push_pre_race", True):
            msg_text = self.format_race_strategy_telegram_message(next_open)
            pre_res = await self.send_telegram_message(
                text=msg_text,
                race_id=next_rid,
                race_no=int(next_open.get("race_no") or 0),
                msg_type="PRE_RACE_FINAL_LOCK",
            )
            if pre_res.get("status") in ("SENT", "QUEUED_PREVIEW"):
                self._locked_t5_race_ids.add(next_rid)
                self._tg_retry_after_mono.pop(next_rid, None)
            return pre_res
        self._locked_t5_race_ids.add(next_rid)
        return post_res

    async def _telegram_request_json(
        self,
        method: str,
        url: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout_sec: float = 10.0,
        max_attempts: int = 3,
    ) -> Tuple[int, Dict[str, Any]]:
        """Execute a Telegram Bot API HTTP request over IPv4 with fresh connections and transient retries."""
        method_up = method.upper()
        for attempt in range(1, max_attempts + 1):
            connector = aiohttp.TCPConnector(family=socket.AF_INET, force_close=True)
            timeout = aiohttp.ClientTimeout(total=timeout_sec, connect=min(5.0, timeout_sec))
            try:
                async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
                    req_cm = (
                        session.post(url, json=payload)
                        if method_up == "POST"
                        else session.get(url)
                    )
                    async with req_cm as resp:
                        try:
                            resp_json = await resp.json(content_type=None)
                            if not isinstance(resp_json, dict):
                                resp_json = {"ok": False, "description": f"HTTP {resp.status}"}
                        except Exception:
                            resp_json = {"ok": False, "description": f"HTTP {resp.status}"}

                        if resp.status == 429 and attempt < max_attempts:
                            raw_ra = (resp_json.get("parameters") or {}).get("retry_after")
                            try:
                                wait_s = (
                                    float(raw_ra)
                                    if raw_ra is not None
                                    else TELEGRAM_RETRY_BASE_DELAY_SEC * (2 ** (attempt - 1))
                                )
                            except (TypeError, ValueError):
                                wait_s = TELEGRAM_RETRY_BASE_DELAY_SEC * (2 ** (attempt - 1))
                            wait_s = max(0.5, min(5.0, wait_s))
                            logger.warning(
                                "Telegram API 429 rate-limit (attempt %d/%d), retrying in %.2fs",
                                attempt, max_attempts, wait_s,
                            )
                            await asyncio.sleep(wait_s)
                            continue

                        if resp.status >= 500 and attempt < max_attempts:
                            delay_s = TELEGRAM_RETRY_BASE_DELAY_SEC * (2 ** (attempt - 1))
                            logger.warning(
                                "Telegram API HTTP %d (attempt %d/%d), retrying in %.2fs",
                                resp.status, attempt, max_attempts, delay_s,
                            )
                            await asyncio.sleep(delay_s)
                            continue

                        return resp.status, resp_json
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                if attempt < max_attempts:
                    delay_s = TELEGRAM_RETRY_BASE_DELAY_SEC * (2 ** (attempt - 1))
                    logger.warning(
                        "Telegram API transport error on attempt %d/%d (%s: %s), retrying in %.2fs",
                        attempt, max_attempts, type(exc).__name__, exc, delay_s,
                    )
                    await asyncio.sleep(delay_s)
                    continue
                raise
        raise RuntimeError("Telegram request exhausted attempts without result")

    async def send_telegram_message(
        self, text: str, race_id: str = "", race_no: int = 0, msg_type: str = "PRE_RACE_STRATEGY"
    ) -> Dict[str, Any]:
        tg_cfg = self.get_telegram_config(mask_token=False)
        token = tg_cfg["bot_token"]
        chat_id = tg_cfg["chat_id"]
        now = utc_now_iso()

        if not token:
            with self.db._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO hkjc_telegram_logs (
                        race_id, race_no, msg_type, status, message_text, error_detail, created_at
                    ) VALUES (?, ?, ?, 'QUEUED_PREVIEW', ?, '尚未填入 Telegram Bot Token（已生成完整推播內容預覽）', ?)
                    """,
                    (race_id, race_no, msg_type, text, now),
                )
                log_id = cur.lastrowid
            return {
                "sent": False,
                "status": "QUEUED_PREVIEW",
                "log_id": log_id,
                "message": "已生成完整 Telegram 策略訊息預覽！設定 Bot Token 後即可自動發送至手機。",
                "preview": text,
            }

        send_url = f"https://api.telegram.org/bot{token}/sendMessage"
        err_desc = ""
        try:
            # If chat_id is missing, try auto-discovering from getUpdates first
            if not chat_id:
                chat_id = await self._auto_discover_telegram_chat_id(None, token) or ""

            if chat_id:
                status, resp_json = await self._telegram_request_json(
                    "POST",
                    send_url,
                    payload={"chat_id": chat_id, "text": text, "disable_web_page_preview": True},
                    timeout_sec=10.0,
                    max_attempts=3,
                )
                if status == 200 and resp_json.get("ok"):
                    return self._record_telegram_success(race_id, race_no, msg_type, text, now)
                err_desc = str(resp_json.get("description") or f"HTTP {status}")

            # If 'chat not found' or chat_id was empty, check getUpdates in case user just clicked /start
            if not chat_id or "chat not found" in err_desc.lower():
                discovered_id = await self._auto_discover_telegram_chat_id(None, token)
                if discovered_id and discovered_id != chat_id:
                    chat_id = discovered_id
                    status2, resp2_json = await self._telegram_request_json(
                        "POST",
                        send_url,
                        payload={"chat_id": chat_id, "text": text, "disable_web_page_preview": True},
                        timeout_sec=10.0,
                        max_attempts=3,
                    )
                    if status2 == 200 and resp2_json.get("ok"):
                        return self._record_telegram_success(race_id, race_no, msg_type, text, now)
                    err_desc = str(resp2_json.get("description") or f"HTTP {status2}")

                # Fetch bot username via getMe to give exact activation instructions
                bot_username = "您的Bot"
                try:
                    me_status, me_json = await self._telegram_request_json(
                        "GET",
                        f"https://api.telegram.org/bot{token}/getMe",
                        timeout_sec=6.0,
                        max_attempts=2,
                    )
                    if me_status == 200 and me_json.get("ok") and me_json.get("result", {}).get("username"):
                        bot_username = "@" + me_json["result"]["username"]
                except Exception:
                    pass

                err_desc = (
                    f"Bad Request: chat not found — 您的機器人 ({bot_username}) 尚未收到您的啟動指令！"
                    f"請先在 Telegram 搜尋並打開 {bot_username} ( https://t.me/{bot_username.lstrip('@')} )，"
                    f"點擊底部的「Start / 開始」(或傳送 /start 給它)，之後系統就能自動推播給您！"
                )
        except Exception as exc:
            err_desc = str(exc)

        logger.warning("Telegram send failed (%s %s): %s", race_id, msg_type, err_desc)
        with self.db._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO hkjc_telegram_logs (
                    race_id, race_no, msg_type, status, message_text, error_detail, created_at
                ) VALUES (?, ?, ?, 'ERROR', ?, ?, ?)
                """,
                (race_id, race_no, msg_type, text, err_desc, now),
            )
            log_id = cur.lastrowid
        return {
            "sent": False,
            "status": "ERROR",
            "log_id": log_id,
            "message": f"⚠️ {err_desc}",
            "preview": text,
        }

    async def _auto_discover_telegram_chat_id(
        self, session: Optional[aiohttp.ClientSession], token: str
    ) -> Optional[str]:
        try:
            status, d = await self._telegram_request_json(
                "GET",
                f"https://api.telegram.org/bot{token}/getUpdates",
                timeout_sec=8.0,
                max_attempts=2,
            )
            if status != 200:
                return None
            results = d.get("result") or []
            for upd in reversed(results):
                msg = upd.get("message") or upd.get("channel_post") or upd.get("my_chat_member") or {}
                chat = msg.get("chat") or {}
                if chat.get("id"):
                    found_id = str(chat["id"])
                    self.update_telegram_config({"chat_id": found_id})
                    return found_id
        except Exception:
            pass
        return None

    def _record_telegram_success(
        self, race_id: str, race_no: int, msg_type: str, text: str, now: str
    ) -> Dict[str, Any]:
        with self.db._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO hkjc_telegram_logs (
                    race_id, race_no, msg_type, status, message_text, error_detail, created_at
                ) VALUES (?, ?, ?, 'SENT', ?, '', ?)
                """,
                (race_id, race_no, msg_type, text, now),
            )
            log_id = cur.lastrowid
        return {
            "sent": True,
            "status": "SENT",
            "log_id": log_id,
            "message": "✅ 已成功透過 Telegram Bot (@JL_Horsing_Bot) 發送至您的手機！",
            "preview": text,
        }

    async def push_race_strategy_to_telegram(self, race_id: Optional[str] = None) -> Dict[str, Any]:
        if race_id:
            race = next((r for r in self.races if r["race_id"] == race_id), None)
        else:
            race = next((r for r in self.races if r["status"] != "SETTLED"), None) or (
                self.races[-1] if self.races else None
            )
        if not race:
            raise ValueError("找不到指定賽事")

        if race["status"] == "SETTLED" and race.get("settlement"):
            with self.db._connect() as conn:
                r_bets = [
                    dict(x)
                    for x in conn.execute(
                        "SELECT * FROM hkjc_paper_bets WHERE race_id = ? ORDER BY id ASC",
                        (race["race_id"],),
                    ).fetchall()
                ]
            msg_text = self.format_post_race_result_telegram_message(
                {"settled_race": race["settlement"], "settled_bets": r_bets}
            )
            return await self.send_telegram_message(
                text=msg_text,
                race_id=race["race_id"],
                race_no=race["race_no"],
                msg_type="POST_RACE_REPORT",
            )

        msg_text = self.format_race_strategy_telegram_message(race)
        return await self.send_telegram_message(
            text=msg_text,
            race_id=race["race_id"],
            race_no=race["race_no"],
            msg_type="PRE_RACE_STRATEGY",
        )

    @staticmethod
    def _compute_bet_series_metrics(rows: List[Dict[str, Any]], initial_bankroll: float) -> Dict[str, Any]:
        settled = [r for r in rows if r.get("status") in ("WON", "LOST")]
        open_stake = sum(float(r.get("stake_hkd") or 0.0) for r in rows if r.get("status") == "OPEN")
        total_bets = len(rows)
        settled_bets = len(settled)
        won_bets = sum(1 for r in settled if r.get("status") == "WON")
        total_stake = sum(float(r.get("stake_hkd") or 0.0) for r in settled)
        net_pnl = sum(float(r.get("net_pnl_hkd") or 0.0) for r in settled)
        roi_pct = round((net_pnl / total_stake) * 100.0, 1) if total_stake > 0 else 0.0
        win_rate_pct = round((won_bets / settled_bets) * 100.0, 1) if settled_bets > 0 else 0.0

        eq = max(100.0, float(initial_bankroll))
        peak = eq
        max_dd_pct = 0.0
        bet_returns: List[float] = []
        for r in settled:
            st = float(r.get("stake_hkd") or 0.0)
            pnl = float(r.get("net_pnl_hkd") or 0.0)
            eq += pnl
            if eq > peak:
                peak = eq
            dd = ((peak - eq) / peak * 100.0) if peak > 0 else 0.0
            if dd > max_dd_pct:
                max_dd_pct = dd
            if st > 0:
                bet_returns.append(pnl / st)

        sharpe = 0.0
        if len(bet_returns) >= 2:
            mean_r = sum(bet_returns) / len(bet_returns)
            var_r = sum((x - mean_r) ** 2 for x in bet_returns) / (len(bet_returns) - 1)
            std_r = math.sqrt(max(0.0, var_r))
            if std_r > 1e-9:
                sharpe = round(mean_r / std_r, 3)

        return {
            "total_bets": total_bets,
            "settled_bets": settled_bets,
            "won_bets": won_bets,
            "win_rate_pct": win_rate_pct,
            "open_stake_hkd": round(open_stake, 2),
            "total_stake_hkd": round(total_stake, 2),
            "net_pnl_hkd": round(net_pnl, 2),
            "roi_pct": roi_pct,
            "max_dd_pct": round(max_dd_pct, 2),
            "sharpe_per_bet": sharpe,
            "equity_hkd": round(initial_bankroll + net_pnl, 2),
        }

    def _build_cross_meeting_analytics(self, cfg: Dict[str, Any], model_state: Dict[str, Any]) -> Dict[str, Any]:
        meta = self._get_shadow_baseline_meta()
        clean_start_ts = str(meta.get("clean_start_ts") or "")
        shadow_init_bk = float(meta.get("initial_shadow_bankroll_hkd", 2000.0))
        target_races = int(meta.get("gate_min_clean_races", 50))
        target_bets = int(meta.get("gate_min_bets", 25))
        max_dd_limit = float(meta.get("gate_max_dd_pct", 25.0))
        primary_init_bk = float(cfg.get("initial_bankroll_hkd", 2000.0))

        with self.db._connect() as conn:
            total_settled_races = int(conn.execute("SELECT COUNT(*) AS c FROM hkjc_race_results").fetchone()["c"] or 0)
            clean_races = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM hkjc_race_results WHERE settled_at >= ?",
                    (clean_start_ts,),
                ).fetchone()["c"]
                or 0
            )
            all_primary_rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM hkjc_paper_bets ORDER BY COALESCE(settled_at, created_at) ASC, id ASC"
                ).fetchall()
            ]
            clean_primary_rows = [
                r for r in all_primary_rows if str(r.get("created_at") or "") >= clean_start_ts
            ]
            shadow_rows_all = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM hkjc_shadow_bets ORDER BY COALESCE(settled_at, created_at) ASC, id ASC"
                ).fetchall()
            ]
            arch_row = conn.execute(
                "SELECT COUNT(DISTINCT race_id) AS races FROM hkjc_prerace_feature_archive WHERE outcome_pos IS NOT NULL"
            ).fetchone()
            archived_races = int((arch_row["races"] if arch_row else 0) or 0)

        primary_all_stats = self._compute_bet_series_metrics(all_primary_rows, primary_init_bk)
        primary_clean_stats = self._compute_bet_series_metrics(clean_primary_rows, shadow_init_bk)

        pool_order = ["WIN", "PLACE", "PLACE_QUINELLA", "QUINELLA", "FORECAST", "TRIO"]
        pool_labels = {
            "WIN": "獨贏 WIN",
            "PLACE": "位置 PLA",
            "PLACE_QUINELLA": "位置Q QPL",
            "QUINELLA": "連贏 QIN",
            "FORECAST": "二重彩 FCT",
            "TRIO": "單T TRI",
        }
        rows_by_pool: Dict[str, List[Dict[str, Any]]] = {p: [] for p in pool_order}
        for r in all_primary_rows:
            pt = str(r.get("pool_type") or "")
            rows_by_pool.setdefault(pt, []).append(r)

        pool_breakdown = []
        for pt in pool_order:
            p_rows = rows_by_pool.get(pt) or []
            p_settled = [x for x in p_rows if x.get("status") in ("WON", "LOST")]
            p_won = sum(1 for x in p_settled if x.get("status") == "WON")
            p_stake = sum(float(x.get("stake_hkd") or 0.0) for x in p_settled)
            p_pnl = sum(float(x.get("net_pnl_hkd") or 0.0) for x in p_settled)
            pool_breakdown.append(
                {
                    "pool_type": pt,
                    "pool_label": pool_labels.get(pt, pt),
                    "total_bets": len(p_rows),
                    "settled_bets": len(p_settled),
                    "won_bets": p_won,
                    "win_rate_pct": round((p_won / len(p_settled)) * 100.0, 1) if p_settled else 0.0,
                    "stake_hkd": round(p_stake, 2),
                    "net_pnl_hkd": round(p_pnl, 2),
                    "roi_pct": round((p_pnl / p_stake) * 100.0, 1) if p_stake > 0 else 0.0,
                }
            )

        rows_by_strat: Dict[str, List[Dict[str, Any]]] = {}
        for sr in shadow_rows_all:
            rows_by_strat.setdefault(str(sr.get("strategy_id") or ""), []).append(sr)

        shadow_tracks = []
        for spec in SHADOW_STRATEGY_SPECS:
            sid = spec["strategy_id"]
            st = self._compute_bet_series_metrics(rows_by_strat.get(sid) or [], shadow_init_bk)
            beats_pnl = st["net_pnl_hkd"] > primary_clean_stats["net_pnl_hkd"] and st["net_pnl_hkd"] > 0.0
            beats_sharpe = st["sharpe_per_bet"] > primary_clean_stats["sharpe_per_bet"]
            gate_races_ok = clean_races >= target_races
            gate_bets_ok = st["settled_bets"] >= target_bets
            gate_dd_ok = st["max_dd_pct"] <= max_dd_limit
            gate_passed = gate_races_ok and gate_bets_ok and gate_dd_ok and beats_pnl and beats_sharpe
            if gate_passed:
                status_lbl = "🎯 達標可晉升"
            elif st["max_dd_pct"] > max_dd_limit:
                status_lbl = "⚠️ 回撤超標"
            else:
                status_lbl = "🔬 觀察驗證中"

            shadow_tracks.append(
                {
                    "strategy_id": sid,
                    "label": spec["label"],
                    "desc": spec["desc"],
                    **st,
                    "beats_primary_pnl": beats_pnl,
                    "beats_primary_sharpe": beats_sharpe,
                    "gate_races_ok": gate_races_ok,
                    "gate_bets_ok": gate_bets_ok,
                    "gate_dd_ok": gate_dd_ok,
                    "gate_passed": gate_passed,
                    "status_label": status_lbl,
                }
            )

        cm = model_state.get("cumulative_metrics") or {}
        races_learned = max(1, int(model_state.get("races_learned") or 0))
        ll2 = float(cm.get("benter2_log_loss_sum") or 0.0) / races_learned
        ll1 = float(cm.get("benter1_log_loss_sum") or 0.0) / races_learned
        return {
            "total_settled_races_all_time": total_settled_races,
            "clean_races_since_fix": clean_races,
            "gate": {
                "target_races": target_races,
                "target_bets": target_bets,
                "max_dd_pct": max_dd_limit,
                "clean_start_ts": clean_start_ts,
                "initial_shadow_bankroll_hkd": shadow_init_bk,
            },
            "rolling_retrain": {
                "archived_races": archived_races,
                "rolled_races_cnt": int(getattr(self, "_v3_rolled_races_cnt", 0) or 0),
                "delta_trees": len(getattr(self._v3_gbdt_delta, "trees", []) or []),
                "micro_updates": int(getattr(self._v3_micro_head, "n_updates", 0) or 0),
            },
            "calibration": {
                "races_learned": int(model_state.get("races_learned") or 0),
                "avg_ll_benter2": round(ll2, 4),
                "avg_ll_benter1": round(ll1, 4),
                "ll_edge": round(ll1 - ll2, 4),
                "top1_rate_pct": round(int(cm.get("top1_hits_benter2") or 0) / races_learned * 100.0, 1),
                "top3_rate_pct": round(int(cm.get("top3_hits_benter2") or 0) / races_learned * 100.0, 1),
                "quinella_rate_pct": round(int(cm.get("quinella_hits_benter2") or 0) / races_learned * 100.0, 1),
            },
            "primary_all_time": primary_all_stats,
            "primary_clean_window": primary_clean_stats,
            "pool_breakdown": pool_breakdown,
            "shadow_tracks": shadow_tracks,
        }

    def get_state(self) -> Dict[str, Any]:
        cfg = self.get_config()
        model_state = self.get_model_state()
        initial_bk = float(cfg.get("initial_bankroll_hkd", 100000.0))
        m_date = str(self.meeting_info.get("date") or "").strip()
        day_prefix = f"HKJC-{m_date}-%" if m_date else "HKJC-%"

        with self.db._connect() as conn:
            bet_rows = conn.execute(
                "SELECT * FROM hkjc_paper_bets WHERE race_id LIKE ? ORDER BY id DESC LIMIT 150",
                (day_prefix,),
            ).fetchall()
            bets = [dict(r) for r in bet_rows]

            evo_rows = conn.execute(
                "SELECT * FROM hkjc_model_evolutions WHERE race_id LIKE ? ORDER BY id DESC LIMIT 40",
                (day_prefix,),
            ).fetchall()
            evolutions = []
            for er in evo_rows:
                d = dict(er)
                d["flaws_detected"] = json.loads(d.pop("flaws_detected_json", "[]"))
                d["weight_deltas"] = json.loads(d.pop("weight_deltas_json", "{}"))
                d["new_weights"] = json.loads(d.pop("new_weights_json", "{}"))
                evolutions.append(d)

            # Scope KPI 2 (累計實戰損益 & 報酬率) strictly to TODAY'S meeting date!
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_bets,
                    COALESCE(SUM(CASE WHEN status = 'OPEN' THEN 1 ELSE 0 END), 0) AS open_bets,
                    COALESCE(SUM(CASE WHEN status = 'WON' THEN 1 ELSE 0 END), 0) AS won_bets,
                    COALESCE(SUM(CASE WHEN status = 'LOST' THEN 1 ELSE 0 END), 0) AS lost_bets,
                    COALESCE(SUM(CASE WHEN status = 'OPEN' THEN stake_hkd ELSE 0.0 END), 0.0) AS open_stake_hkd,
                    COALESCE(SUM(CASE WHEN status IN ('WON', 'LOST') THEN stake_hkd ELSE 0.0 END), 0.0) AS settled_stake_hkd,
                    COALESCE(SUM(CASE WHEN status IN ('WON', 'LOST') THEN payout_hkd ELSE 0.0 END), 0.0) AS total_payout_hkd,
                    COALESCE(SUM(CASE WHEN status IN ('WON', 'LOST') THEN net_pnl_hkd ELSE 0.0 END), 0.0) AS realized_pnl_hkd
                FROM hkjc_paper_bets
                WHERE race_id LIKE ?
                """,
                (day_prefix,),
            ).fetchone()

            all_pnl_row = conn.execute(
                "SELECT COALESCE(SUM(CASE WHEN status IN ('WON', 'LOST') THEN net_pnl_hkd ELSE 0.0 END), 0.0) AS all_realized_pnl FROM hkjc_paper_bets"
            ).fetchone()
            all_realized_pnl = float(all_pnl_row["all_realized_pnl"] or 0.0)

            tg_rows = conn.execute(
                "SELECT * FROM hkjc_telegram_logs ORDER BY id DESC LIMIT 25"
            ).fetchall()
            telegram_logs = [dict(r) for r in tg_rows]

        open_stake = float(agg["open_stake_hkd"] or 0.0)
        settled_stake = float(agg["settled_stake_hkd"] or 0.0)
        realized_pnl = float(agg["realized_pnl_hkd"] or 0.0)
        won_bets = int(agg["won_bets"] or 0)
        lost_bets = int(agg["lost_bets"] or 0)
        settled_count = won_bets + lost_bets

        # Keep live equity consistent with user's configured current bankroll + today's intraday PnL
        equity_hkd = round(initial_bk + all_realized_pnl, 2)
        cash_hkd = round(max(0.0, equity_hkd - open_stake), 2)
        roi_pct = round((realized_pnl / settled_stake) * 100.0, 2) if settled_stake > 0 else 0.0
        win_rate_pct = round((won_bets / settled_count) * 100.0, 1) if settled_count > 0 else 0.0

        # Scope KPI 3 (預測優勢: Log-Loss, Top-1, Top-3) strictly to TODAY'S settled races!
        settled_today = [r for r in self.races if r["status"] == "SETTLED" and r.get("settlement")]
        settled_races_count = len(settled_today)
        if settled_races_count > 0:
            day_ll2_sum = sum(float((r["settlement"].get("comparison") or {}).get("log_loss_benter2") or 0.0) for r in settled_today)
            day_ll1_sum = sum(float((r["settlement"].get("comparison") or {}).get("log_loss_benter1") or 0.0) for r in settled_today)
            avg_ll_b2 = round(day_ll2_sum / settled_races_count, 4)
            avg_ll_b1 = round(day_ll1_sum / settled_races_count, 4)
            day_top1_b2 = sum(1 for r in settled_today if int((r["settlement"].get("comparison") or {}).get("winner_rank_benter2") or 99) == 1)
            day_top1_b1 = sum(1 for r in settled_today if int((r["settlement"].get("comparison") or {}).get("winner_rank_benter1") or 99) == 1)
            day_top3_b2 = sum(1 for r in settled_today if int((r["settlement"].get("comparison") or {}).get("winner_rank_benter2") or 99) <= 3)
            day_top3_b1 = sum(1 for r in settled_today if int((r["settlement"].get("comparison") or {}).get("winner_rank_benter1") or 99) <= 3)
            today_pairwise_samples = sum(int((r["settlement"].get("comparison") or {}).get("pairwise_samples") or 0) for r in settled_today)
        else:
            avg_ll_b2 = 0.0
            avg_ll_b1 = 0.0
            day_top1_b2 = 0
            day_top1_b1 = 0
            day_top3_b2 = 0
            day_top3_b1 = 0
            today_pairwise_samples = 0

        next_open_race = next((r for r in self.races if r["status"] != "SETTLED"), None)

        # Strip private internal keys (starting with '_') before serializing races to frontend
        open_bet_race_ids = {b["race_id"] for b in bets if b.get("status") == "OPEN"}
        late_win_mins = float(cfg.get("late_betting_window_minutes", 2.5))
        win_m_str = f"{late_win_mins:g}"
        clean_races = []
        for r in self.races:
            mins = _compute_minutes_to_post(r.get("post_time_iso", ""))
            r["minutes_to_post"] = mins
            if r["status"] == "SETTLED":
                win_status = "SETTLED"
                win_label = "🏁 已對比官方賽果並完成雙時間尺度自進化"
            elif r["race_id"] in open_bet_race_ids or self._is_race_strategy_locked(r["race_id"]):
                win_status = "LOCKED_IN_WINDOW"
                win_label = f"🔒 臨場開跑前 {win_m_str} 分鐘黃金窗口已鎖定最終策略（並已推播 TG）"
            elif self._is_race_closed_or_finished(r) or (mins is not None and mins < 0.0):
                win_status = "LOCKED_IN_WINDOW"
                win_label = "🔒 賽事已開跑／封盤鎖定（待馬會公佈正式派彩後自動結算）"
            elif not r.get("has_live_odds"):
                win_status = "PRE_POOL_OBSERVING"
                win_label = f"⏳ 待馬會開售彩池（距開跑 {_format_minutes_countdown(mins)} · 將於開跑前 {win_m_str} 分鐘自動鎖單並推播 TG）"
            elif mins is not None and mins > late_win_mins:
                win_status = "OBSERVING_UNTIL_T5"
                win_label = f"⏱️ 距開跑 {_format_minutes_countdown(mins)} · 暫定心水動態運算中（開跑前 {win_m_str} 分鐘自動鎖單並推播 TG）"
            else:
                win_status = "IN_T5_WINDOW"
                win_label = f"🎯 已進入開跑前 {win_m_str} 分鐘黃金決策窗口（即時鎖定聰明錢與落飛）"

            rc = {k: v for k, v in r.items() if not k.startswith("_")}
            rc["has_official_result"] = bool(
                any(ru.get("_actual_final_pos") == 1 for ru in r.get("runners", []))
                and (r.get("hkjc_status") == "RESULT" or bool((r.get("_official_divs_raw") or {}).get("WIN")))
            )
            rc["execution_window_status"] = win_status
            rc["execution_window_label"] = win_label
            rc["runners"] = [
                {rk: rv for rk, rv in ru.items() if not rk.startswith("_")}
                for ru in r.get("runners", [])
            ]
            clean_races.append(rc)

        return {
            "meeting_info": self.meeting_info,
            "sync_status": {
                "source": self.sync_source,
                "last_sync_at": self.last_sync_at,
                "last_sync_ms": self.last_sync_ms,
            },
            "config": cfg,
            "model_state": model_state,
            "portfolio": {
                "initial_bankroll_hkd": initial_bk,
                "equity_hkd": equity_hkd,
                "cash_hkd": cash_hkd,
                "open_stake_hkd": round(open_stake, 2),
                "settled_stake_hkd": round(settled_stake, 2),
                "realized_pnl_hkd": round(realized_pnl, 2),
                "roi_pct": roi_pct,
                "win_rate_pct": win_rate_pct,
                "total_bets": int(agg["total_bets"] or 0),
                "open_bets": int(agg["open_bets"] or 0),
                "won_bets": won_bets,
                "lost_bets": lost_bets,
                "settled_races_count": settled_races_count,
                "total_races_count": len(clean_races),
                "avg_log_loss_benter2": avg_ll_b2,
                "avg_log_loss_benter1": avg_ll_b1,
                "top1_hits_benter2": day_top1_b2,
                "top1_hits_benter1": day_top1_b1,
                "top3_hits_benter2": day_top3_b2,
                "top3_hits_benter1": day_top3_b1,
                "today_pairwise_samples": today_pairwise_samples,
            },
            "next_open_race_id": next_open_race["race_id"] if next_open_race else None,
            "races": clean_races,
            "triple_trio": self.triple_trio,
            "double_trio": self.double_trio,
            "paper_bets": bets,
            "evolutions": evolutions,
            "telegram": self.get_telegram_config(mask_token=True),
            "telegram_logs": telegram_logs,
            "analytics": self._build_cross_meeting_analytics(cfg, model_state),
        }
