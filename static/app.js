(() => {
  let hkjcState = null;
  let selectedRaceId = null;
  let betsFilterMode = "all"; // "all" | "race" | "settled"
  let currentView = "main"; // "main" | "analytics"
  let settingsFormDirty = false;
  let bankrollInputDirty = false;
  let ws = null;

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtHkd(val, showSign = false) {
    const n = Number(val || 0);
    const abs = Math.abs(n).toLocaleString("en-US", {
      minimumFractionDigits: 0,
      maximumFractionDigits: 0,
    });
    if (showSign) {
      return n >= 0 ? `+HK$${abs}` : `-HK$${abs}`;
    }
    return n < 0 ? `-HK$${abs}` : `HK$${abs}`;
  }

  function fmtTimeHkt(isoStr) {
    if (!isoStr) return "--:--:--";
    try {
      return new Date(isoStr).toLocaleTimeString("zh-HK", {
        timeZone: "Asia/Hong_Kong",
        hour12: false,
      });
    } catch {
      return isoStr;
    }
  }

  function fmtEvPct(val) {
    const n = Number(val ?? 0);
    const sign = n >= 0 ? "+" : "";
    return {
      text: `${sign}${n}%`,
      cls: n >= 0 ? "pnl-pos" : "pnl-neg",
    };
  }

  function buildDividendBadgesHtml(divs) {
    if (!divs) return "";
    const winMap = divs.WIN_MAP && Object.keys(divs.WIN_MAP).length > 1 ? divs.WIN_MAP : null;
    const winBadges = winMap
      ? Object.entries(winMap).map(
          ([k, v]) => `<span class="dividend-pill mono-num">獨贏 #${escapeHtml(k)}: HK$${v}</span>`
        )
      : divs.WIN
      ? [`<span class="dividend-pill mono-num">獨贏 #${escapeHtml(divs.WIN.horse_no)}: HK$${divs.WIN.dividend_per_10}</span>`]
      : [];
    const placeBadges = Object.entries(divs.PLACE || {})
      .sort((a, b) => Number(a[0]) - Number(b[0]))
      .map(
        ([k, v]) => `<span class="dividend-pill mono-num">位置 #${escapeHtml(k)}: HK$${v}</span>`
      );
    return [
      ...winBadges,
      ...placeBadges,
      divs.QUINELLA ? `<span class="dividend-pill mono-num">連贏 (${escapeHtml(divs.QUINELLA.combination)}): HK$${divs.QUINELLA.dividend_per_10}</span>` : "",
      divs.FORECAST ? `<span class="dividend-pill mono-num">二重彩 (${escapeHtml(divs.FORECAST.combination)}): HK$${divs.FORECAST.dividend_per_10}</span>` : "",
      divs.TRIO ? `<span class="dividend-pill mono-num">單T (${escapeHtml(divs.TRIO.combination)}): HK$${divs.TRIO.dividend_per_10}</span>` : "",
      ...Object.entries(divs.PLACE_QUINELLA || {}).map(
        ([k, v]) => `<span class="dividend-pill mono-num">位置Q (${escapeHtml(k)}): HK$${v}</span>`
      ),
    ]
      .filter(Boolean)
      .join("");
  }

  function updateHktClock() {
    const el = $("header-hkt-clock");
    if (!el) return;
    el.textContent = new Date().toLocaleTimeString("zh-HK", {
      timeZone: "Asia/Hong_Kong",
      hour12: false,
    });
  }

  function showToast(msg) {
    const container = $("toast-container");
    if (!container) return;
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = msg;
    container.appendChild(el);
    setTimeout(() => el.remove(), 4200);
  }

  async function apiPost(url, body = {}) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok || data.ok === false) {
      throw new Error(data.error || `Request failed (${resp.status})`);
    }
    return data;
  }

  const POOL_NAMES = {
    WIN: "獨贏 WIN",
    PLACE: "位置 PLA",
    QUINELLA: "連贏 QIN",
    PLACE_QUINELLA: "位置Q QPL",
    FORECAST: "二重彩 FCT",
    TRIO: "單T TRI",
  };

  // =====================================================================
  // TWO-VIEW & SUBTAB SWITCHING (modern-web-guidance: tabs + until-found)
  // =====================================================================
  function selectMainView(viewName, scrollToTop = false) {
    currentView = viewName === "analytics" ? "analytics" : "main";
    const isMain = currentView === "main";

    const topMain = $("view-tab-main");
    const topAna = $("view-tab-analytics");
    const dockMain = $("mobile-dock-main");
    const dockAna = $("mobile-dock-analytics");
    const panelMain = $("view-panel-main");
    const panelAna = $("view-panel-analytics");

    if (topMain) {
      topMain.setAttribute("aria-selected", isMain ? "true" : "false");
      topMain.toggleAttribute("focusgroupstart", isMain);
    }
    if (topAna) {
      topAna.setAttribute("aria-selected", !isMain ? "true" : "false");
      topAna.toggleAttribute("focusgroupstart", !isMain);
    }

    if (dockMain) {
      dockMain.classList.toggle("active", isMain);
      dockMain.setAttribute("aria-pressed", isMain ? "true" : "false");
    }
    if (dockAna) {
      dockAna.classList.toggle("active", !isMain);
      dockAna.setAttribute("aria-pressed", !isMain ? "true" : "false");
    }

    if (panelMain) {
      if (isMain) {
        panelMain.removeAttribute("hidden");
        panelMain.setAttribute("tabindex", "0");
      } else {
        panelMain.setAttribute("hidden", "until-found");
        panelMain.removeAttribute("tabindex");
      }
    }
    if (panelAna) {
      if (!isMain) {
        panelAna.removeAttribute("hidden");
        panelAna.setAttribute("tabindex", "0");
      } else {
        panelAna.setAttribute("hidden", "until-found");
        panelAna.removeAttribute("tabindex");
      }
    }

    if (scrollToTop) {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }

  function selectSubTab(targetTab) {
    const subTabs = [$("subtab-quant"), $("subtab-ledger"), $("subtab-evolution"), $("subtab-tg")];
    const subPanels = [$("subpanel-quant"), $("subpanel-ledger"), $("subpanel-evolution"), $("subpanel-tg")];
    subTabs.forEach((tab, idx) => {
      if (!tab) return;
      const isSel = tab === targetTab;
      tab.setAttribute("aria-selected", isSel ? "true" : "false");
      tab.toggleAttribute("focusgroupstart", isSel);
      const panel = subPanels[idx];
      if (panel) {
        if (isSel) {
          panel.removeAttribute("hidden");
          panel.setAttribute("tabindex", "0");
        } else {
          panel.setAttribute("hidden", "until-found");
          panel.removeAttribute("tabindex");
        }
      }
    });
    targetTab?.scrollIntoView({ block: "nearest", inline: "nearest", container: "nearest" });
  }

  // =====================================================================
  // RENDER HKJC REAL-TIME QUANT & SELF-EVOLVING STATE
  // =====================================================================
  function renderHkjc(hkjc) {
    if (!hkjc) return;
    hkjcState = hkjc;

    const meeting = hkjc.meeting_info || {};
    const sync = hkjc.sync_status || {};
    const mState = hkjc.model_state || {};
    const port = hkjc.portfolio || {};
    const races = hkjc.races || [];
    const bets = hkjc.paper_bets || [];
    const evolutions = hkjc.evolutions || [];

    if (!selectedRaceId || !races.some((r) => r.race_id === selectedRaceId)) {
      selectedRaceId = hkjc.next_open_race_id || (races[0] && races[0].race_id) || null;
    }

    // 1. Topbar & Race Meeting Day Banner
    const invNum = Number(meeting.total_investment_hkd || 0);
    const invText = invNum > 0 ? `總投注額 HK$${(invNum / 1e8).toFixed(2)}億` : "實時彩池同步中";
    const venueLabel = meeting.venue_name || "沙田";
    const dateLabel = meeting.date || "";
    const isLiveSrc = sync.source === "HKJC_LIVE_GRAPHQL_AND_RACING_INFO";

    if ($("hkjc-meeting-pill")) {
      $("hkjc-meeting-pill").textContent = `${dateLabel} ${venueLabel} (${races.length}場)`;
    }
    if ($("hkjc-hero-sync-badge")) {
      $("hkjc-hero-sync-badge").textContent = isLiveSrc ? "HKJC 官方實時同步中" : "HKJC 官方快取模式";
    }
    if ($("hkjc-main-meeting-title")) {
      $("hkjc-main-meeting-title").textContent = `${dateLabel || "今日"} · 香港${venueLabel}賽事日（共 ${races.length} 場）`;
    }
    if ($("hkjc-main-meeting-meta")) {
      const penTxt = meeting.penetrometer ? ` · 場地硬度計 ${meeting.penetrometer}` : "";
      $("hkjc-main-meeting-meta").textContent = `${venueLabel}馬場 · 最後同步 ${fmtTimeHkt(sync.last_sync_at)} HKT${penTxt}`;
    }
    if ($("hkjc-version-pill")) {
      $("hkjc-version-pill").textContent = `模型 v${mState.version || "3.7.0"}`;
    }
    if ($("hkjc-main-turnover-pill")) {
      $("hkjc-main-turnover-pill").textContent = invText;
    }
    if ($("hkjc-sync-status-text")) {
      $("hkjc-sync-status-text").textContent = isLiveSrc ? "馬會實時連線" : "馬會數據快取";
    }
    if ($("hkjc-race-count-pill")) {
      $("hkjc-race-count-pill").innerHTML = `<span class="material-symbols-outlined icon-xs" aria-hidden="true">swipe</span><span>${races.length} 場賽事</span>`;
    }

    const nextOpenRace = races.find((r) => r.status !== "SETTLED");
    const anyReadyToSettle = races.some((r) => r.status !== "SETTLED" && r.has_official_result);
    const settleNextBtn = $("hkjc-settle-next-btn");
    if (settleNextBtn) {
      if (!nextOpenRace) {
        settleNextBtn.disabled = true;
        settleNextBtn.textContent = `全日 ${races.length} 場已結算`;
      } else if (nextOpenRace.has_official_result) {
        settleNextBtn.disabled = false;
        settleNextBtn.textContent = `結算第 ${nextOpenRace.race_no} 場`;
      } else {
        settleNextBtn.disabled = true;
        settleNextBtn.textContent = `待第 ${nextOpenRace.race_no} 場 (${nextOpenRace.scheduled_time})`;
      }
    }
    const settleAllBtn = $("hkjc-settle-all-btn");
    if (settleAllBtn) {
      settleAllBtn.disabled = !anyReadyToSettle;
    }

    // 2. Three Asymmetric KPI Bento Cards
    const eqInput = $("hkjc-kpi-equity-input");
    if (eqInput && !bankrollInputDirty && document.activeElement !== eqInput) {
      eqInput.value = Math.round(Number(port.equity_hkd ?? 100000)).toLocaleString("en-US");
    }
    if ($("hkjc-kpi-cash")) $("hkjc-kpi-cash").textContent = fmtHkd(port.cash_hkd ?? 100000);
    if ($("hkjc-kpi-open-stake")) $("hkjc-kpi-open-stake").textContent = fmtHkd(port.open_stake_hkd || 0);

    const pnl = Number(port.realized_pnl_hkd || 0);
    const pnlEl = $("hkjc-kpi-pnl");
    if (pnlEl) {
      pnlEl.textContent = fmtHkd(pnl, true);
      pnlEl.className = `kpi-value mono-num ${pnl >= 0 ? "pnl-pos" : "pnl-neg"}`;
    }

    const roiPct = Number(port.roi_pct || 0);
    const roiBadge = $("hkjc-kpi-roi-badge");
    if (roiBadge) {
      roiBadge.textContent = `${roiPct >= 0 ? "+" : ""}${roiPct.toFixed(1)}% ROI`;
      roiBadge.className = `badge mono-num ${roiPct >= 0 ? "badge-sage-soft" : "badge-danger"}`;
    }

    const settledBetsCount = (port.won_bets || 0) + (port.lost_bets || 0);
    if ($("hkjc-kpi-winrate-tag")) {
      $("hkjc-kpi-winrate-tag").textContent =
        settledBetsCount > 0
          ? `命中率 ${Number(port.win_rate_pct || 0).toFixed(1)}%`
          : `進行中 ${port.open_bets || 0} 筆`;
    }
    if ($("hkjc-kpi-settled-stake")) $("hkjc-kpi-settled-stake").textContent = fmtHkd(port.settled_stake_hkd || 0);
    if ($("hkjc-kpi-bets-summary")) {
      $("hkjc-kpi-bets-summary").textContent = `${port.total_bets || 0} 筆 (${port.won_bets || 0} 勝 / ${port.lost_bets || 0} 負)`;
    }

    const settledRacesCnt = Number(port.settled_races_count || 0);
    if ($("hkjc-kpi-progress-badge")) {
      $("hkjc-kpi-progress-badge").textContent = `已進化 ${settledRacesCnt} / ${port.total_races_count || races.length} 場`;
    }

    if ($("hkjc-kpi-hit-summary")) {
      if (settledRacesCnt > 0) {
        const t1 = port.top1_hits_benter2 || 0;
        const t3 = port.top3_hits_benter2 || 0;
        $("hkjc-kpi-hit-summary").innerHTML =
          `頭馬首選 <span class="pnl-pos mono-num">${t1}/${settledRacesCnt}</span> · 前三命中 <span class="pnl-pos mono-num">${t3}/${settledRacesCnt}</span>`;
      } else {
        $("hkjc-kpi-hit-summary").textContent = "等待首場完賽對比";
      }
    }

    if ($("hkjc-kpi-logloss-sub")) {
      if (settledRacesCnt > 0) {
        const ll2 = Number(port.avg_log_loss_benter2 || 0).toFixed(3);
        const ll1 = Number(port.avg_log_loss_benter1 || 0).toFixed(3);
        const impNum = Number(ll1) > 0 ? ((Number(ll1) - Number(ll2)) / Number(ll1)) * 100 : 0;
        const impTag = impNum >= 0 ? `優化 +${impNum.toFixed(1)}%` : `差值 ${impNum.toFixed(1)}%`;
        $("hkjc-kpi-logloss-sub").innerHTML =
          `3.7版 <strong class="mono-num">${ll2}</strong> vs 1.0版 ${ll1} · <strong class="mono-num ${impNum >= 0 ? "pnl-pos" : "pnl-neg"}">${impTag}</strong>`;
      } else {
        $("hkjc-kpi-logloss-sub").textContent = "每場完賽後自動對比 Benter 3.7 與 1.0 對數損失";
      }
    }

    // 3. Horizontal Tactile Ceramic Race Tiles (R1..R11)
    const tablist = $("hkjc-race-tablist");
    if (tablist) {
      tablist.innerHTML = races
        .map((r) => {
          const isSel = r.race_id === selectedRaceId;
          let badgeHtml = `<span class="badge badge-recessed">待開跑</span>`;
          if (r.status === "SETTLED") {
            const rPnl = Number(r.settlement?.comparison?.race_pnl_hkd || 0);
            const bCls = isSel
              ? rPnl >= 0
                ? "badge-sage"
                : "badge-danger"
              : rPnl >= 0
              ? "badge-sage-soft"
              : "badge-danger";
            badgeHtml = `<span class="badge ${bCls} mono-num">${fmtHkd(rPnl, true)}</span>`;
          } else if (r.execution_window_status === "LOCKED_IN_WINDOW" || r.execution_window_status === "IN_T5_WINDOW") {
            badgeHtml = `<span class="badge ${isSel ? "badge-sage" : "badge-sage-soft"}">臨場鎖單</span>`;
          } else if (r.status === "BETTING_OPEN") {
            badgeHtml = `<span class="badge badge-warning">開跑前鎖單</span>`;
          }
          return `
            <button
              type="button"
              class="hkjc-race-tab"
              role="tab"
              data-race-id="${escapeHtml(r.race_id)}"
              aria-selected="${isSel ? "true" : "false"}"
              ${isSel ? "focusgroupstart" : ""}
            >
              <div class="hkjc-race-tab-top">
                <span class="hkjc-race-no">第 ${r.race_no} 場</span>
                <span class="hkjc-race-time mono-num">${escapeHtml(r.scheduled_time)}</span>
              </div>
              <div class="hkjc-race-tab-sub mono-num">${escapeHtml(r.distance_m + "m · " + r.race_class)}</div>
              ${badgeHtml}
            </button>
          `;
        })
        .join("");
    }

    // 4. Selected Race Rendering (View 1 + View 2)
    const selectedRace = races.find((r) => r.race_id === selectedRaceId) || races[0];
    if (!selectedRace) return;

    const settleCurrBtn = $("hkjc-settle-current-btn");
    if (settleCurrBtn) {
      if (selectedRace.status === "SETTLED") {
        settleCurrBtn.disabled = true;
        settleCurrBtn.textContent = `第 ${selectedRace.race_no} 場已結算`;
      } else if (selectedRace.has_official_result) {
        settleCurrBtn.disabled = false;
        settleCurrBtn.textContent = `結算第 ${selectedRace.race_no} 場`;
      } else {
        settleCurrBtn.disabled = true;
        settleCurrBtn.textContent = `待完賽結算`;
      }
    }

    // View 1 (Main View)
    renderMainRaceSummary(selectedRace);
    renderMainRecommendations(selectedRace, bets);
    renderMainResults(selectedRace, bets);

    // View 2 (Analytics & Logs)
    renderAnalyticsBias(mState, settledRacesCnt);
    if ($("hkjc-field-rule-badge")) {
      const rCount = (selectedRace.runners || []).length;
      $("hkjc-field-rule-badge").textContent =
        rCount <= 6
          ? `淺鼠尾草底色為 +EV 推薦 · 出馬 ${rCount} 匹（位置派前二）`
          : `淺鼠尾草底色為 +EV 推薦 · 出馬 ${rCount} 匹（位置派前三）`;
    }
    renderRaceHeader(selectedRace);
    renderPostRaceReport(selectedRace);
    renderRunnersTable(selectedRace);
    renderExoticGrid(selectedRace);
    renderTripleTrio(hkjc.triple_trio);
    renderDoubleTrio(hkjc.double_trio);
    renderBetsSidebar(bets, selectedRace.race_id);
    renderShadowAnalytics(hkjc.analytics || null);
    renderModelSidebar(mState, evolutions);
    renderTelegramSidebar(hkjc.telegram || {}, hkjc.telegram_logs || [], selectedRace, bets);
  }

  // =====================================================================
  // VIEW 1 RENDERERS (Stitch Focused Main View)
  // =====================================================================
  function renderMainRaceSummary(race) {
    const el = $("hkjc-main-race-summary");
    if (!el) return;
    const poolInvStr = race.pool_investment_hkd
      ? `池彩總額 <strong class="mono-num">HK$${(Number(race.pool_investment_hkd) / 1e6).toFixed(1)}M</strong>`
      : `總獎金 <strong class="mono-num">${fmtHkd(race.prize_hkd)}</strong>`;

    const isSettled = race.status === "SETTLED";
    const isLocked =
      race.execution_window_status === "LOCKED_IN_WINDOW" ||
      race.execution_window_status === "IN_T5_WINDOW";
    const statusText = isSettled
      ? "已派彩結算"
      : isLocked
      ? "臨場黃金窗口鎖單"
      : "賽前動態運算中";
    const statusIcon = isSettled ? "check_circle" : isLocked ? "lock" : "schedule";
    const statusCls = isSettled || isLocked ? "badge-sage-soft" : "badge-warning";

    el.innerHTML = `
      <div class="race-focus-inner">
        <div class="race-focus-left">
          <div class="race-focus-badges">
            <span class="badge badge-sage mono-num">第 ${race.race_no} 場 · ${escapeHtml(race.scheduled_time)} HKT</span>
            <span class="badge badge-white">${escapeHtml(race.race_class)} · ${race.distance_m}米 · ${escapeHtml(race.going)} · ${escapeHtml(race.surface)}</span>
          </div>
          <h3 class="race-focus-title">${escapeHtml(race.race_name)}</h3>
        </div>
        <div class="race-focus-right">
          <span class="race-focus-pool">${poolInvStr} · ${(race.runners || []).length} 匹出賽</span>
          <span class="badge ${statusCls}">
            <span class="material-symbols-outlined icon-xs" aria-hidden="true">${statusIcon}</span>
            <span>${escapeHtml(statusText)}</span>
          </span>
        </div>
      </div>
    `;
  }

  function renderMainRecommendations(race, allBets) {
    const container = $("hkjc-main-recommendations");
    const countBadge = $("hkjc-main-rec-count");
    if (!container) return;

    const isSettled = race.status === "SETTLED";
    const raceBets = (allBets || []).filter((b) => b.race_id === race.race_id);
    const previews = race.recommended_bets_preview || [];

    const placedKeys = new Set(raceBets.map((b) => `${b.pool_type}::${b.selection_key}`));
    const remainingPreviews = isSettled
      ? []
      : previews.filter((p) => !placedKeys.has(`${p.pool_type}::${p.selection_key}`));

    const totalItems = raceBets.length + remainingPreviews.length;
    if (countBadge) {
      countBadge.textContent = raceBets.length > 0
        ? `${raceBets.length} 筆已鎖單`
        : `${remainingPreviews.length} 項策略`;
    }

    if (totalItems === 0) {
      const topRunner = [...(race.runners || [])].sort((a, b) => b.benter2_prob - a.benter2_prob)[0];
      const topNote = topRunner
        ? `模型首選參考：#${topRunner.horse_no} ${escapeHtml(topRunner.horse_name_ch)}（勝率 ${(topRunner.benter2_prob * 100).toFixed(1)}%，賠率 ${topRunner.market_win_odds}x）。`
        : "";
      container.innerHTML = `
        <div class="waiting-hero-box">
          <strong>本場暫無達標正期望值 (+EV) 投注項目</strong>
          <p>系統嚴格執行正期望值門檻，未達標時建議觀望保本。${topNote}</p>
        </div>
      `;
      return;
    }

    const runnerByNo = {};
    (race.runners || []).forEach((r) => {
      runnerByNo[String(r.horse_no)] = r;
    });
    const exoticByKey = {};
    (race.exotic_recommendations || []).forEach((ex) => {
      exoticByKey[`${ex.pool_type}::${ex.selection_key}`] = ex;
    });

    const placedHtml = raceBets
      .map((b) => {
        let cardCls = "rec-item-card";
        let statusBadge = `<span class="badge badge-recessed badge-tag-sq">已鎖定注單</span>`;
        if (b.status === "WON") {
          cardCls = "rec-item-card is-won";
          statusBadge = `<span class="badge badge-sage badge-tag-sq mono-num">命中 ${fmtHkd(b.net_pnl_hkd, true)}</span>`;
        } else if (b.status === "LOST") {
          cardCls = "rec-item-card is-lost";
          statusBadge = `<span class="badge badge-danger badge-tag-sq mono-num">未中 ${fmtHkd(b.net_pnl_hkd, true)}</span>`;
        } else if (b.status === "REFUNDED") {
          statusBadge = `<span class="badge badge-recessed badge-tag-sq">退還本金</span>`;
        }
        const betEv = fmtEvPct(b.expected_value_pct);
        return `
          <article class="${cardCls}">
            <div class="rec-item-top">
              <div class="rec-badges-row">
                <span class="badge badge-sage-soft badge-tag-sq">${escapeHtml(POOL_NAMES[b.pool_type] || b.pool_type)}</span>
                ${statusBadge}
              </div>
              <span class="rec-stake-amount mono-num">${fmtHkd(b.stake_hkd)}</span>
            </div>
            <div class="rec-selection-name">${escapeHtml(b.selection_label)}</div>
            <div class="rec-metrics-strip mono-num">
              <span>模型機率 <strong>${(Number(b.benter2_prob) * 100).toFixed(1)}%</strong></span>
              <span class="dot-sep" aria-hidden="true">·</span>
              <span>即時賠率 <strong>${b.market_odds}x</strong></span>
              <span class="dot-sep" aria-hidden="true">·</span>
              <span>期望值 <strong class="${betEv.cls}">${betEv.text}</strong></span>
            </div>
            ${b.rationale ? `<p class="rec-rationale">${escapeHtml(b.rationale)}</p>` : ""}
            <button type="button" class="btn btn-cream btn-sm rec-action-full hkjc-inspect-ledger-btn">
              已下單 · 檢視帳本明細
            </button>
          </article>
        `;
      })
      .join("");

    const previewHtml = remainingPreviews
      .map((item) => {
        const rMatch = item.pool_type === "WIN" || item.pool_type === "PLACE" ? runnerByNo[String(item.selection_key)] : null;
        const exMatch = exoticByKey[`${item.pool_type}::${item.selection_key}`];
        const probPct = rMatch
          ? ((item.pool_type === "PLACE" ? rMatch.benter2_place_prob : rMatch.benter2_prob) * 100).toFixed(1)
          : exMatch
          ? (Number(exMatch.benter2_prob) * 100).toFixed(1)
          : null;
        const oddsVal = rMatch
          ? item.pool_type === "PLACE"
            ? rMatch.market_place_odds
            : rMatch.market_win_odds
          : exMatch
          ? exMatch.market_odds
          : null;
        const rationale = rMatch
          ? (rMatch.key_signals || []).join(" ＋ ") || "Benter 3.7 正期望值凱利優選"
          : exMatch?.rationale || "20,000 次蒙地卡羅組合凱利優選";
        const itemEv = fmtEvPct(item.ev_pct);

        return `
          <article class="rec-item-card">
            <div class="rec-item-top">
              <div class="rec-badges-row">
                <span class="badge badge-sage-soft badge-tag-sq">${escapeHtml(item.pool_label || POOL_NAMES[item.pool_type] || item.pool_type)}</span>
                <span class="badge badge-recessed badge-tag-sq">AI 建議注項</span>
              </div>
              <span class="rec-stake-amount mono-num">${fmtHkd(item.stake_hkd)}</span>
            </div>
            <div class="rec-selection-name">${escapeHtml(item.selection_label)}</div>
            <div class="rec-metrics-strip mono-num">
              ${probPct ? `<span>模型機率 <strong>${probPct}%</strong></span><span class="dot-sep" aria-hidden="true">·</span>` : ""}
              ${oddsVal ? `<span>馬會賠率 <strong>${oddsVal}x</strong></span><span class="dot-sep" aria-hidden="true">·</span>` : ""}
              <span>期望值 <strong class="${itemEv.cls}">${itemEv.text}</strong></span>
            </div>
            <p class="rec-rationale">${escapeHtml(rationale)}</p>
            <button
              type="button"
              class="btn btn-primary btn-sm rec-action-full hkjc-bet-btn"
              data-race-id="${escapeHtml(race.race_id)}"
              data-pool-type="${escapeHtml(item.pool_type)}"
              data-selection-key="${escapeHtml(item.selection_key)}"
              data-stake="${item.stake_hkd}"
            >
              <span class="material-symbols-outlined icon-sm" aria-hidden="true">receipt_long</span>
              <span>模擬下單 ${fmtHkd(item.stake_hkd)}</span>
            </button>
          </article>
        `;
      })
      .join("");

    container.innerHTML = placedHtml + previewHtml;
  }

  function renderMainResults(race, allBets) {
    const container = $("hkjc-main-results");
    const statusBadge = $("hkjc-main-res-status");
    if (!container) return;

    const raceBets = (allBets || []).filter((b) => b.race_id === race.race_id);

    if (race.status === "SETTLED" && race.settlement) {
      const st = race.settlement;
      const comp = st.comparison || {};
      const divs = st.dividends || {};
      const top4 = (st.full_order || []).slice(0, 4);
      const rPnl = Number(comp.race_pnl_hkd || 0);

      if (statusBadge) {
        statusBadge.textContent = "已派彩結算";
        statusBadge.className = `badge ${rPnl >= 0 ? "badge-sage-soft" : "badge-danger"}`;
      }

      const pnlBanner = `
        <div class="res-pnl-banner ${rPnl >= 0 ? "" : "is-loss"}">
          <div class="res-pnl-left">
            <span class="material-symbols-outlined icon-sm" aria-hidden="true">${rPnl >= 0 ? "verified" : "info"}</span>
            <span class="res-pnl-label">本場實戰損益</span>
            <span class="res-pnl-big mono-num ${rPnl >= 0 ? "pnl-pos" : "pnl-neg"}">${fmtHkd(rPnl, true)}</span>
          </div>
          <div class="res-pnl-right mono-num">
            <span>頭馬模型排名 第 ${comp.winner_rank_benter2} 位</span>
            <span class="dot-sep" aria-hidden="true">·</span>
            <span>Log-Loss ${comp.log_loss_benter2}</span>
          </div>
        </div>
      `;

      const rankLabels = ["冠軍", "亞軍", "季軍", "殿軍"];
      const podiumHtml = `
        <div class="podium-list">
          ${top4
            .map((fin, idx) => {
              const rankName = rankLabels[idx] || `第 ${idx + 1} 名`;
              const marginTxt = idx === 0 ? "頭馬" : `負 ${escapeHtml(fin.beaten_lengths || "-")} 馬位`;
              const medCls = idx === 0 ? "rank-medallion rank-1" : idx === 1 ? "rank-medallion rank-2" : "rank-medallion";
              return `
                <div class="podium-row ${idx === 0 ? "is-winner" : ""}">
                  <div class="podium-left">
                    <span class="${medCls} mono-num">${idx + 1}</span>
                    <div class="podium-info">
                      <div class="podium-horse">${rankName} · #${fin.horse_no} ${escapeHtml(fin.horse_name_ch || fin.horse_name)}</div>
                      <div class="podium-meta">${escapeHtml(fin.jockey)} · ${fin.draw}檔 · ${marginTxt} · ${escapeHtml(fin.finish_time_sec)}s</div>
                    </div>
                  </div>
                  <div class="podium-stats mono-num">
                    <div><strong class="${idx === 0 ? "text-sage" : ""}">${(Number(fin.benter2_prob) * 100).toFixed(1)}%</strong> / 賠率 ${fin.market_win_odds}x</div>
                  </div>
                </div>
              `;
            })
            .join("")}
        </div>
      `;

      const divItems = buildDividendBadgesHtml(divs);

      const betsOutcomeHtml = raceBets.length
        ? `
          <div class="podium-list">
            ${raceBets
              .map((b) => {
                const outcomeText =
                  b.status === "WON"
                    ? `<strong class="pnl-pos mono-num">派彩 ${fmtHkd(b.payout_hkd)} (${fmtHkd(b.net_pnl_hkd, true)})</strong>`
                    : b.status === "LOST"
                    ? `<strong class="pnl-neg mono-num">${fmtHkd(b.net_pnl_hkd, true)}</strong>`
                    : `<span class="text-muted">退還本金</span>`;
                return `
                  <div class="settled-bet-mini">
                    <span class="text-muted">${escapeHtml(POOL_NAMES[b.pool_type] || b.pool_type)} ${escapeHtml(b.selection_label)} · 本金 <strong class="mono-num">${fmtHkd(b.stake_hkd)}</strong></span>
                    ${outcomeText}
                  </div>
                `;
              })
              .join("")}
          </div>
        `
        : "";

      container.innerHTML = `
        ${pnlBanner}
        ${podiumHtml}
        <div class="dividends-strip">${divItems}</div>
        ${betsOutcomeHtml}
      `;
      return;
    }

    // Not settled yet
    if (statusBadge) {
      statusBadge.textContent = race.has_official_result ? "官方賽果就緒" : "等待開跑 / 派彩";
      statusBadge.className = `badge ${race.has_official_result ? "badge-sage-soft" : "badge-warning"}`;
    }

    const top3 = [...(race.runners || [])].sort((a, b) => b.benter2_prob - a.benter2_prob).slice(0, 3);
    const waitingBox = race.has_official_result
      ? `
        <div class="waiting-hero-box">
          <strong>第 ${race.race_no} 場官方賽果與派彩已公佈</strong>
          <p>點擊左側「結算本場」或頂部「結算第 ${race.race_no} 場」，系統將核對派彩並自動完成模型進化。</p>
        </div>
      `
      : `
        <div class="waiting-hero-box">
          <strong>第 ${race.race_no} 場尚未完賽（開跑時間 ${escapeHtml(race.scheduled_time)} HKT）</strong>
          <p>${escapeHtml(race.execution_window_label || "將於開跑前 2.5 分鐘同步臨場聰明錢後自動鎖定注單。")}</p>
        </div>
      `;

    const contendersHtml = top3.length
      ? `
        <div class="res-subsection-title">Benter 3.7 賽前焦點馬匹 (前三勝率)</div>
        <div class="podium-list">
          ${top3
            .map(
              (r, idx) => `
              <div class="podium-row ${idx === 0 ? "is-winner" : ""}">
                <div class="podium-left">
                  <span class="hkjc-horse-num-pill ${idx === 0 ? "is-top" : ""}">${r.horse_no}</span>
                  <div class="podium-info">
                    <div class="podium-horse">${escapeHtml(r.horse_name_ch)} <span class="badge badge-recessed" style="margin-left:4px;">模型#${idx + 1}</span></div>
                    <div class="podium-meta">${escapeHtml(r.jockey)} · ${r.draw}檔 · 評分 ${r.rating}</div>
                  </div>
                </div>
                <div class="podium-stats mono-num">
                  <div>勝率 <strong class="text-sage">${(r.benter2_prob * 100).toFixed(1)}%</strong></div>
                  <div class="text-amber">獨贏 ${r.market_win_odds}x · 位置 ${r.market_place_odds}x</div>
                </div>
              </div>
            `
            )
            .join("")}
        </div>
      `
      : "";

    container.innerHTML = waitingBox + contendersHtml;
  }

  // =====================================================================
  // VIEW 2 RENDERERS (Stitch Deep Analytics & Logs)
  // =====================================================================
  function renderAnalyticsBias(mState, settledRacesCnt) {
    if ($("hkjc-kpi-theta-badge")) {
      $("hkjc-kpi-theta-badge").textContent = `θ₂=${Number(mState.theta_2 || 0.81).toFixed(3)} · θ₃=${Number(mState.theta_3 || 0.71).toFixed(3)}`;
    }

    const drawBias = Number(mState.day_draw_bias || 0);
    const paceBias = Number(mState.day_pace_bias || 0);
    if ($("hkjc-kpi-bias-summary")) {
      const dTxt =
        drawBias < -0.04
          ? `利內檔 (${drawBias.toFixed(2)})`
          : drawBias > 0.04
          ? `利外檔 (+${drawBias.toFixed(2)})`
          : "內外檔均勢";
      const pTxt =
        paceBias > 0.05
          ? `利後上衝刺 (+${paceBias.toFixed(2)})`
          : paceBias < -0.05
          ? `利前領守好位 (${paceBias.toFixed(2)})`
          : "步速均勢";
      $("hkjc-kpi-bias-summary").textContent = `${dTxt} · ${pTxt}`;
    }

    if ($("hkjc-kpi-bias-sub")) {
      const preRaces = Number(mState.offline_pretrained_races || 3850);
      const todayPairs = Number(
        hkjcState?.portfolio?.today_pairwise_samples ?? (mState.cumulative_metrics?.total_pairwise_samples || 0)
      );
      const jCount = Object.keys(mState.intraday_jockey_form || {}).length;
      if (todayPairs > 0) {
        $("hkjc-kpi-bias-sub").innerHTML =
          `基於今日已完賽 <strong>${settledRacesCnt} 場</strong> 實時校準 · 全場配對 <strong>+${todayPairs} 組 C(N,2)</strong> · 騎練手風 <strong>${jCount} 人</strong>`;
      } else {
        $("hkjc-kpi-bias-sub").innerHTML =
          `離線多季先驗基底 <strong>${preRaces.toLocaleString()} 場 (31.2萬組配對)</strong> · 雙時間尺度動態校準`;
      }
    }

    // Dynamic Inline SVG Track Bias Curve (inspired by Stitch analytics-ipad.png)
    const svgWrap = $("hkjc-bias-svg-wrap");
    if (svgWrap) {
      const clamped = Math.max(-0.2, Math.min(0.2, drawBias));
      const pctLabel =
        drawBias < -0.04
          ? `內檔優勢 +${Math.min(20, Math.abs(drawBias) * 100).toFixed(1)}%`
          : drawBias > 0.04
          ? `外檔優勢 +${Math.min(20, Math.abs(drawBias) * 100).toFixed(1)}%`
          : "內外檔平衡 (0.0%)";
      // Map drawBias (-0.2..+0.2) to SVG vertical curve points (y smaller = higher advantage)
      const y1 = Math.round(36 + clamped * 110); // Draw 1
      const y4 = Math.round(32 + clamped * 70);  // Draw 4
      const y8 = 36;                              // Draw 8
      const y12 = Math.round(36 - clamped * 80); // Draw 12
      const y14 = Math.round(40 - clamped * 110);// Draw 14
      const pathD = `M 10 ${y1} Q 70 ${y4}, 145 ${y8} T 265 ${y12} T 350 ${y14}`;
      const peakX = clamped < -0.02 ? 64 : clamped > 0.02 ? 292 : 180;
      const peakY = clamped < -0.02 ? Math.min(y1, y4) : clamped > 0.02 ? Math.min(y12, y14) : 36;

      svgWrap.innerHTML = `
        <div class="bias-chart-head">
          <span>檔位偏差曲線 (Draw 1 – 14)</span>
          <span class="text-sage mono-num">${pctLabel}</span>
        </div>
        <svg aria-hidden="true" class="bias-svg" viewBox="0 0 360 72">
          <path d="${pathD}" fill="none" stroke="currentColor" stroke-linecap="round" stroke-width="2.5"></path>
          <path d="${pathD} L 350 68 L 10 68 Z" fill="currentColor" opacity="0.10"></path>
          <circle cx="${peakX}" cy="${peakY}" fill="currentColor" r="4"></circle>
          <circle cx="145" cy="${y8}" fill="currentColor" opacity="0.55" r="3"></circle>
          <circle cx="265" cy="${y12}" fill="currentColor" opacity="0.4" r="3"></circle>
        </svg>
        <div class="bias-axis mono-num">
          <span>1檔</span>
          <span>4檔</span>
          <span>8檔</span>
          <span>12檔</span>
          <span>14檔</span>
        </div>
      `;
    }
  }

  function renderRaceHeader(race) {
    const el = $("hkjc-race-banner");
    if (!el) return;
    const pa = race.pace_analysis || {};
    const runners = race.runners || [];
    const topIds = new Set(
      [...runners]
        .sort((a, b) => b.benter2_prob - a.benter2_prob)
        .slice(0, 2)
        .map((r) => r.horse_no)
    );

    const renderChips = (arr, emptyText) => {
      if (!arr.length) return `<span class="text-muted" style="font-size:12px;">${emptyText}</span>`;
      return arr
        .map(
          (r) =>
            `<span class="horse-lane-chip mono-num ${topIds.has(r.horse_no) ? "is-top" : ""}">#${r.horse_no} ${escapeHtml(r.horse_name_ch)}</span>`
        )
        .join("");
    };

    const leaders = runners.filter((r) => r.style_code === "LEADER");
    const onPace = runners.filter((r) => r.style_code === "ON_PACE");
    const mids = runners.filter((r) => r.style_code === "MIDFIELD" || r.style_code === "GRINDER");
    const closers = runners.filter((r) => r.style_code === "CLOSER");

    const ppiScore = Number(pa.ppi_score || 50);
    const ppiCls = ppiScore >= 74 ? "badge-danger" : ppiScore <= 46 ? "badge-sage-soft" : "badge-sage-soft";

    el.innerHTML = `
      <div class="kpi-header">
        <div class="kpi-title-group">
          <span class="material-symbols-outlined kpi-icon" aria-hidden="true">speed</span>
          <h3 class="card-title">步速博弈與預計走位 (Speed Map)</h3>
        </div>
        <div class="kpi-badges">
          <span class="badge badge-white mono-num">第 ${race.race_no} 場 · ${race.distance_m}m · ${escapeHtml(race.surface)}</span>
          <span class="badge ${ppiCls} mono-num">PPI ${ppiScore.toFixed(1)}</span>
        </div>
      </div>

      <div class="speedmap-lanes-list">
        <div class="speedmap-lane-row">
          <span class="speedmap-lane-label">領放快閘</span>
          <div class="speedmap-chips">${renderChips(leaders, "無純放頭馬")}</div>
        </div>
        <div class="speedmap-lane-row">
          <span class="speedmap-lane-label">跟前好位</span>
          <div class="speedmap-chips">${renderChips(onPace, "—")}</div>
        </div>
        <div class="speedmap-lane-row">
          <span class="speedmap-lane-label">居中均速</span>
          <div class="speedmap-chips">${renderChips(mids, "—")}</div>
        </div>
        <div class="speedmap-lane-row">
          <span class="speedmap-lane-label">留後衝刺</span>
          <div class="speedmap-chips">${renderChips(closers, "—")}</div>
        </div>
      </div>

      <div class="speedmap-meta-foot">
        <strong>${escapeHtml(race.race_name)}</strong> · 步速判定：<strong class="text-sage">${escapeHtml(pa.pace_regime_label || "均速步速")}</strong>
      </div>
    `;
  }

  function renderPostRaceReport(race) {
    const panel = $("hkjc-postrace-panel");
    if (!panel) return;
    if (race.status !== "SETTLED" || !race.settlement) {
      panel.classList.add("hidden");
      panel.innerHTML = "";
      return;
    }

    panel.classList.remove("hidden");
    const st = race.settlement;
    const comp = st.comparison || {};
    const divs = st.dividends || {};
    const top4 = (st.full_order || []).slice(0, 4);
    const flaws = comp.flaws_and_fixes || [];
    const deltas = comp.weight_deltas || {};
    const rPnl = Number(comp.race_pnl_hkd || 0);

    const deltaBadges = Object.entries(deltas)
      .filter(([, v]) => Math.abs(Number(v)) >= 0.0001)
      .map(([k, v]) => {
        const num = Number(v);
        return `<span class="badge ${num > 0 ? "badge-sage-soft" : "badge-white"} mono-num">${escapeHtml(k.replace("w_", ""))}: ${num > 0 ? "+" : ""}${(num * 100).toFixed(2)}%</span>`;
      })
      .join(" ");

    const pairSamples = comp.pairwise_samples || ((st.full_order?.length || 12) * ((st.full_order?.length || 12) - 1)) / 2;
    const rankLabels = ["冠軍", "亞軍", "季軍", "殿軍"];

    panel.innerHTML = `
      <div class="hkjc-postrace-top">
        <div class="card-head-title-row">
          <span class="badge badge-sage">第 ${race.race_no} 場雙時間尺度賽後學習報告</span>
          <span class="badge badge-white mono-num">v${escapeHtml(comp.old_version)} → v${escapeHtml(comp.new_version)}</span>
          <span class="badge badge-white mono-num">配對樣本：${pairSamples} 組 C(N,2)</span>
          <span class="badge ${rPnl >= 0 ? "badge-sage-soft" : "badge-danger"} mono-num">本場損益：${fmtHkd(rPnl, true)} (本金 ${fmtHkd(comp.race_staked_hkd)})</span>
        </div>
        <div class="hkjc-postrace-rank mono-num">
          頭馬模型排名：<strong>第 ${comp.winner_rank_benter2} 位</strong> (傳統1.0: 第 ${comp.winner_rank_benter1} 位) · 對數損失：<strong>${comp.log_loss_benter2}</strong>
        </div>
      </div>

      <div class="hkjc-postrace-grid">
        <div>
          <div style="font-size:12.5px;margin-bottom:10px;">
            <strong>官方實際步速與賽果：</strong>${escapeHtml(st.actual_pace_scenario)}
          </div>
          <div class="podium-list">
            ${top4
              .map((fin, idx) => {
                const rankName = rankLabels[idx] || `第 ${idx + 1} 名`;
                const marginTxt = idx === 0 ? "頭馬" : `負 ${escapeHtml(fin.beaten_lengths || "-")} 馬位`;
                const medCls = idx === 0 ? "rank-medallion rank-1" : idx === 1 ? "rank-medallion rank-2" : "rank-medallion";
                return `
                  <div class="podium-row">
                    <div class="podium-left">
                      <span class="${medCls} mono-num">${idx + 1}</span>
                      <div class="podium-info">
                        <div class="podium-horse">${rankName} · #${fin.horse_no} ${escapeHtml(fin.horse_name_ch || fin.horse_name)}</div>
                        <div class="podium-meta">${escapeHtml(fin.jockey)} · ${fin.draw}檔 · 走位[${escapeHtml(fin.in_running)}] · ${marginTxt} · ${escapeHtml(fin.finish_time_sec)}s</div>
                        <div class="text-sage" style="font-size:11.5px;margin-top:2px;">競賽事件：${escapeHtml(fin.steward_incident)}</div>
                      </div>
                    </div>
                    <div class="podium-stats mono-num">
                      <div>3.7勝率: <strong class="text-sage">${(fin.benter2_prob * 100).toFixed(1)}%</strong></div>
                      <div class="text-muted">賠率: ${fin.market_win_odds}x</div>
                    </div>
                  </div>
                `;
              })
              .join("")}
          </div>
          <div class="dividends-strip" style="margin-top:10px;">
            ${buildDividendBadgesHtml(divs)}
          </div>
        </div>

        <div>
          <div class="text-amber" style="font-size:12.5px;font-weight:800;margin-bottom:10px;">
            賽後自動找出的偏差根源與即時模型升級動作
          </div>
          ${flaws
            .map(
              (f) => `
                <div class="hkjc-flaw-card">
                  <div><strong>【${escapeHtml(f.category)}】</strong> ${escapeHtml(f.finding)}</div>
                  <div class="hkjc-flaw-action">升級動作：${escapeHtml(f.action)}</div>
                </div>
              `
            )
            .join("")}
          <div style="margin-top:10px;font-size:12px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            <strong>權重更新：</strong> ${deltaBadges || `<span class="text-muted">本場權重穩定無需微調</span>`}
          </div>
        </div>
      </div>
    `;
  }

  function renderRunnersTable(race) {
    const tbody = $("hkjc-runners-tbody");
    if (!tbody) return;
    const isSettled = race.status === "SETTLED";
    const orderMap = {};
    if (isSettled && race.settlement?.full_order) {
      race.settlement.full_order.forEach((o) => {
        orderMap[o.horse_no] = o;
      });
    }

    const sortedRunners = [...(race.runners || [])].sort((a, b) => b.benter2_prob - a.benter2_prob);

    tbody.innerHTML = sortedRunners
      .map((r, rankIdx) => {
        const isRecommended = (rankIdx < 3 && r.win_ev_pct >= 5.0) || (rankIdx < 4 && r.place_ev_pct >= 5.0);
        const fin = orderMap[r.horse_no];
        let finBadge = "";
        if (fin) {
          const pos = fin.position;
          const cls = pos === 1 ? "badge-sage" : pos <= 3 ? "badge-sage-soft" : "badge-recessed";
          const lbl = pos === 1 ? "冠軍" : pos === 2 ? "亞軍" : pos === 3 ? "季軍" : `第 ${pos} 名`;
          finBadge = `<span class="badge ${cls}">${lbl}</span>`;
        }

        const signalsHtml = (r.key_signals || [])
          .map((s) => `<span class="signal-tag">${escapeHtml(s)}</span>`)
          .join("");

        const edgeVal = Number(r.prob_edge_vs_b1_pct || 0);
        const edgeStr = edgeVal >= 0 ? `+${edgeVal.toFixed(1)}%` : `${edgeVal.toFixed(1)}%`;

        return `
          <tr class="${isRecommended ? "row-qualified" : ""}">
            <th scope="row">
              <div style="display:flex;align-items:center;gap:9px;">
                <span class="hkjc-horse-num-pill ${isRecommended ? "is-top" : ""}">${r.horse_no}</span>
                <div style="min-inline-size:0;">
                  <div style="display:flex;align-items:center;flex-wrap:wrap;gap:5px;">
                    <strong>${escapeHtml(r.horse_name_ch)}</strong>
                    <span class="badge badge-white mono-num">#${rankIdx + 1}</span>
                    ${finBadge}
                  </div>
                  <div class="text-muted" style="font-size:11.5px;margin-top:2px;font-weight:500;">
                    ${escapeHtml(r.jockey)} · ${escapeHtml(r.trainer)}
                  </div>
                </div>
              </div>
            </th>

            <td class="mono-num">
              <div style="display:flex;flex-wrap:wrap;gap:4px;">
                <span class="badge badge-white badge-tag-sq">${r.draw}檔</span>
                <span class="badge badge-white badge-tag-sq">${r.weight_lbs}lb</span>
                <span class="badge badge-white badge-tag-sq">${r.rating} (${r.rating_delta >= 0 ? "+" + r.rating_delta : r.rating_delta})</span>
              </div>
              <div class="text-muted" style="font-size:11px;margin-top:4px;">
                近6仗: <strong>${escapeHtml(r.last6run)}</strong> · 最佳: ${escapeHtml(r.best_time_str)}
              </div>
            </td>

            <td>
              <div>${signalsHtml || `<span class="signal-tag">${escapeHtml(r.style_label)}</span>`}</div>
              <div class="text-muted" style="font-size:11px;margin-top:4px;">
                ${escapeHtml(r.style_label)} · σ=${r.mc_sigma || r.sigma_hetero} · μ=${r.bayes_mu !== undefined ? (r.bayes_mu >= 0 ? "+" : "") + Number(r.bayes_mu).toFixed(2) : "0.00"} · 聰明錢 ${r.cross_pool_ratio}x
              </div>
            </td>

            <td class="mono-num">
              <div style="display:flex;align-items:center;justify-content:space-between;max-inline-size:132px;font-size:12px;">
                <strong class="text-sage">${(r.benter2_prob * 100).toFixed(1)}%</strong>
                <span class="text-muted">P ${(r.benter2_place_prob * 100).toFixed(0)}%</span>
              </div>
              <div class="prob-bar-track">
                <div class="prob-bar-fill" style="width:${Math.min(100, r.benter2_prob * 220)}%"></div>
              </div>
              <div class="text-muted" style="font-size:11px;margin-top:4px;">
                1.0: ${(r.benter1_prob * 100).toFixed(1)}% (${edgeStr}) · 公眾 ${(r.public_prob * 100).toFixed(1)}%
              </div>
            </td>

            <td class="mono-num">
              <div style="font-size:13.5px;">
                <strong>${r.market_win_odds}</strong>
                <span class="text-muted" style="margin:0 3px;">/</span>
                <span class="text-muted">${r.market_place_odds}</span>
              </div>
              ${r.win_odds_drop_pct >= 5 ? `<div style="margin-top:4px;"><span class="badge badge-sage-soft">落飛 -${r.win_odds_drop_pct}%</span></div>` : ""}
            </td>

            <td class="text-right mono-num">
              <div style="margin-bottom:6px;">
                <span class="badge ${r.win_ev_pct >= 5 ? "badge-sage-soft" : "badge-recessed"}">W ${r.win_ev_pct >= 0 ? "+" : ""}${r.win_ev_pct}%</span>
                <span class="badge ${r.place_ev_pct >= 5 ? "badge-sage-soft" : "badge-recessed"}">P ${r.place_ev_pct >= 0 ? "+" : ""}${r.place_ev_pct}%</span>
              </div>
              <div style="display:flex;gap:6px;justify-content:flex-end;flex-wrap:wrap;">
                <button
                  type="button"
                  class="btn btn-xs ${r.win_ev_pct >= 5 && rankIdx < 3 ? "btn-primary" : "btn-white"} hkjc-bet-btn"
                  data-race-id="${escapeHtml(race.race_id)}"
                  data-pool-type="WIN"
                  data-selection-key="${r.horse_no}"
                  data-stake="${r.rec_win_stake_hkd >= 10 ? r.rec_win_stake_hkd : 100}"
                  ${isSettled ? "disabled" : ""}
                >
                  獨贏 ${fmtHkd(r.rec_win_stake_hkd >= 10 ? r.rec_win_stake_hkd : 100)}
                </button>
                <button
                  type="button"
                  class="btn btn-xs ${r.place_ev_pct >= 5 && rankIdx < 4 ? "btn-secondary" : "btn-white"} hkjc-bet-btn"
                  data-race-id="${escapeHtml(race.race_id)}"
                  data-pool-type="PLACE"
                  data-selection-key="${r.horse_no}"
                  data-stake="${r.rec_place_stake_hkd >= 10 ? r.rec_place_stake_hkd : 100}"
                  ${isSettled ? "disabled" : ""}
                >
                  位置 ${fmtHkd(r.rec_place_stake_hkd >= 10 ? r.rec_place_stake_hkd : 100)}
                </button>
              </div>
            </td>
          </tr>
        `;
      })
      .join("");
  }

  function renderExoticGrid(race) {
    const grid = $("hkjc-exotic-grid");
    if (!grid) return;
    const recs = race.exotic_recommendations || [];
    const isSettled = race.status === "SETTLED";
    if (recs.length === 0) {
      grid.innerHTML = `<div class="empty-cell">本場無超過正期望值門檻之連贏/位置Q組合（或出馬少於 7 匹不設位置Q）</div>`;
      return;
    }

    grid.innerHTML = recs
      .map(
        (ex) => `
          <div class="hkjc-exotic-card">
            <div>
              <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;gap:6px;flex-wrap:wrap;">
                <span class="badge badge-sage-soft badge-tag-sq">${escapeHtml(ex.pool_label)}</span>
                <span class="badge badge-sage-soft mono-num">+${ex.ev_pct}% EV</span>
              </div>
              <div style="font-size:15px;font-weight:800;margin-bottom:6px;">${escapeHtml(ex.selection_label)}</div>
              <div class="mono-num text-muted" style="font-size:12px;">
                MC命中率: <strong class="text-sage">${(ex.benter2_prob * 100).toFixed(1)}%</strong> ·
                實時賠率: <strong class="text-amber">${ex.market_odds}x</strong>
              </div>
              <div class="text-muted" style="font-size:11.5px;margin-top:6px;line-height:1.45;">${escapeHtml(ex.rationale)}</div>
            </div>
            <button
              type="button"
              class="btn btn-cream btn-sm hkjc-bet-btn"
              style="inline-size:100%;"
              data-race-id="${escapeHtml(race.race_id)}"
              data-pool-type="${escapeHtml(ex.pool_type)}"
              data-selection-key="${escapeHtml(ex.selection_key)}"
              data-stake="${ex.rec_stake_hkd}"
              ${isSettled ? "disabled" : ""}
            >
              <span class="material-symbols-outlined icon-sm icon-sage" aria-hidden="true">play_circle</span>
              <span>模擬投注 ${escapeHtml(ex.pool_label)} (${fmtHkd(ex.rec_stake_hkd)})</span>
            </button>
          </div>
        `
      )
      .join("");
  }

  function renderMultiLegTrioPanel(data, opts) {
    const panel = $(opts.panelId);
    const body = $(opts.bodyId);
    if (!panel || !body) return;
    if (!data || !Array.isArray(data.leg_races) || data.leg_races.length !== opts.expectedLegs) {
      panel.classList.add("hidden");
      body.innerHTML = "";
      return;
    }

    panel.classList.remove("hidden");
    const legsBadge = $(opts.legsBadgeId);
    if (legsBadge) {
      legsBadge.textContent = opts.formatLegsBadge(data);
    }
    const statusBadge = $(opts.statusBadgeId);
    if (statusBadge) {
      statusBadge.textContent = data.status_label || opts.defaultStatusLabel;
      statusBadge.className =
        data.status === "SETTLED_HIT" || data.status === opts.lockedStatus
          ? "badge badge-sage-soft"
          : data.status === "SETTLED_CONSOLATION" || data.status === "IN_PROGRESS"
          ? "badge badge-warning"
          : "badge badge-white";
    }

    const core = data.core_ticket || {};
    const bal = data.balanced_ticket || {};
    const jpVal = Number(data.jackpot_hkd || 0);
    const estVal = Number(data.estimated_dividend_hkd || 0);
    const invVal = Number(data.pool_investment_hkd || 0);

    const metaHtml = `
      <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;font-size:12px;">
        ${jpVal > 0 ? `<span class="badge badge-warning mono-num">官方多寶 ${fmtHkd(jpVal)}</span>` : ""}
        ${estVal > 0 ? `<span class="badge badge-sage-soft mono-num">頭獎估計派彩 ${fmtHkd(estVal)}</span>` : ""}
        <span class="badge badge-white mono-num">即時彩池投注額 ${fmtHkd(invVal)}</span>
        <span class="badge badge-white mono-num">模型版本 v${escapeHtml(data.model_version || "3.7.0")}</span>
        ${opts.renderDivBadges(data)}
      </div>
    `;

    const summaryTickets = [
      { cls: "tt-ticket-card tt-ticket-core", tagCls: "badge-sage-soft", data: core },
      { cls: "tt-ticket-card", tagCls: "badge-recessed", data: bal },
    ];

    const summaryHtml = `
      <div class="tt-summary-grid">
        ${summaryTickets
          .map(({ cls, tagCls, data: ticket }) => `
            <article class="${cls}">
              <header>
                <h3>${escapeHtml(ticket.label || opts.fallbackTicketLabel)}</h3>
                <span class="badge ${tagCls} mono-num">${ticket.total_combos || 0} 注 · ${escapeHtml(ticket.flexi_label || "")} · 共 ${fmtHkd(ticket.total_cost_hkd)}</span>
              </header>
              <p class="tt-ticket-code mono-num">${escapeHtml(ticket.ticket_code || "-")}</p>
              <div class="mono-num text-muted" style="font-size:12px;">
                正獎命中率 <strong class="text-sage">${Number(ticket.full_hit_prob_pct || 0).toFixed(2)}%</strong> ·
                ${opts.renderExtraTicketMetric(ticket)} ·
                相對公眾優勢 <strong class="text-sage">${Number(ticket.model_vs_pub_edge_pct || 0) >= 0 ? "+" : ""}${Number(ticket.model_vs_pub_edge_pct || 0).toFixed(1)}%</strong>
              </div>
            </article>
          `)
          .join("")}
      </div>
    `;

    const legsDetail = data.legs_detail || [];
    const legOutcomes = data.leg_outcomes || [];
    const legsHtml = `
      <div class="tt-legs-grid">
        ${legsDetail
          .map((ld, idx) => {
            const cLeg = (core.legs || [])[idx] || {};
            const bLeg = (bal.legs || [])[idx] || {};
            const lo = legOutcomes[idx] || {};
            let legBadge = `<span class="badge badge-recessed">${escapeHtml(ld.competitiveness || "")}</span>`;
            if (lo.finished) {
              legBadge = lo.balanced_hit
                ? `<span class="badge badge-sage-soft mono-num">過關 (${escapeHtml(lo.top3_key)})</span>`
                : `<span class="badge badge-danger mono-num">實果 ${escapeHtml(lo.top3_key)}</span>`;
            }
            return `
              <article class="tt-leg-card">
                <header>
                  <h3>第 ${ld.leg_no} 關 · 第 ${ld.race_no} 場 (${ld.distance_m}m)</h3>
                  ${legBadge}
                </header>
                <ul class="tt-leg-contenders">
                  ${(ld.top_contenders || [])
                    .slice(0, 5)
                    .map((c) => `
                      <li>
                        <span>
                          <span class="hkjc-horse-num-pill" style="min-inline-size:24px;block-size:24px;font-size:11px;margin-right:4px;">${c.horse_no}</span>
                          <strong>${escapeHtml(c.horse_name_ch)}</strong>
                          <small class="text-muted">(${c.draw}檔 · ${escapeHtml(c.jockey)})</small>
                        </span>
                        <span class="mono-num">
                          <strong class="text-sage">${(Number(c.benter2_place_prob) * 100).toFixed(0)}%</strong>
                          <small class="text-amber"> ${c.market_win_odds}x</small>
                        </span>
                      </li>
                    `)
                    .join("")}
                </ul>
                <footer class="mono-num">
                  <div>重心：<strong>${escapeHtml(cLeg.formula || "-")}</strong> (${cLeg.combos || 0}注 · ${(Number(cLeg.b2_hit_prob || 0) * 100).toFixed(1)}%)</div>
                  <div>穩健：<strong>${escapeHtml(bLeg.formula || "-")}</strong> (${bLeg.combos || 0}注 · ${(Number(bLeg.b2_hit_prob || 0) * 100).toFixed(1)}%)</div>
                </footer>
              </article>
            `;
          })
          .join("")}
      </div>
    `;

    body.innerHTML = metaHtml + summaryHtml + legsHtml;
  }

  function renderTripleTrio(tt) {
    renderMultiLegTrioPanel(tt, {
      panelId: "hkjc-triple-trio-panel",
      bodyId: "hkjc-triple-trio-body",
      legsBadgeId: "hkjc-tt-legs-badge",
      statusBadgeId: "hkjc-tt-status-badge",
      expectedLegs: 3,
      lockedStatus: "LOCKED_AT_T5",
      defaultStatusLabel: "將於頭關前 5 分鐘鎖定並推播 TG",
      fallbackTicketLabel: "三T推薦",
      formatLegsBadge: (d) => `第 ${d.leg_races.join("・")} 場 (頭關 ${d.leg1_scheduled_time || ""} HKT)`,
      renderDivBadges: (d) => `
        ${d.official_dividends?.TT ? `<span class="badge badge-sage mono-num">官方三T派彩 HK$${Number(d.official_dividends.TT.dividend_per_10).toLocaleString()}</span>` : ""}
        ${d.official_dividends?.TT_CONSOL ? `<span class="badge badge-warning mono-num">安慰獎 HK$${Number(d.official_dividends.TT_CONSOL.dividend_per_10).toLocaleString()}</span>` : ""}
      `,
      renderExtraTicketMetric: (t) => `安慰獎 <strong class="text-amber">${Number(t.consolation_prob_pct || 0).toFixed(1)}%</strong>`,
    });
  }

  function renderDoubleTrio(dt) {
    renderMultiLegTrioPanel(dt, {
      panelId: "hkjc-double-trio-panel",
      bodyId: "hkjc-double-trio-body",
      legsBadgeId: "hkjc-dt-legs-badge",
      statusBadgeId: "hkjc-dt-status-badge",
      expectedLegs: 2,
      lockedStatus: "LOCKED_AT_T3",
      defaultStatusLabel: "將於頭關前 3 分鐘鎖定並推播 TG",
      fallbackTicketLabel: "孖T推薦",
      formatLegsBadge: (d) => `第 ${d.dt_no || ""} 口 · 第 ${d.leg_races.join("・")} 場 (頭關 ${d.leg1_scheduled_time || ""} HKT)`,
      renderDivBadges: (d) =>
        d.official_dividends?.DT
          ? `<span class="badge badge-sage mono-num">官方孖T派彩 HK$${Number(d.official_dividends.DT.dividend_per_10).toLocaleString()}</span>`
          : "",
      renderExtraTicketMetric: (t) => {
        const ev = Number(t.est_ev_pct || 0);
        return `預估EV <strong class="${ev >= 0 ? "text-sage" : "text-amber"}">${ev >= 0 ? "+" : ""}${ev.toFixed(1)}%</strong>`;
      },
    });
  }

  function renderBetsSidebar(bets, currentRaceId) {
    if ($("hkjc-total-bets-count")) $("hkjc-total-bets-count").textContent = String(bets.length);
    const listEl = $("hkjc-bets-list");
    if (!listEl) return;

    let filtered = bets;
    if (betsFilterMode === "race") {
      filtered = bets.filter((b) => b.race_id === currentRaceId);
    } else if (betsFilterMode === "settled") {
      filtered = bets.filter((b) => b.status !== "OPEN");
    }

    if (filtered.length === 0) {
      listEl.innerHTML = `<div class="empty-cell">目前無符合條件的策略注單。系統將於每場開跑前 2.5 分鐘同步最新落飛與聰明錢後自動鎖單。</div>`;
      return;
    }

    listEl.innerHTML = filtered
      .map((b) => {
        let stBadge = `<span class="badge badge-warning">待結算</span>`;
        if (b.status === "WON") {
          stBadge = `<span class="badge badge-sage-soft mono-num">命中 ${fmtHkd(b.net_pnl_hkd, true)} (收回 ${fmtHkd(b.payout_hkd)})</span>`;
        } else if (b.status === "LOST") {
          stBadge = `<span class="badge badge-danger mono-num">未中 (${fmtHkd(b.net_pnl_hkd)})</span>`;
        } else if (b.status === "REFUNDED") {
          stBadge = `<span class="badge badge-recessed">退出馬退還本金</span>`;
        }

        return `
          <div class="pos-card">
            <div class="pos-header">
              <div>
                <span class="badge badge-recessed">第 ${b.race_no} 場 · ${escapeHtml(POOL_NAMES[b.pool_type] || b.pool_type)}</span>
                <span class="badge badge-recessed mono-num">v${escapeHtml(b.model_version)}</span>
                <div class="pos-title" style="margin-top:6px;">${escapeHtml(b.selection_label)}</div>
              </div>
              ${stBadge}
            </div>
            <div class="pos-metrics mono-num">
              <div>本金: <strong>${fmtHkd(b.stake_hkd)}</strong></div>
              <div>機率: <strong>${(Number(b.benter2_prob) * 100).toFixed(1)}%</strong></div>
              <div>賠率: <strong>${b.market_odds}x</strong> (EV <span class="${fmtEvPct(b.expected_value_pct).cls}">${fmtEvPct(b.expected_value_pct).text}</span>)</div>
            </div>
            <div class="text-muted" style="font-size:11.5px;margin-top:6px;">${escapeHtml(b.rationale || "")}</div>
          </div>
        `;
      })
      .join("");
  }

  function renderShadowAnalytics(analytics) {
    const bodyEl = $("hkjc-shadow-analytics-body");
    const gateBadge = $("hkjc-gate-progress-badge");
    const retBadge = $("hkjc-retrain-status-badge");
    if (!bodyEl) return;

    if (!analytics) {
      bodyEl.innerHTML = `<div class="empty-cell">尚無跨賽日覆盤統計數據，待後端同步後自動顯示。</div>`;
      return;
    }

    const gate = analytics.gate || {};
    const cleanRaces = Number(analytics.clean_races_since_fix ?? 0);
    const totalRaces = Number(analytics.total_settled_races_all_time ?? 0);
    const targetRaces = Math.max(1, Number(gate.target_races ?? 50));
    const targetBets = Number(gate.target_bets ?? 25);
    const maxDdLimit = Number(gate.max_dd_pct ?? 25);
    const pctProgress = Math.min(100, Math.round((cleanRaces / targetRaces) * 100));

    const ret = analytics.rolling_retrain || {};
    const cal = analytics.calibration || {};
    const pAll = analytics.primary_all_time || {};
    const pClean = analytics.primary_clean_window || {};
    const pools = analytics.pool_breakdown || [];
    const shadows = analytics.shadow_tracks || [];

    if (gateBadge) {
      gateBadge.textContent = `乾淨實盤 ${cleanRaces}/${targetRaces} 場 (${pctProgress}%)`;
    }
    if (retBadge) {
      retBadge.textContent = `歸檔 ${Number(ret.archived_races ?? 0)} 場 · 增量樹 ${Number(ret.delta_trees ?? 0)} · 微調 ${Number(ret.micro_updates ?? 0)} 次`;
    }

    const fmtSignedPct = (v) => {
      const n = Number(v ?? 0);
      return `${n >= 0 ? "+" : ""}${n.toFixed(1)}%`;
    };
    const pnlCls = (v) => (Number(v ?? 0) > 0 ? "pnl-pos" : Number(v ?? 0) < 0 ? "pnl-neg" : "");

    const kpiHtml = `
      <div class="analytics-kpi-strip">
        <div class="analytics-kpi-tile">
          <div class="analytics-kpi-label">乾淨實盤晉升進度 (11/12欄修正後起算)</div>
          <div class="analytics-kpi-value mono-num">${cleanRaces} / ${targetRaces} 場</div>
          <div class="gate-progress-track" aria-hidden="true">
            <div class="gate-progress-fill" style="width:${pctProgress}%"></div>
          </div>
          <div class="analytics-kpi-sub">晉升門檻：≥ ${targetBets} 注 · Max DD ≤ ${maxDdLimit}% · 全期已結算 ${totalRaces} 場</div>
        </div>
        <div class="analytics-kpi-tile">
          <div class="analytics-kpi-label">主實盤 V3.7 全期真實損益 (${pAll.settled_bets ?? 0} 注)</div>
          <div class="analytics-kpi-value mono-num ${pnlCls(pAll.net_pnl_hkd)}">${fmtHkd(pAll.net_pnl_hkd ?? 0, true)}</div>
          <div class="analytics-kpi-sub mono-num">ROI ${fmtSignedPct(pAll.roi_pct)} · 勝率 ${Number(pAll.win_rate_pct ?? 0).toFixed(1)}% · Max DD ${Number(pAll.max_dd_pct ?? 0).toFixed(1)}%</div>
        </div>
        <div class="analytics-kpi-tile">
          <div class="analytics-kpi-label">Benter 2.0 累計預測校準 (共 ${cal.races_learned ?? 0} 場)</div>
          <div class="analytics-kpi-value mono-num">LL ${Number(cal.avg_ll_benter2 ?? 0).toFixed(4)}</div>
          <div class="analytics-kpi-sub mono-num">基準 ${Number(cal.avg_ll_benter1 ?? 0).toFixed(4)} · 頭馬 ${Number(cal.top1_rate_pct ?? 0).toFixed(1)}% · 三甲 ${Number(cal.top3_rate_pct ?? 0).toFixed(1)}%</div>
        </div>
        <div class="analytics-kpi-tile">
          <div class="analytics-kpi-label">滾動 GBDT 與對比基準本金</div>
          <div class="analytics-kpi-value mono-num">${fmtHkd(gate.initial_shadow_bankroll_hkd ?? 2000)}</div>
          <div class="analytics-kpi-sub mono-num">滾動訓練 ${Number(ret.rolled_races_cnt ?? 0)} 場 · Telegram 僅推主實盤</div>
        </div>
      </div>
    `;

    const allTrackRows = [
      {
        label: "主實盤 V4.1 (乾淨窗對照)",
        desc: "0.25x Kelly · 熱門高勝率 · 現行鎖定標準",
        is_primary: true,
        status_label: "🔒 現行基準",
        ...pClean,
      },
      ...shadows,
    ];

    const tableRowsHtml = allTrackRows
      .map((tr) => {
        const roiTxt = fmtSignedPct(tr.roi_pct);
        const netTxt = fmtHkd(tr.net_pnl_hkd ?? 0, true);
        const ddTxt = `${Number(tr.max_dd_pct ?? 0).toFixed(1)}%`;
        const shTxt = Number(tr.sharpe_per_bet ?? 0).toFixed(2);
        const stCls = tr.gate_passed
          ? "badge-sage-soft"
          : String(tr.status_label || "").includes("超標")
          ? "badge-danger"
          : tr.is_primary
          ? "badge-recessed"
          : "badge-white";
        return `
          <tr class="${tr.gate_passed ? "row-qualified" : ""}">
            <th scope="row">
              <div class="shadow-track-name">${escapeHtml(tr.label)}</div>
              <div class="shadow-track-desc">${escapeHtml(tr.desc || "")}</div>
            </th>
            <td class="mono-num">${tr.settled_bets ?? 0} 注 (${tr.won_bets ?? 0} 勝)</td>
            <td class="mono-num">${Number(tr.win_rate_pct ?? 0).toFixed(1)}%</td>
            <td class="mono-num">${fmtHkd(tr.total_stake_hkd ?? 0)}</td>
            <td class="mono-num"><strong class="${pnlCls(tr.net_pnl_hkd)}">${netTxt}</strong> <span class="${pnlCls(tr.roi_pct)}">(${roiTxt})</span></td>
            <td class="mono-num">${ddTxt}</td>
            <td class="mono-num">${shTxt}</td>
            <td><span class="badge ${stCls}">${escapeHtml(tr.status_label || "觀察中")}</span></td>
          </tr>
        `;
      })
      .join("");

    const tableHtml = `
      <div tabindex="0" role="region" aria-labelledby="shadow-compare-caption" class="shadow-table-wrapper">
        <table class="shadow-compare-table">
          <caption id="shadow-compare-caption" class="sr-only">主實盤 V4.1 與靜默四軌 Shadow 策略乾淨實盤窗口表現對照表</caption>
          <thead>
            <tr>
              <th scope="col">策略軌道</th>
              <th scope="col">已結算 / 勝場</th>
              <th scope="col">勝率</th>
              <th scope="col">總投入</th>
              <th scope="col">淨損益 &amp; ROI</th>
              <th scope="col">最大回撤</th>
              <th scope="col">單注 Sharpe</th>
              <th scope="col">晉升門檻狀態</th>
            </tr>
          </thead>
          <tbody>
            ${tableRowsHtml}
          </tbody>
        </table>
      </div>
    `;

    const poolChipsHtml = pools
      .map((p) => {
        const hasBets = Number(p.settled_bets ?? 0) > 0;
        const pPnl = Number(p.net_pnl_hkd ?? 0);
        const pRoi = fmtSignedPct(p.roi_pct);
        return `
          <div class="pool-stat-chip ${hasBets ? "" : "is-empty"}">
            <div class="pool-stat-head">
              <span class="pool-stat-name">${escapeHtml(p.pool_label)}</span>
              <span class="mono-num text-muted">${p.won_bets ?? 0}/${p.settled_bets ?? 0}</span>
            </div>
            <div class="pool-stat-val mono-num ${hasBets ? pnlCls(pPnl) : "text-muted"}">
              ${hasBets ? `${fmtHkd(pPnl, true)} (${pRoi})` : "暫無已結算注單"}
            </div>
          </div>
        `;
      })
      .join("");

    bodyEl.innerHTML = `
      ${kpiHtml}
      ${tableHtml}
      <div class="pool-breakdown-section">
        <div class="res-subsection-title" style="margin-bottom:8px;">主實盤 V3.7 跨賽日分池累計損益明細</div>
        <div class="pool-breakdown-strip">${poolChipsHtml}</div>
      </div>
    `;
  }

  function renderModelSidebar(mState, evolutions) {
    if ($("hkjc-evo-count-badge")) $("hkjc-evo-count-badge").textContent = String(evolutions.length);
    const wGrid = $("hkjc-weights-grid");
    if (wGrid && mState.weights) {
      const latestDeltas = (evolutions[0] && evolutions[0].weight_deltas) || {};
      const items = [
        { key: "w_fundamental", label: "1. 近績與最佳時間速指 (GBDT)" },
        { key: "w_pace_iia", label: "2. 反 IIA 步速與當日檔位偏差" },
        { key: "w_nlp_censored", label: "3. 競賽事件受阻免責與反彈" },
        { key: "w_intent", label: "4. 王牌馬 / 減分 / 首戴配備戰意" },
        { key: "w_hetero_mc", label: "5. 異方差波動度 σᵢ 與位置穩定度" },
        { key: "w_microstructure", label: "6. 跨彩池聰明錢與馬會落飛指標" },
      ];
      const preRaces = Number(mState.offline_pretrained_races || 3850);
      const prePairs = Number(mState.offline_pretrained_pairs || 312400);
      const todayPairs = Number(
        hkjcState?.portfolio?.today_pairwise_samples ?? (mState.cumulative_metrics?.total_pairwise_samples || 0)
      );
      const topJockeys = Object.entries(mState.intraday_jockey_form || {})
        .sort((a, b) => Number(b[1]) - Number(a[1]))
        .slice(0, 3)
        .filter(([, v]) => Number(v) > 0.02)
        .map(([k, v]) => `${k}(+${Number(v).toFixed(2)})`)
        .join("、");

      const twoTierHeaderHtml = `
        <div class="weight-row-item" style="border-inline-start:4px solid var(--primary);">
          <div class="text-sage" style="font-size:12.5px;font-weight:800;">雙時間尺度學習架構 (Two-Timescale Adaptation)</div>
          <div class="text-muted" style="font-size:12px;margin-top:4px;line-height:1.55;">
            • <strong>離線預訓練先驗</strong>：${preRaces.toLocaleString()} 場 (${(prePairs / 10000).toFixed(1)}萬組 Plackett-Luce 配對)<br/>
            • <strong>慢速層 (結構權重)</strong>：L2 先驗錨定 + 全場累計 <span class="mono-num text-sage" style="font-weight:700;">+${todayPairs}</span> 組 C(N,2) 馬位加權梯度<br/>
            • <strong>快速層 (當日手風)</strong>：${topJockeys ? `今日超預期騎師 ${escapeHtml(topJockeys)}` : "隨每場完賽全場殘差即時更新"}
          </div>
        </div>
      `;

      wGrid.innerHTML =
        twoTierHeaderHtml +
        items
          .map((it) => {
            const w = Number(mState.weights[it.key] || 0);
            const d = Number(latestDeltas[it.key] || 0);
            const dStr =
              Math.abs(d) >= 0.0001
                ? `<span class="${d > 0 ? "pnl-pos" : "pnl-neg"} mono-num" style="font-size:11.5px;">(${d > 0 ? "+" : ""}${(d * 100).toFixed(2)}%)</span>`
                : "";
            return `
              <div class="weight-row-item">
                <div class="weight-row-top">
                  <span>${escapeHtml(it.label)}</span>
                  <span class="mono-num text-sage">${(w * 100).toFixed(1)}% ${dStr}</span>
                </div>
                <div class="prob-bar-track" style="max-inline-size:100%;margin-top:7px;">
                  <div class="prob-bar-fill" style="width:${Math.min(100, w * 260)}%"></div>
                </div>
              </div>
            `;
          })
          .join("");
    }

    const evoEl = $("hkjc-evolutions-list");
    if (!evoEl) return;
    if (evolutions.length === 0) {
      evoEl.innerHTML = `<div class="empty-cell">結算任一場次後將自動記錄模型升級歷程</div>`;
      return;
    }
    evoEl.innerHTML = evolutions
      .map((ev) => {
        const pnl = Number(ev.race_pnl_hkd || 0);
        const flaws = ev.flaws_detected || [];
        return `
          <div class="pos-card" style="border-inline-start:4px solid var(--primary);">
            <div class="pos-header">
              <div>
                <span class="badge badge-sage-soft mono-num">v${escapeHtml(ev.old_version)} → v${escapeHtml(ev.new_version)}</span>
                <strong style="font-size:13px;margin-left:6px;">R${ev.race_no} ${escapeHtml(ev.race_name)}</strong>
              </div>
              <span class="badge ${pnl >= 0 ? "badge-sage-soft" : "badge-danger"} mono-num">${fmtHkd(pnl, true)}</span>
            </div>
            <div class="mono-num text-muted" style="font-size:11.5px;margin-top:6px;">
              3.7損失 <strong class="text-sage">${Number(ev.benter2_log_loss).toFixed(3)}</strong> vs 1.0損失 ${Number(ev.benter1_log_loss).toFixed(3)}
            </div>
            ${flaws
              .slice(0, 2)
              .map(
                (f) => `
                  <div class="text-amber" style="font-size:12px;margin-top:5px;">
                    <strong>${escapeHtml(f.category)}：</strong>${escapeHtml(f.action)}
                  </div>
                `
              )
              .join("")}
          </div>
        `;
      })
      .join("");
  }

  function buildRaceTelegramPreview(race, bets, _mState, meeting) {
    if (!race) return "";
    const poolMap = {
      WIN: "獨贏",
      PLACE: "位置",
      QUINELLA: "連贏",
      PLACE_QUINELLA: "位置Q",
      FORECAST: "二重彩",
      TRIO: "單T",
    };
    const raceBets = (bets || []).filter((b) => b.race_id === race.race_id);
    const lines = [
      `${meeting.date || ""}｜第 ${race.race_no} 場｜${race.race_name}`,
      `建議投注策略及注碼：`,
    ];
    if (raceBets.length > 0) {
      raceBets.forEach((b) => {
        const pName = poolMap[b.pool_type] || b.pool_type;
        const cleanSel = String(b.selection_label || "").split(" (")[0].trim();
        lines.push(`• ${pName}：${cleanSel} — 注碼 ${fmtHkd(b.stake_hkd)}`);
      });
    } else if ((race.recommended_bets_preview || []).length > 0) {
      race.recommended_bets_preview.forEach((item) => {
        const pName = poolMap[item.pool_type] || item.pool_label || item.pool_type;
        lines.push(`• ${pName}：${item.selection_label} — 注碼 ${fmtHkd(item.stake_hkd)}`);
      });
    } else {
      lines.push(`• 本場無達標正期望值注項（建議觀望）`);
    }
    return lines.join("\n");
  }

  function renderTelegramSidebar(tg, tgLogs, selectedRace, bets) {
    if ($("hkjc-tg-count-badge")) $("hkjc-tg-count-badge").textContent = String(tgLogs.length);
    const pill = $("hkjc-tg-status-pill");
    if (pill) {
      if (tg.ready) {
        pill.className = "badge badge-sage-soft";
        pill.textContent = `Telegram 已連線 (${tg.chat_id})`;
      } else {
        pill.className = "badge badge-warning";
        pill.textContent = "待綁定 Bot Token & Chat ID";
      }
    }

    if (!settingsFormDirty) {
      if ($("hkjc-tg-token-hint")) {
        $("hkjc-tg-token-hint").textContent = tg.has_token
          ? `已設定 Token (${tg.bot_token_masked})`
          : "尚未設定 Bot Token（可向 @BotFather 申請並填入）";
      }
      if ($("hkjc-tg-chatid") && !$("hkjc-tg-chatid").value && tg.chat_id) {
        $("hkjc-tg-chatid").value = tg.chat_id;
      }
      if ($("hkjc-tg-enabled")) {
        $("hkjc-tg-enabled").checked = tg.enabled !== false;
      }
    }

    if ($("hkjc-tg-preview-box") && hkjcState) {
      $("hkjc-tg-preview-box").textContent = buildRaceTelegramPreview(
        selectedRace,
        bets,
        hkjcState.model_state || {},
        hkjcState.meeting_info || {}
      );
    }

    const listEl = $("hkjc-tg-logs-list");
    if (!listEl) return;
    if (tgLogs.length === 0) {
      listEl.innerHTML = `<div class="empty-cell">點擊「推播 TG」或結算場次後，系統將自動推送最新投注策略並記錄於此</div>`;
      return;
    }

    listEl.innerHTML = tgLogs
      .map((l) => {
        const stBadge =
          l.status === "SENT"
            ? `<span class="badge badge-sage-soft">已推播至 Telegram</span>`
            : l.status === "QUEUED_PREVIEW"
            ? `<span class="badge badge-recessed">策略報文預覽</span>`
            : `<span class="badge badge-danger">發送失敗</span>`;
        const errBox =
          l.status === "ERROR" && l.error_detail
            ? `<div class="tg-error-box">${escapeHtml(l.error_detail)}</div>`
            : "";
        const logTag =
          l.msg_type === "TRIPLE_TRIO_LOCK" || l.msg_type === "TRIPLE_TRIO_STRATEGY"
            ? `三T (頭關第 ${l.race_no} 場)`
            : l.msg_type === "DOUBLE_TRIO_LOCK" || l.msg_type === "DOUBLE_TRIO_STRATEGY"
            ? `孖T (頭關第 ${l.race_no} 場)`
            : l.msg_type === "POST_RACE_REPORT"
            ? `第 ${l.race_no} 場 結算結果`
            : `第 ${l.race_no} 場`;
        return `
          <div class="pos-card">
            <div class="pos-header">
              <span class="badge badge-recessed">${logTag} · ${fmtTimeHkt(l.created_at)}</span>
              ${stBadge}
            </div>
            ${errBox}
            <pre class="mono-num tg-log-pre">${escapeHtml(l.message_text)}</pre>
          </div>
        `;
      })
      .join("");
  }

  // =====================================================================
  // PROGRESSIVE ENHANCEMENTS & FALLBACKS (modern-web-guidance)
  // =====================================================================
  function setupScrollerFallbacks() {
    if (typeof CSS === "undefined" || !CSS.supports("animation-timeline", "scroll()")) {
      document.querySelectorAll(".scroller").forEach((scroller) => {
        if (!scroller.firstElementChild || !scroller.lastElementChild) return;
        const [start, end] = [document.createElement("div"), document.createElement("div")];
        [start, end].forEach((s) => {
          s.setAttribute("aria-hidden", "true");
          s.style.cssText = "flex:none;min-inline-size:1px;min-block-size:1px;pointer-events:none;";
        });
        scroller.prepend(start);
        scroller.append(end);
        const obs = new IntersectionObserver(
          (entries) => {
            entries.forEach(({ target, isIntersecting }) => {
              scroller.classList.toggle(target === start ? "more-start" : "more-end", !isIntersecting);
            });
          },
          { root: scroller }
        );
        obs.observe(start);
        obs.observe(end);
      });
    }
  }

  function setupKeyboardTablistFallback() {
    document.querySelectorAll('[role="tablist"]').forEach((tablist) => {
      tablist.addEventListener("keydown", (e) => {
        if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
        const tabs = Array.from(tablist.querySelectorAll('[role="tab"]:not(:disabled)'));
        if (tabs.length === 0) return;
        const idx = tabs.indexOf(document.activeElement);
        if (idx === -1) return;
        e.preventDefault();
        let nextIdx = idx;
        if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
        else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
        else if (e.key === "Home") nextIdx = 0;
        else if (e.key === "End") nextIdx = tabs.length - 1;
        tabs[nextIdx].focus();
        tabs[nextIdx].click();
      });
    });
  }

  // =====================================================================
  // EVENT BINDINGS
  // =====================================================================
  function bindEvents() {
    setupScrollerFallbacks();
    setupKeyboardTablistFallback();

    // 1. Two-View Switcher (Desktop/iPad segmented switcher + iPhone bottom dock + beforematch)
    $("view-tab-main")?.addEventListener("click", () => selectMainView("main", false));
    $("view-tab-analytics")?.addEventListener("click", () => selectMainView("analytics", false));
    $("mobile-dock-main")?.addEventListener("click", () => selectMainView("main", true));
    $("mobile-dock-analytics")?.addEventListener("click", () => selectMainView("analytics", true));

    $("view-panel-main")?.addEventListener("beforematch", () => selectMainView("main", false));
    $("view-panel-analytics")?.addEventListener("beforematch", () => selectMainView("analytics", false));

    // 2. View 2 Sub-tabs (with hidden="until-found" & beforematch)
    const subTabs = [$("subtab-quant"), $("subtab-ledger"), $("subtab-evolution"), $("subtab-tg")];
    const subPanels = [$("subpanel-quant"), $("subpanel-ledger"), $("subpanel-evolution"), $("subpanel-tg")];
    subTabs.forEach((tab) => {
      tab?.addEventListener("click", () => selectSubTab(tab));
    });
    subPanels.forEach((panel, idx) => {
      panel?.addEventListener("beforematch", () => {
        selectMainView("analytics", false);
        selectSubTab(subTabs[idx]);
      });
    });

    // 3. Light-dismiss dialog fallback (modern-web-guidance: light-dismiss-a-dialog)
    const tgModal = $("hkjc-telegram-modal");
    if (typeof HTMLDialogElement !== "undefined" && !("closedBy" in HTMLDialogElement.prototype)) {
      tgModal?.addEventListener("click", (event) => {
        if (event.target !== tgModal) return;
        const rect = tgModal.getBoundingClientRect();
        const isDialogContent =
          rect.top <= event.clientY &&
          event.clientY <= rect.top + rect.height &&
          rect.left <= event.clientX &&
          event.clientX <= rect.left + rect.width;
        if (isDialogContent) return;
        tgModal.close();
      });
    }

    $("open-tg-modal-btn")?.addEventListener("click", () => tgModal?.showModal());
    $("close-tg-modal-btn")?.addEventListener("click", () => tgModal?.close());

    // 4. Ledger Filter Chips
    const setFilterMode = (mode) => {
      betsFilterMode = mode;
      $("filter-bets-all")?.classList.toggle("active", mode === "all");
      $("filter-bets-race")?.classList.toggle("active", mode === "race");
      $("filter-bets-settled")?.classList.toggle("active", mode === "settled");
      if (hkjcState) renderBetsSidebar(hkjcState.paper_bets || [], selectedRaceId);
    };
    $("filter-bets-all")?.addEventListener("click", () => setFilterMode("all"));
    $("filter-bets-race")?.addEventListener("click", () => setFilterMode("race"));
    $("filter-bets-settled")?.addEventListener("click", () => setFilterMode("settled"));

    // 5. Race Selector Tabs (R1..R11)
    $("hkjc-race-tablist")?.addEventListener("click", (e) => {
      const btn = e.target.closest(".hkjc-race-tab");
      if (!btn) return;
      selectedRaceId = btn.dataset.raceId;
      if (hkjcState) {
        renderHkjc(hkjcState);
        const activeTab = $("hkjc-race-tablist")?.querySelector(`[data-race-id="${selectedRaceId}"]`);
        activeTab?.scrollIntoView({ block: "nearest", inline: "nearest", container: "nearest" });
      }
    });

    // 6-8. Race Settlement Actions (rely on renderHkjc to compute final disabled state on success)
    async function runSettleAction(btnId, endpoint, payloadBuilder, toastBuilder) {
      const btn = $(btnId);
      if (btn) btn.disabled = true;
      let syncedUi = false;
      try {
        const res = await apiPost(endpoint, payloadBuilder());
        const settledId = res.result?.settled_race?.race_id;
        if (settledId) selectedRaceId = settledId;
        renderHkjc(res.hkjc);
        syncedUi = true;
        showToast(toastBuilder(res));
      } catch (err) {
        showToast(`結算失敗：${err.message}`);
      } finally {
        if (btn && !syncedUi) btn.disabled = false;
      }
    }

    $("hkjc-settle-next-btn")?.addEventListener("click", () =>
      runSettleAction(
        "hkjc-settle-next-btn",
        "/api/hkjc/settle",
        () => ({}),
        (res) => {
          const evo = res.result?.evolution;
          return `第 ${evo?.race_no} 場完賽結算 (損益 ${fmtHkd(evo?.race_pnl_hkd, true)})，模型已升級至 v${evo?.new_version}`;
        }
      )
    );

    $("hkjc-settle-current-btn")?.addEventListener("click", () =>
      runSettleAction(
        "hkjc-settle-current-btn",
        "/api/hkjc/settle",
        () => ({ race_id: selectedRaceId }),
        (res) => {
          const evo = res.result?.evolution;
          return `第 ${evo?.race_no} 場已對比官方賽果結算並升級至 v${evo?.new_version}`;
        }
      )
    );

    $("hkjc-settle-all-btn")?.addEventListener("click", () =>
      runSettleAction(
        "hkjc-settle-all-btn",
        "/api/hkjc/settle-all",
        () => ({}),
        (res) => {
          const p = res.hkjc?.portfolio || {};
          return `全日 ${res.settled_count} 場逐場進化完成，累計實戰損益 ${fmtHkd(p.realized_pnl_hkd, true)} (ROI ${p.roi_pct >= 0 ? "+" : ""}${p.roi_pct}%)`;
        }
      )
    );

    // 9. Manual Live Sync with HKJC GraphQL
    $("hkjc-sync-btn")?.addEventListener("click", async () => {
      const btn = $("hkjc-sync-btn");
      if (btn) btn.disabled = true;
      try {
        const res = await apiPost("/api/hkjc/sync", {});
        renderHkjc(res.hkjc);
        showToast("已與香港賽馬會官方同步最新實時賠率與賽事狀態");
      } catch (err) {
        showToast(`同步失敗：${err.message}`);
      } finally {
        if (btn) btn.disabled = false;
      }
    });

    // 10. Auto Deploy Bets for Current Open Race
    $("hkjc-auto-bet-btn")?.addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/hkjc/auto-bet", {});
        renderHkjc(res.hkjc);
        if (res.placed_count > 0) {
          showToast(`已於臨場黃金窗口鎖定 ${res.placed_count} 筆 +EV 凱利策略注單`);
        } else {
          showToast("目前距開跑超過 2.5 分鐘（或彩池尚未開售），將於開跑前 2.5 分鐘自動鎖單並推播 Telegram");
        }
      } catch (err) {
        showToast(`部署失敗：${err.message}`);
      }
    });

    // 11. Editable Bankroll / Equity Form & Reset Race Day
    const eqInput = $("hkjc-kpi-equity-input");
    const bankrollForm = $("hkjc-bankroll-form");
    if (eqInput) {
      eqInput.addEventListener("input", () => {
        bankrollInputDirty = true;
        eqInput.setCustomValidity("");
        eqInput.removeAttribute("aria-invalid");
      });
      eqInput.addEventListener("blur", () => {
        if (!bankrollInputDirty) return;
        const cleaned = eqInput.value.replace(/[^0-9.]/g, "");
        const num = Number(cleaned);
        if (!cleaned || Number.isNaN(num) || num < 100) {
          eqInput.setCustomValidity("請輸入至少 HK$100 的有效投注淨值");
          eqInput.setAttribute("aria-invalid", "true");
        } else {
          eqInput.value = Math.round(num).toLocaleString("en-US");
        }
      });
    }
    if (bankrollForm) {
      bankrollForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        if (!eqInput) return;
        const cleaned = eqInput.value.replace(/[^0-9.]/g, "");
        const num = Number(cleaned);
        if (!cleaned || Number.isNaN(num) || num < 100) {
          eqInput.setCustomValidity("請輸入至少 HK$100 的有效投注淨值");
          eqInput.setAttribute("aria-invalid", "true");
          eqInput.reportValidity();
          eqInput.focus();
          return;
        }
        const saveBtn = $("hkjc-save-bankroll-btn");
        if (saveBtn) saveBtn.disabled = true;
        try {
          const res = await apiPost("/api/hkjc/bankroll", { equity_hkd: Math.round(num) });
          bankrollInputDirty = false;
          eqInput.setCustomValidity("");
          eqInput.removeAttribute("aria-invalid");
          renderHkjc(res.hkjc);
          showToast(`已將模擬投注額更新為 ${fmtHkd(res.hkjc?.portfolio?.equity_hkd)}，全場建議注碼已重算`);
        } catch (err) {
          showToast(`更新淨值失敗：${err.message}`);
        } finally {
          if (saveBtn) saveBtn.disabled = false;
        }
      });
    }

    $("hkjc-reset-day-btn")?.addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/hkjc/reset", { reset_model_weights: false });
        selectedRaceId = res.hkjc?.next_open_race_id || null;
        renderHkjc(res.hkjc);
        showToast(`已重置賽日進度（保留已進化模型 v${res.hkjc?.model_state?.version} 權重）`);
      } catch (err) {
        showToast(`重置失敗：${err.message}`);
      }
    });

    $("hkjc-reset-all-btn")?.addEventListener("click", async () => {
      try {
        const res = await apiPost("/api/hkjc/reset", { reset_model_weights: true });
        selectedRaceId = res.hkjc?.next_open_race_id || null;
        renderHkjc(res.hkjc);
        showToast(`已完全重置注單與模型權重回初始 v${res.hkjc?.model_state?.version || "3.7.0"}`);
      } catch (err) {
        showToast(`重置失敗：${err.message}`);
      }
    });

    // 12. Manual Bet Placement & Ledger Inspect Delegation
    const onBetClick = async (e) => {
      const inspectBtn = e.target.closest(".hkjc-inspect-ledger-btn");
      if (inspectBtn) {
        setFilterMode("race");
        selectMainView("analytics", true);
        selectSubTab($("subtab-ledger"));
        return;
      }

      const btn = e.target.closest(".hkjc-bet-btn");
      if (!btn) return;
      btn.disabled = true;
      try {
        const res = await apiPost("/api/hkjc/bet", {
          race_id: btn.dataset.raceId,
          pool_type: btn.dataset.poolType,
          selection_key: btn.dataset.selectionKey,
          stake_hkd: Number(btn.dataset.stake || 300),
        });
        renderHkjc(res.hkjc);
        showToast(`已新增策略注單：${res.bet?.selection_label} (${fmtHkd(res.bet?.stake_hkd)})`);
      } catch (err) {
        showToast(`下單失敗：${err.message}`);
      } finally {
        btn.disabled = false;
      }
    };
    $("hkjc-main-recommendations")?.addEventListener("click", onBetClick);
    $("hkjc-runners-tbody")?.addEventListener("click", onBetClick);
    $("hkjc-exotic-grid")?.addEventListener("click", onBetClick);

    // 13. Telegram Binding & Immediate Strategy Push Handlers
    const pushCurrentStrategyToTg = async () => {
      try {
        const res = await apiPost("/api/hkjc/telegram/push", { race_id: selectedRaceId });
        renderHkjc(res.hkjc);
        if (currentView === "analytics") {
          selectSubTab($("subtab-tg"));
        }
        showToast(res.push?.message || "已觸發 Telegram 策略推播");
      } catch (err) {
        showToast(`推播失敗：${err.message}`);
      }
    };

    $("hkjc-push-tg-btn")?.addEventListener("click", pushCurrentStrategyToTg);
    $("side-push-tg-btn")?.addEventListener("click", pushCurrentStrategyToTg);
    $("hkjc-push-tt-btn")?.addEventListener("click", async () => {
      const btn = $("hkjc-push-tt-btn");
      if (btn) btn.disabled = true;
      try {
        const res = await apiPost("/api/hkjc/triple-trio/push", {});
        renderHkjc(res.hkjc);
        selectSubTab($("subtab-tg"));
        showToast(res.push?.message || "已觸發三T (3T) 預測推播至 Telegram");
      } catch (err) {
        showToast(`3T 推播失敗：${err.message}`);
      } finally {
        if (btn) btn.disabled = false;
      }
    });
    $("hkjc-push-dt-btn")?.addEventListener("click", async () => {
      const btn = $("hkjc-push-dt-btn");
      if (btn) btn.disabled = true;
      try {
        const res = await apiPost("/api/hkjc/double-trio/push", {});
        renderHkjc(res.hkjc);
        selectSubTab($("subtab-tg"));
        showToast(res.push?.message || "已觸發孖T (DT) 預測推播至 Telegram");
      } catch (err) {
        showToast(`孖T 推播失敗：${err.message}`);
      } finally {
        if (btn) btn.disabled = false;
      }
    });

    $("hkjc-tg-form")?.addEventListener("input", () => {
      settingsFormDirty = true;
    });

    const saveTgConfig = async (andPush = false) => {
      try {
        const payload = {
          bot_token: $("hkjc-tg-token")?.value || "",
          chat_id: $("hkjc-tg-chatid")?.value || "",
          enabled: Boolean($("hkjc-tg-enabled")?.checked),
        };
        const res = await apiPost("/api/hkjc/telegram/config", payload);
        if ($("hkjc-tg-token")) $("hkjc-tg-token").value = "";
        settingsFormDirty = false;
        renderHkjc(res.hkjc);
        if (andPush) {
          await pushCurrentStrategyToTg();
          tgModal?.close();
        } else {
          showToast("Telegram 推播綁定已儲存");
        }
      } catch (err) {
        showToast(`儲存失敗：${err.message}`);
      }
    };

    $("hkjc-tg-form")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      await saveTgConfig(false);
    });

    $("test-tg-push-btn")?.addEventListener("click", async () => {
      await saveTgConfig(true);
    });
  }

  function connectWebSocket() {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${window.location.host}/ws`);
    ws.onopen = () => {
      $("ws-dot")?.classList.remove("offline");
    };
    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === "STATE_UPDATE" && msg.data?.hkjc) {
          renderHkjc(msg.data.hkjc);
        }
      } catch (err) {
        console.error("WS parse error", err);
      }
    };
    ws.onclose = () => {
      $("ws-dot")?.classList.add("offline");
      setTimeout(connectWebSocket, 3000);
    };
  }

  async function init() {
    updateHktClock();
    setInterval(updateHktClock, 1000);
    bindEvents();
    try {
      const resp = await fetch("/api/hkjc/state");
      if (resp.ok) {
        const data = await resp.json();
        if (data.hkjc) renderHkjc(data.hkjc);
      }
    } catch (err) {
      console.error("Initial HKJC state fetch error", err);
    }
    connectWebSocket();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
