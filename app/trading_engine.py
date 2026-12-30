import asyncio
import time
from typing import Any, Callable, Coroutine, Dict, Optional

from app.database import Database, utc_now_iso
from app.hkjc_engine import HkjcQuantEngine


class TradingEngine:
    """Lightweight HKJC-focused background scheduler and WebSocket state coordinator."""

    def __init__(
        self,
        db: Database,
        poly_client: Any = None,
        has_ws_clients_cb: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.db = db
        self.poly_client = poly_client
        self.hkjc = HkjcQuantEngine(db)
        self.active_data_source: str = self.hkjc.sync_source or "INITIALIZING"
        self.last_scan_at: Optional[str] = self.hkjc.last_sync_at
        self.scan_count: int = 0
        self.last_scan_duration_ms: int = 0
        self.is_scanning: bool = False
        self._running: bool = False
        self._task: Optional[asyncio.Task] = None
        self._ws_broadcast_cb: Optional[Callable[[Dict[str, Any]], Coroutine[Any, Any, None]]] = None
        self._has_ws_clients_cb = has_ws_clients_cb
        self._lock = asyncio.Lock()

    def set_broadcast_callback(
        self, cb: Callable[[Dict[str, Any]], Coroutine[Any, Any, None]]
    ) -> None:
        self._ws_broadcast_cb = cb

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self.db.add_log(
            level="INFO",
            trading_mode="PAPER",
            message="HKJC Quant 賽馬自進化引擎已啟動（純賽馬輕量模式）",
        )
        await self.run_single_scan(force_state=False)
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _loop(self) -> None:
        while self._running:
            interval = max(5, int(self.hkjc.recommended_loop_interval_sec()))
            await asyncio.sleep(interval)
            try:
                await self.run_single_scan(force_state=False)
            except Exception as exc:
                self.db.add_log(
                    level="ERROR",
                    trading_mode="PAPER",
                    message=f"HKJC 背景排程發生異常: {exc}",
                )

    async def run_single_scan(self, force_state: bool = True) -> Optional[Dict[str, Any]]:
        async with self._lock:
            self.is_scanning = True
            t0 = time.perf_counter()
            changed = False
            try:
                changed = bool(await self.hkjc.maybe_auto_progress())
                self.active_data_source = self.hkjc.sync_source
            except Exception as exc:
                self.db.add_log(
                    level="WARN",
                    trading_mode="PAPER",
                    message=f"HKJC 賽馬自進化引擎更新異常: {exc}",
                )

            self.scan_count += 1
            self.last_scan_at = utc_now_iso()
            self.last_scan_duration_ms = int((time.perf_counter() - t0) * 1000)
            self.is_scanning = False

        has_ws = self._has_ws_clients_cb() if self._has_ws_clients_cb is not None else bool(self._ws_broadcast_cb)
        if not force_state and not (has_ws and changed):
            return None

        state = self.get_full_state()
        if self._ws_broadcast_cb and (has_ws or force_state):
            await self._ws_broadcast_cb({"type": "STATE_UPDATE", "data": state})
        return state

    def get_full_state(self) -> Dict[str, Any]:
        return {
            "server_time": utc_now_iso(),
            "engine": {
                "bot_enabled": True,
                "trading_mode": "PAPER",
                "active_data_source": self.active_data_source,
                "scan_count": self.scan_count,
                "last_scan_at": self.last_scan_at,
                "last_scan_duration_ms": self.last_scan_duration_ms,
                "loop_interval_sec": self.hkjc.recommended_loop_interval_sec(),
            },
            "hkjc": self.hkjc.get_state(),
        }

    def sanitize_state_for_client(self, state: Dict[str, Any], is_admin: bool) -> Dict[str, Any]:
        out = dict(state)
        out["auth"] = {"is_admin": bool(is_admin)}
        return out
