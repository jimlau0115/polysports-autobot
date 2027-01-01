import json
import os
from typing import Any, Dict, Optional, Set

from aiohttp import WSMsgType, web

from app.config import BASE_DIR
from app.database import Database
from app.trading_engine import TradingEngine

STATIC_DIR = BASE_DIR / "static"
ADMIN_COOKIE_NAME = "poly_admin_token"


class PolySportsServer:
    def __init__(self) -> None:
        self.db = Database()
        self.ws_clients: Set[web.WebSocketResponse] = set()
        self.ws_tokens: Dict[web.WebSocketResponse, Optional[str]] = {}
        self.engine = TradingEngine(
            self.db,
            has_ws_clients_cb=lambda: bool(self.ws_clients),
        )
        self.engine.set_broadcast_callback(self.broadcast_ws)

    def _extract_token(self, request: web.Request) -> Optional[str]:
        return (
            request.headers.get("X-Admin-Token")
            or request.cookies.get(ADMIN_COOKIE_NAME)
            or request.query.get("token")
        )

    def _is_admin_request(self, request: web.Request) -> bool:
        token = self._extract_token(request)
        return self.db.verify_admin_token(token)

    def _state_for_request(self, request: web.Request, raw_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        st = raw_state if raw_state is not None else self.engine.get_full_state()
        return self.engine.sanitize_state_for_client(st, is_admin=self._is_admin_request(request))

    async def broadcast_ws(self, payload: Dict[str, Any]) -> None:
        if not self.ws_clients:
            return
        raw_state = payload.get("data") if payload.get("type") == "STATE_UPDATE" else None
        admin_msg = None
        public_msg = None

        stale = []
        for ws in list(self.ws_clients):
            if ws.closed:
                stale.append(ws)
                continue
            try:
                if raw_state is not None:
                    is_admin = self.db.verify_admin_token(self.ws_tokens.get(ws))
                    if is_admin:
                        if admin_msg is None:
                            admin_state = self.engine.sanitize_state_for_client(raw_state, is_admin=True)
                            admin_msg = json.dumps({"type": "STATE_UPDATE", "data": admin_state}, ensure_ascii=False)
                        await ws.send_str(admin_msg)
                    else:
                        if public_msg is None:
                            pub_state = self.engine.sanitize_state_for_client(raw_state, is_admin=False)
                            public_msg = json.dumps({"type": "STATE_UPDATE", "data": pub_state}, ensure_ascii=False)
                        await ws.send_str(public_msg)
                else:
                    await ws.send_str(json.dumps(payload, ensure_ascii=False))
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.ws_clients.discard(ws)
            self.ws_tokens.pop(ws, None)

    async def on_startup(self, app: web.Application) -> None:
        await self.engine.start()

    async def on_cleanup(self, app: web.Application) -> None:
        await self.engine.stop()
        for ws in list(self.ws_clients):
            await ws.close()
        self.ws_clients.clear()
        self.ws_tokens.clear()

    # --- Auth Handlers ---
    async def handle_auth_login(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            password = str(body.get("password", "")).strip()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)

        if not self.db.verify_admin_password(password):
            return web.json_response(
                {"ok": False, "error": "❌ 管理員密碼不正確，請重新輸入"},
                status=401,
            )

        token = self.db.create_admin_token()
        state = self.engine.sanitize_state_for_client(self.engine.get_full_state(), is_admin=True)
        resp = web.json_response({"ok": True, "token": token, "state": state})
        resp.set_cookie(
            ADMIN_COOKIE_NAME,
            token,
            max_age=86400 * 30,
            httponly=True,
            samesite="Lax",
            path="/",
        )
        return resp

    async def handle_auth_logout(self, request: web.Request) -> web.Response:
        state = self.engine.sanitize_state_for_client(self.engine.get_full_state(), is_admin=False)
        resp = web.json_response({"ok": True, "state": state})
        resp.del_cookie(ADMIN_COOKIE_NAME, path="/")
        return resp

    async def handle_auth_change_password(self, request: web.Request) -> web.Response:
        if not self._is_admin_request(request):
            return web.json_response(
                {"ok": False, "auth_required": True, "error": "🔒 請先登入管理員密碼"},
                status=401,
            )
        try:
            body = await request.json()
            curr_pw = str(body.get("current_password", "")).strip()
            new_pw = str(body.get("new_password", "")).strip()
            ok = self.db.update_admin_password(curr_pw, new_pw)
            if not ok:
                return web.json_response({"ok": False, "error": "目前密碼不正確"}, status=400)
            new_token = self.db.create_admin_token()
            state = self.engine.sanitize_state_for_client(self.engine.get_full_state(), is_admin=True)
            resp = web.json_response({"ok": True, "token": new_token, "state": state})
            resp.set_cookie(
                ADMIN_COOKIE_NAME,
                new_token,
                max_age=86400 * 30,
                httponly=True,
                samesite="Lax",
                path="/",
            )
            return resp
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    # --- Core Handlers ---
    async def handle_index(self, request: web.Request) -> web.FileResponse:
        return web.FileResponse(STATIC_DIR / "index.html")

    async def handle_health(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "ok",
                "service": "HKJC-Quant-AutoTrader",
                "bot_enabled": True,
                "scan_count": self.engine.scan_count,
                "active_data_source": self.engine.active_data_source,
                "loop_interval_sec": self.engine.hkjc.recommended_loop_interval_sec(),
            }
        )

    async def handle_get_state(self, request: web.Request) -> web.Response:
        return web.json_response(self._state_for_request(request))

    async def handle_manual_scan(self, request: web.Request) -> web.Response:
        raw_state = await self.engine.run_single_scan(force_state=True)
        return web.json_response({"ok": True, "state": self._state_for_request(request, raw_state)})

    # --- HKJC Gu Minggao & Bill Benter 3.7+ Self-Evolving Quant & Paper Betting Handlers ---
    async def handle_hkjc_state(self, request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "hkjc": self.engine.hkjc.get_state()})

    async def handle_hkjc_config(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": False,
                "error": "🔒 策略與風控參數已由系統鎖定保護，僅由賽後自進化引擎自動優化，禁止人為修改。",
            },
            status=403,
        )

    async def handle_hkjc_bankroll(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            raw_val = (
                str(body.get("equity_hkd") or body.get("initial_bankroll_hkd") or "")
                .replace(",", "")
                .replace("$", "")
                .replace("HK", "")
                .strip()
            )
            target_equity = float(raw_val)
            self.engine.hkjc.update_bankroll_hkd(target_equity)
            raw_state = self.engine.get_full_state()
            await self.broadcast_ws({"type": "STATE_UPDATE", "data": raw_state})
            return web.json_response(
                {"ok": True, "hkjc": raw_state["hkjc"], "state": self._state_for_request(request, raw_state)}
            )
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def handle_hkjc_telegram_config(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            tg_cfg = self.engine.hkjc.update_telegram_config(body)
            raw_state = self.engine.get_full_state()
            await self.broadcast_ws({"type": "STATE_UPDATE", "data": raw_state})
            return web.json_response({"ok": True, "telegram": tg_cfg, "hkjc": raw_state["hkjc"]})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def handle_hkjc_telegram_push(self, request: web.Request) -> web.Response:
        try:
            try:
                body = await request.json()
            except Exception:
                body = {}
            race_id = body.get("race_id")
            push_res = await self.engine.hkjc.push_race_strategy_to_telegram(race_id=race_id)
            raw_state = self.engine.get_full_state()
            await self.broadcast_ws({"type": "STATE_UPDATE", "data": raw_state})
            return web.json_response({"ok": True, "push": push_res, "hkjc": raw_state["hkjc"]})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def handle_hkjc_triple_trio_push(self, request: web.Request) -> web.Response:
        try:
            try:
                body = await request.json()
            except Exception:
                body = {}
            pool_id = body.get("pool_id")
            push_res = await self.engine.hkjc.push_triple_trio_to_telegram(pool_id=pool_id)
            raw_state = self.engine.get_full_state()
            await self.broadcast_ws({"type": "STATE_UPDATE", "data": raw_state})
            return web.json_response({"ok": True, "push": push_res, "hkjc": raw_state["hkjc"]})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def handle_hkjc_double_trio_push(self, request: web.Request) -> web.Response:
        try:
            try:
                body = await request.json()
            except Exception:
                body = {}
            pool_id = body.get("pool_id")
            push_res = await self.engine.hkjc.push_double_trio_to_telegram(pool_id=pool_id)
            raw_state = self.engine.get_full_state()
            await self.broadcast_ws({"type": "STATE_UPDATE", "data": raw_state})
            return web.json_response({"ok": True, "push": push_res, "hkjc": raw_state["hkjc"]})
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def handle_hkjc_bet(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
            race_id = str(body.get("race_id", ""))
            pool_type = str(body.get("pool_type", "WIN"))
            selection_key = str(body.get("selection_key", ""))
            stake_hkd = float(body.get("stake_hkd", 200.0))
            bet = self.engine.hkjc.place_manual_paper_bet(
                race_id=race_id,
                pool_type=pool_type,
                selection_key=selection_key,
                stake_hkd=stake_hkd,
            )
            raw_state = self.engine.get_full_state()
            await self.broadcast_ws({"type": "STATE_UPDATE", "data": raw_state})
            return web.json_response(
                {"ok": True, "bet": bet, "hkjc": raw_state["hkjc"], "state": self._state_for_request(request, raw_state)}
            )
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def handle_hkjc_auto_bet(self, request: web.Request) -> web.Response:
        try:
            try:
                body = await request.json()
            except Exception:
                body = {}
            force_manual = bool(body.get("force_manual", False))
            placed = self.engine.hkjc.auto_place_paper_bets_for_open_races(force_manual=force_manual)
            if placed:
                locked_rid = str(placed[0].get("race_id") or "")
                target_race = next((r for r in self.engine.hkjc.races if r["race_id"] == locked_rid), None)
                tg_cfg = self.engine.hkjc.get_telegram_config(mask_token=True)
                if (
                    target_race
                    and tg_cfg.get("enabled", True)
                    and tg_cfg.get("auto_push_pre_race", True)
                    and not self.engine.hkjc._has_final_locked_push(locked_rid)
                ):
                    msg_text = self.engine.hkjc.format_race_strategy_telegram_message(target_race)
                    push_res = await self.engine.hkjc.send_telegram_message(
                        text=msg_text,
                        race_id=locked_rid,
                        race_no=int(target_race.get("race_no") or 0),
                        msg_type="PRE_RACE_FINAL_LOCK",
                    )
                    if push_res.get("status") in ("SENT", "QUEUED_PREVIEW"):
                        self.engine.hkjc._locked_t5_race_ids.add(locked_rid)
            raw_state = self.engine.get_full_state()
            await self.broadcast_ws({"type": "STATE_UPDATE", "data": raw_state})
            return web.json_response(
                {"ok": True, "placed_count": len(placed), "hkjc": raw_state["hkjc"], "state": self._state_for_request(request, raw_state)}
            )
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def handle_hkjc_settle(self, request: web.Request) -> web.Response:
        try:
            try:
                body = await request.json()
            except Exception:
                body = {}
            race_id = body.get("race_id")
            result = self.engine.hkjc.settle_race_and_evolve(race_id=race_id)
            tg_push = await self.engine.hkjc.auto_push_after_settlement(result)
            raw_state = self.engine.get_full_state()
            await self.broadcast_ws({"type": "STATE_UPDATE", "data": raw_state})
            return web.json_response(
                {
                    "ok": True,
                    "result": result,
                    "telegram_push": tg_push,
                    "hkjc": raw_state["hkjc"],
                    "state": self._state_for_request(request, raw_state),
                }
            )
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def handle_hkjc_settle_all(self, request: web.Request) -> web.Response:
        try:
            results = []
            for r in list(self.engine.hkjc.races):
                has_res = any(ru.get("_actual_final_pos") == 1 for ru in r.get("runners", []))
                if r["status"] != "SETTLED" and has_res:
                    res = self.engine.hkjc.settle_race_and_evolve(race_id=r["race_id"])
                    await self.engine.hkjc.auto_push_after_settlement(res)
                    results.append(res)
            if not results:
                raise ValueError("目前尚無已公佈正式賽果之待結算場次（系統將於完賽後自動結算並進化）。")
            raw_state = self.engine.get_full_state()
            await self.broadcast_ws({"type": "STATE_UPDATE", "data": raw_state})
            return web.json_response(
                {
                    "ok": True,
                    "settled_count": len(results),
                    "results": results,
                    "hkjc": raw_state["hkjc"],
                    "state": self._state_for_request(request, raw_state),
                }
            )
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def handle_hkjc_reset(self, request: web.Request) -> web.Response:
        try:
            try:
                body = await request.json()
            except Exception:
                body = {}
            reset_weights = bool(body.get("reset_model_weights", False))
            self.engine.hkjc.reset_meeting(reset_model_weights=reset_weights)
            raw_state = self.engine.get_full_state()
            await self.broadcast_ws({"type": "STATE_UPDATE", "data": raw_state})
            return web.json_response(
                {"ok": True, "hkjc": raw_state["hkjc"], "state": self._state_for_request(request, raw_state)}
            )
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def handle_hkjc_sync(self, request: web.Request) -> web.Response:
        try:
            await self.engine.hkjc.sync_live_hkjc_data(force_refresh_cards=False)
            raw_state = self.engine.get_full_state()
            await self.broadcast_ws({"type": "STATE_UPDATE", "data": raw_state})
            return web.json_response(
                {"ok": True, "hkjc": raw_state["hkjc"], "state": self._state_for_request(request, raw_state)}
            )
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=25.0)
        await ws.prepare(request)
        token = self._extract_token(request)
        self.ws_clients.add(ws)
        self.ws_tokens[ws] = token
        try:
            is_admin = self.db.verify_admin_token(token)
            init_state = self.engine.sanitize_state_for_client(self.engine.get_full_state(), is_admin=is_admin)
            await ws.send_str(json.dumps({"type": "STATE_UPDATE", "data": init_state}, ensure_ascii=False))
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    if msg.data == "ping":
                        await ws.send_str(json.dumps({"type": "PONG"}))
                    else:
                        try:
                            parsed = json.loads(msg.data)
                            if parsed.get("type") == "AUTH":
                                new_tok = parsed.get("token")
                                self.ws_tokens[ws] = new_tok
                                adm = self.db.verify_admin_token(new_tok)
                                st = self.engine.sanitize_state_for_client(self.engine.get_full_state(), is_admin=adm)
                                await ws.send_str(json.dumps({"type": "STATE_UPDATE", "data": st}, ensure_ascii=False))
                        except Exception:
                            pass
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            self.ws_clients.discard(ws)
            self.ws_tokens.pop(ws, None)
        return ws


@web.middleware
async def no_cache_middleware(request: web.Request, handler):
    resp = await handler(request)
    if isinstance(resp, web.StreamResponse):
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        resp.headers["Pragma"] = "no-cache"
        resp.headers["Expires"] = "0"
    return resp


def create_app() -> web.Application:
    srv = PolySportsServer()
    app = web.Application(middlewares=[no_cache_middleware])
    app.on_startup.append(srv.on_startup)
    app.on_cleanup.append(srv.on_cleanup)

    app.router.add_get("/", srv.handle_index)
    app.router.add_get("/hkjc", srv.handle_index)
    app.router.add_get("/api/health", srv.handle_health)
    app.router.add_post("/api/auth/login", srv.handle_auth_login)
    app.router.add_post("/api/auth/logout", srv.handle_auth_logout)
    app.router.add_post("/api/auth/password", srv.handle_auth_change_password)
    app.router.add_get("/api/state", srv.handle_get_state)
    app.router.add_post("/api/scan", srv.handle_manual_scan)
    app.router.add_get("/api/hkjc/state", srv.handle_hkjc_state)
    app.router.add_post("/api/hkjc/config", srv.handle_hkjc_config)
    app.router.add_post("/api/hkjc/bankroll", srv.handle_hkjc_bankroll)
    app.router.add_post("/api/hkjc/bet", srv.handle_hkjc_bet)
    app.router.add_post("/api/hkjc/auto-bet", srv.handle_hkjc_auto_bet)
    app.router.add_post("/api/hkjc/settle", srv.handle_hkjc_settle)
    app.router.add_post("/api/hkjc/settle-all", srv.handle_hkjc_settle_all)
    app.router.add_post("/api/hkjc/reset", srv.handle_hkjc_reset)
    app.router.add_post("/api/hkjc/sync", srv.handle_hkjc_sync)
    app.router.add_post("/api/hkjc/telegram/config", srv.handle_hkjc_telegram_config)
    app.router.add_post("/api/hkjc/telegram/push", srv.handle_hkjc_telegram_push)
    app.router.add_post("/api/hkjc/triple-trio/push", srv.handle_hkjc_triple_trio_push)
    app.router.add_post("/api/hkjc/double-trio/push", srv.handle_hkjc_double_trio_push)
    app.router.add_get("/ws", srv.handle_ws)
    app.router.add_static("/static/", path=str(STATIC_DIR), name="static")
    return app


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    host = os.getenv("HOST", "0.0.0.0")
    print(f"🚀 HKJC Quant 3.7 Auto-Trading System starting on http://{host}:{port}")
    web.run_app(create_app(), host=host, port=port, print=None)
