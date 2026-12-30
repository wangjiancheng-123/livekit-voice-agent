import asyncio
import hmac
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import Settings
from .endpoint import predict
from .gateway import LiveKitGateway
from .metrics import Metrics
from .providers import Demo, Real, silero
from .store import MemoryStore

DIST = Path(__file__).resolve().parents[1] / "dist"
SHUTDOWN_TIMEOUT = 10


class Service:
    def __init__(self, cfg):
        self.cfg = cfg
        self.metrics = Metrics()
        self.store = MemoryStore(cfg.ttl, capacity=cfg.max_sessions * 8)
        self.gateways = {}
        self.retiring = set()
        self.lock = asyncio.Lock()
        self.rate_bucket = 0
        self.rate_count = 0
        self.providers = Real(cfg, self.metrics) if cfg.mode == "real" else Demo()
        if cfg.mode == "demo" and cfg.vad_mode == "silero":
            self.providers.vad = silero
        self.reaper = None

    def rate_check(self):
        bucket = int(time.monotonic()) // 10
        if self.rate_bucket != bucket:
            self.rate_bucket, self.rate_count = bucket, 0
        self.rate_count += 1
        if self.rate_count > max(30, self.cfg.max_sessions * 5):
            raise HTTPException(429, "连接请求过多")

    def retire(self, gateway):
        # Invalidate synchronously while the session mapping is still protected.
        gateway.core.closed.set()
        task = asyncio.create_task(gateway.close())
        self.retiring.add(task)

        def finished(done):
            self.retiring.discard(done)
            if not done.cancelled() and done.exception() is not None:
                self.metrics.count("gateway_close_failure")

        task.add_done_callback(finished)

    async def shutdown(self):
        async with self.lock:
            for gateway in self.gateways.values():
                self.retire(gateway)
            self.gateways.clear()
        if self.retiring:
            _, pending = await asyncio.wait(self.retiring, timeout=SHUTDOWN_TIMEOUT)
            if pending:
                self.metrics.count("gateway_shutdown_timeout", len(pending))
        await self.providers.close()

    async def reap(self):
        while True:
            await asyncio.sleep(1)
            now = time.monotonic()
            async with self.lock:
                for sid, gateway in list(self.gateways.items()):
                    core = gateway.core
                    idle = self.cfg.idle if core.joined else 25
                    if core.closed.is_set() or now - core.last_seen > idle:
                        self.gateways.pop(sid)
                        self.metrics.count("connection_closed")
                        self.store.renew(core.session)
                        self.retire(gateway)
                    else:
                        self.store.renew(core.session)
                self.store.purge()

    async def open(self, body):
        async with self.lock:
            sid, credential = body.get("session_id"), body.get("resume_token")
            if sid is None and credential is None:
                session = None
            elif isinstance(sid, str) and isinstance(credential, str):
                try:
                    session = self.store.authenticate(sid, credential)
                except PermissionError:
                    self.metrics.count("invalid_resume")
                    raise HTTPException(403, "恢复凭证无效或已过期") from None
            else:
                raise HTTPException(400, "缺少恢复参数")
            prior = self.gateways.get(sid)
            if prior is None and len(self.gateways) >= self.cfg.max_sessions:
                self.metrics.count("connection_capacity")
                raise HTTPException(503, "会话已满")
            if session is None:
                try:
                    session, credential = self.store.create()
                except OverflowError:
                    raise HTTPException(503, "会话存储已满") from None
            session.version += 1
            self.store.renew(session)
            try:
                gateway = LiveKitGateway(self.cfg, session, self.providers, self.metrics)
            except Exception:
                session.version -= 1
                if sid is None:
                    self.store.sessions.pop(session.id, None)
                raise HTTPException(503, "LiveKit 房间暂时不可用") from None
            if prior:
                self.retire(prior)
            self.gateways[session.id] = gateway
        try:
            await gateway.open()
            if not gateway.core.live():
                raise RuntimeError("connection replaced during setup")
            invite = gateway.invite()
        except BaseException as error:
            async with self.lock:
                if self.gateways.get(session.id) is gateway:
                    self.gateways.pop(session.id)
                    if sid is None:
                        self.store.sessions.pop(session.id, None)
                    self.retire(gateway)
            if isinstance(error, asyncio.CancelledError) and asyncio.current_task().cancelling():
                raise
            self.metrics.count("livekit_connect_failed")
            raise HTTPException(503, "LiveKit 房间暂时不可用") from None
        self.metrics.count("session_resumed" if sid else "session_created")
        return {**invite, "resume_token": credential, "mode": self.cfg.mode}

    async def delete(self, body):
        async with self.lock:
            sid, token = body.get("session_id"), body.get("resume_token")
            if not isinstance(sid, str) or not isinstance(token, str):
                raise HTTPException(400, "缺少会话凭证")
            try:
                self.store.authenticate(sid, token)
            except PermissionError:
                raise HTTPException(403, "恢复凭证无效或已过期") from None
            self.store.sessions.pop(sid)
            gateway = self.gateways.pop(sid, None)
            if gateway:
                self.retire(gateway)


async def checked_body(request, cfg):
    if request.headers.get("origin") != cfg.origin:
        raise HTTPException(403, "Origin 不受信任")
    authorize(request, cfg)
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        raise HTTPException(415, "需要 JSON 请求")
    data = bytearray()
    try:
        async with asyncio.timeout(3):
            async for chunk in request.stream():
                if len(data) + len(chunk) > 2048:
                    raise HTTPException(413, "请求过大")
                data.extend(chunk)
    except TimeoutError:
        raise HTTPException(408, "读取请求超时") from None
    try:
        body = json.loads(data)
    except (ValueError, RecursionError):
        raise HTTPException(400, "JSON 无效") from None
    if not isinstance(body, dict):
        raise HTTPException(400, "需要 JSON 对象")
    return body


def authorize(request, cfg):
    supplied = request.headers.get("authorization", "")
    if cfg.access_key and not hmac.compare_digest(supplied.encode(), ("Bearer " + cfg.access_key).encode()):
        raise HTTPException(401, "访问密钥无效")


def create_app(cfg=None):
    cfg = cfg or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        logging.getLogger("uvicorn.error.voice").setLevel(logging.INFO)
        if cfg.eot_mode == "hybrid" and not cfg.eot_fixed:
            await asyncio.to_thread(predict, bytes(32000), 16000)
        app.state.voice = service = Service(cfg)
        service.reaper = asyncio.create_task(service.reap())
        try:
            yield
        finally:
            service.reaper.cancel()
            await asyncio.gather(service.reaper, return_exceptions=True)
            await service.shutdown()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    host = urlsplit(cfg.origin).hostname
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[host, "127.0.0.1"] if host == "localhost" else [host])

    @app.middleware("http")
    async def headers(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            f"default-src 'self'; connect-src 'self' {cfg.lk_url}; script-src 'self'; "
            "style-src 'self'; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    @app.get("/")
    async def home():
        if (DIST / "index.html").is_file():
            return FileResponse(DIST / "index.html")
        return HTMLResponse("<p>Run <code>npm ci</code> and <code>npm run build</code>.</p>", 503)

    @app.get("/healthz")
    async def health():
        return {"ok": True}

    @app.get("/readyz")
    async def ready(request: Request):
        if request.app.state.voice.reaper.done() or not (DIST / "index.html").is_file():
            raise HTTPException(503, "frontend build or worker unavailable")
        # Reachability probe checks the signal port, without creating a billable room.
        url = urlsplit(cfg.lk_url)
        secure = url.scheme == "wss"
        try:
            async with asyncio.timeout(1):
                _, writer = await asyncio.open_connection(url.hostname, url.port or (443 if secure else 80),
                                                          ssl=True if secure else None)
                writer.close()
                await writer.wait_closed()
        except (OSError, TimeoutError):
            raise HTTPException(503, "LiveKit signal port unavailable") from None
        return {"ok": True, "mode": cfg.mode, "playback": cfg.playback_mode, "agent_enabled": cfg.agent_enabled,
                "eot": "fixed" if cfg.eot_fixed else cfg.eot_mode,
                "music_enabled": bool(getattr(request.app.state.voice.providers, "music", None))}

    @app.get("/api/metrics")
    async def metrics(request: Request):
        authorize(request, cfg)
        service = request.app.state.voice
        return {"active_connections": len(service.gateways), **service.metrics.snapshot()}

    @app.post("/api/session")
    async def session(request: Request):
        service = request.app.state.voice
        service.rate_check()
        return await service.open(await checked_body(request, cfg))

    @app.post("/api/music/{task_id}/audio")
    async def music_audio(task_id: str, request: Request):
        service = request.app.state.voice
        service.rate_check()
        body = await checked_body(request, cfg)
        client = getattr(service.providers, "music", None)
        sid, token = body.get("session_id"), body.get("resume_token")
        if not client or not isinstance(sid, str) or not isinstance(token, str):
            raise HTTPException(404, "音乐不可用")
        try:
            session = service.store.authenticate(sid, token)
        except PermissionError:
            raise HTTPException(403, "恢复凭证无效或已过期") from None
        if session.music.records.get(task_id, {}).get("status") != "succeeded":
            raise HTTPException(404, "音乐不可用")
        try:
            data = await client.audio(session.music, task_id)
        except (httpx.HTTPError, ValueError):
            raise HTTPException(502, "读取音乐失败") from None
        if service.store.sessions.get(sid) is not session:
            raise HTTPException(403, "会话已失效")
        return Response(data, media_type="audio/wav",
                        headers={"Content-Disposition": f'attachment; filename="{task_id}.wav"'})

    @app.delete("/api/session", status_code=204)
    async def delete(request: Request):
        service = request.app.state.voice
        service.rate_check()
        await service.delete(await checked_body(request, cfg))
        return Response(status_code=204)

    if DIST.is_dir():
        app.mount("/", StaticFiles(directory=DIST), name="site")
    return app
