import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from agent import ChatFinishEvent, ToolCallEvent, ToolSchema, ToolStatus
from voice.app import Service, create_app
from voice.config import Settings
from voice.gateway import LiveKitGateway
from voice.runtime import Connection, Response


def test_origin_access_limits_and_health():
    with TestClient(create_app(Settings(access_key="local-test")), base_url="http://localhost:8000") as client:
        origin = {"origin": "http://localhost:8000"}
        authenticated = {**origin, "authorization": "Bearer local-test"}
        assert client.get("/healthz").status_code == 200
        assert client.post("/api/session", json={}).status_code == 403
        assert client.post("/api/session", json={}, headers=origin).status_code == 401
        fail = client.post("/api/session", json={"session_id": "fake", "resume_token": "wrong"},
                           headers=authenticated)
        assert fail.status_code == 403
        assert client.post("/api/session", json={"padding": "x" * 3000}, headers=authenticated).status_code == 413
        assert client.get("/api/metrics", headers=authenticated).json()["counters"]["invalid_resume"] == 1


class TestGateway:
    __test__ = False

    def __init__(self, cfg, session, providers, metrics):
        self.core = Connection(cfg, session, providers, metrics, self.send)
        self.closing = asyncio.Event()
        self.release = asyncio.Event()

    async def send(self, packet):
        pass

    async def open(self):
        self.core.start()

    def invite(self):
        return {"session_id": self.core.session.id, "connection_version": self.core.version}

    async def close(self):
        await self.core.close()
        self.closing.set()
        await self.release.wait()


@pytest.mark.parametrize("operation", ["resume", "delete"])
async def test_session_replacement_is_atomic_while_old_tool_and_gateway_stall(monkeypatch, operation):
    monkeypatch.setattr("voice.app.LiveKitGateway", TestGateway)
    service = Service(Settings(agent_enabled=True))
    started, cancelled, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def slow():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            await release.wait()
            return {"late": True}

    async def events(*args, **kwargs):
        yield ToolCallEvent("a", "slow", "{}")
        yield ChatFinishEvent("tool_calls")

    invite = await service.open({})
    sid = invite["session_id"]
    old = service.gateways[sid]
    core = old.core
    core.agent_loop.chat_events = events
    executor = core.agent_loop.executor
    executor.registry.register(ToolSchema("slow", "test", {"type": "object"}), slow)
    resp = core.response = Response(1, core.session.add_turn("test"), "trace", time.monotonic())
    resp.task = core.spawn(core.reply(resp))
    try:
        async with asyncio.timeout(1):
            await started.wait()
            if operation == "resume":
                renewed = await service.open(invite)
                assert renewed["connection_version"] == 2
                assert service.gateways[sid].core.live()
            else:
                await service.delete(invite)
                assert sid not in service.gateways
            assert not core.live()
            await cancelled.wait()
            await old.closing.wait()
            other = await service.open({})
            assert service.gateways[other["session_id"]].core.live()
            assert not service.lock.locked() and service.retiring
            assert resp.executions["a"].status == ToolStatus.UNKNOWN
            assert not resp.turn.heard and not core.tasks
            release.set()
            await asyncio.gather(*executor.pending)
            assert not executor.pending and not resp.turn.heard
    finally:
        release.set()
        old.release.set()
        for gateway in service.gateways.values():
            gateway.release.set()
        await service.shutdown()
    assert not service.retiring


async def test_close_has_bounded_wait_for_cancellation_resistant_connection_task(monkeypatch):
    monkeypatch.setattr("voice.runtime.TASK_CLOSE_TIMEOUT", 0.02)
    service = Service(Settings())
    core = TestGateway(service.cfg, service.store.create()[0], service.providers, service.metrics).core
    started, release = asyncio.Event(), asyncio.Event()

    async def slow():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()

    task = core.spawn(slow())
    try:
        await started.wait()
        await asyncio.wait_for(core.close(), 1)
        assert not core.live() and not task.done()
        assert core.metrics.counters["connection_close_timeout"] == 1
    finally:
        release.set()
        await task
    assert not core.tasks


async def test_gateway_shutdown_does_not_wait_forever_for_sdk(monkeypatch):
    service = Service(Settings())
    gateway = LiveKitGateway(service.cfg, service.store.create()[0], service.providers, service.metrics)
    release = asyncio.Event()

    async def disconnect():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()

    monkeypatch.setattr(gateway.room, "disconnect", disconnect)
    wait = gateway.wait_cleanup

    async def short_wait(task, seconds, stage):
        await wait(task, 0.02, stage)

    monkeypatch.setattr(gateway, "wait_cleanup", short_wait)
    try:
        await asyncio.wait_for(gateway.close(), 1)
        assert service.metrics.counters["livekit_room_close_timeout"] == 1
        assert gateway.pending_cleanup and not gateway.core.live()
    finally:
        release.set()
        await asyncio.gather(*gateway.pending_cleanup)
    assert not gateway.pending_cleanup
