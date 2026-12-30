import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from agent import TextEvent, ToolCallEvent, ToolExecutor, ToolStatus, build_registry
from agent.music import MusicClient, MusicLedger, NOTICES, register_music
from test_agent_loop import answer, fragment, tool_response
from test_agent_voice import END, TOOLS, SpeechProvider, connect, expect, finish, interrupt, reply
from voice.app import create_app
from voice.config import Settings
from voice.providers import Real

URL = "http://127.0.0.1:18736"
SONG = {"style": "light piano", "duration": 15, "instrumental": True}


class FakeService:
    def __init__(self):
        self.jobs = {}
        self.requests = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()
        self.timeout = False

    async def handle(self, request):
        owner = request.headers["X-Music-Owner"]
        path = request.url.path
        key = request.headers.get("X-Request-Id") or path.split("/")[2]
        self.requests.append((request.method, path, key))
        if path == "/tasks":
            assert json.loads(request.content) == {**SONG, "lyrics": "", "language": "zh"}
            self.jobs[key] = [owner, "queued"]
            self.started.set()
            await self.release.wait()
            if self.timeout:
                raise httpx.ReadTimeout("timeout", request=request)
        if key not in self.jobs or self.jobs[key][0] != owner:
            return httpx.Response(404)
        status = self.jobs[key][1]
        if path.endswith("/cancel"):
            status = {"queued": "cancelled", "running": "cancel_requested"}[status]
            self.jobs[key][1] = status
        if path.endswith("/audio"):
            return httpx.Response(200, content=b"RIFFtest")
        result = None
        if status == "succeeded":
            result = dict(audio_url=f"/tasks/{key}/audio", duration=15, format="WAV", sample_rate=48000)
        return httpx.Response(202 if path == "/tasks" else 200,
                              json={"task_id": key, "status": status, "result": result,
                                    "progress": "rendering" if status == "running" else status})


@pytest.fixture
async def backend():
    service = FakeService()
    client = MusicClient(URL, transport=httpx.MockTransport(service.handle))
    try:
        yield service, client
    finally:
        service.release.set()
        await client.close()
        assert not client.pending and client.http.is_closed


def executor(client, ledger):
    registry = build_registry()
    register_music(registry, client, ledger)
    return ToolExecutor(registry)


def call(name="generate_music", args=SONG):
    return ToolCallEvent("test", name, json.dumps(args))


@pytest.mark.parametrize("args", [
    {}, {**SONG, "duration": 31}, {**SONG, "duration": 0}, {**SONG, "style": "  "},
    {**SONG, "instrumental": False}, {**SONG, "lyrics": "words"}, {**SONG, "owner": "fake"},
])
async def test_invalid_music_inputs_never_reach_http(backend, args):
    service, client = backend
    result = await executor(client, MusicLedger()).execute(call(args=args))
    assert result.error.code == "invalid_arguments" and not service.requests


@pytest.mark.parametrize("state,expected", [("queued", "cancelled"), ("running", "cancel_requested")])
async def test_cancel_only_owned_task(backend, state, expected):
    service, client = backend
    ledger = MusicLedger()
    own = executor(client, ledger)
    key = (await own.execute(call())).result["task_id"]
    service.jobs[key][1] = state
    for name in ("get_music_task_status", "cancel_music_task"):
        other = await executor(client, MusicLedger()).execute(call(name, {"task_id": key}))
        assert other.error.code == "invalid_arguments"
    assert len(service.requests) == 1
    assert (await own.execute(call("cancel_music_task", {}))).result["status"] == expected
    assert len(service.requests) == 2


async def test_timeout_is_unknown_and_reconciles_without_resubmitting(backend):
    service, client = backend
    service.timeout = True
    ledger = MusicLedger()
    tools = executor(client, ledger)
    result = await tools.execute(call())
    assert result.status == ToolStatus.UNKNOWN
    key = ledger.resolve()
    assert ledger.records[key]["status"] == "unknown"
    assert not (await tools.execute(call())).ok
    assert (await tools.execute(call("get_music_task_status", {}))).result["status"] == "queued"
    assert [r[0] for r in service.requests] == ["POST", "GET"]
    assert all(row[2] == key for row in service.requests)


async def test_music_sse_and_conversation_across_turns(backend):
    service, client = backend
    provider = SpeechProvider()
    provider.music = client
    provider.settings = Settings(llm_key="synthetic")
    provider.llm_slots = asyncio.Semaphore(1)
    provider.chat_events = Real.chat_events.__get__(provider)
    outputs = [answer("你好，欢迎回来。"),
               tool_response(fragment(0, "a", "generate_music", json.dumps(SONG))),
               answer("北京是中国的首都。"),
               tool_response(fragment(0, "b", "get_music_task_status", "{}")),
               tool_response(fragment(0, "c", "get_music_task_status", "{}"))]
    requests = []

    def mock_llm(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, content=outputs.pop(0))

    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_llm)) as provider.http:
        core, events = connect(provider)
        try:
            await expect(events, "session_ready")
            for question, state in [("你好", None), ("生成十五秒轻快钢琴纯音乐", "queued"),
                                    ("介绍一下北京", None), ("刚才那首歌怎么样了", "running"),
                                    ("音乐生成好了吗", "succeeded")]:
                if state in ("running", "succeeded"):
                    service.jobs[key][1] = state
                resp = reply(core, question)
                if state:
                    event = await expect(events, "music_task")
                    key = event["task_id"]
                    assert event["status"] == state
                    assert event["progress"] == ("rendering" if state == "running" else state)
                await finish(core, events, resp)
                if state:
                    assert resp.turn.heard == NOTICES[state]
            assert [r[0] for r in service.requests] == ["POST", "GET", "GET"]
            assert len(requests) == 5 and not provider.llm_slots.locked()
            assert "generate_music" in requests[1]["messages"][0]["content"]
            assert all(m["role"] in ("assistant", "user") for m in core.session.messages())
            assert key not in str(core.session.messages())
            assert await client.audio(core.session.music, key) == b"RIFFtest"
        finally:
            await core.close()


async def test_interruption_during_submit_and_late_result(backend):
    service, client = backend
    service.release.clear()
    provider = SpeechProvider([call(), TOOLS], [TextEvent("新的回答。"), END])
    provider.music = client
    core, events = connect(provider)
    try:
        await expect(events, "session_ready")
        first = reply(core, "生成音乐")
        await asyncio.wait_for(service.started.wait(), 1)
        await interrupt(core, events)
        await asyncio.gather(first.task, return_exceptions=True)
        assert first.executions["test"].status == ToolStatus.UNKNOWN
        assert not first.turn.heard and client.pending
        second = reply(core, "你好")
        await finish(core, events, second)
        service.release.set()
        await asyncio.gather(*client.pending)
        key = core.session.music.resolve()
        assert core.session.music.records[key]["status"] == "queued"
        assert provider.spoken == ["新的回答。"]
        assert [r[0] for r in service.requests] == ["POST"]
        assert not first.turn.heard
    finally:
        await core.close()


@pytest.mark.parametrize("text", ["等一下", "不要取消音乐任务", "怎么取消音乐任务", "音乐任务取消了吗"])
async def test_cancel_requires_explicit_request(backend, text):
    service, client = backend
    provider = SpeechProvider([call("cancel_music_task", {}), TOOLS])
    provider.music = client
    core, events = connect(provider)
    try:
        await expect(events, "session_ready")
        await finish(core, events, reply(core, text))
        assert not service.requests
    finally:
        await core.close()


async def test_model_cannot_report_cancellation_without_a_request(backend):
    service, client = backend
    provider = SpeechProvider([TextEvent("已经取消了。"), END])
    provider.music = client
    core, events = connect(provider)
    try:
        await expect(events, "session_ready")
        await finish(core, events, reply(core, "取消这首歌的生成任务"))
        assert not service.requests and provider.spoken[0].startswith("尚未发送取消请求")
    finally:
        await core.close()


async def test_voice_cancel_request_uses_server_state_and_never_polls(backend):
    service, client = backend
    provider = SpeechProvider([call(), TOOLS], [call("cancel_music_task", {}), TOOLS])
    provider.music = client
    core, events = connect(provider)
    try:
        await expect(events, "session_ready")
        await finish(core, events, reply(core, "生成15秒纯音乐"))
        key = core.session.music.resolve()
        service.jobs[key][1] = "running"
        response = reply(core, "请取消刚才的音乐任务")
        event = await expect(events, "music_task")
        assert event["task_id"] == key and event["status"] == "cancel_requested"
        await finish(core, events, response)
        assert response.turn.heard == NOTICES["cancel_requested"]
        assert [row[1] for row in service.requests] == ["/tasks", f"/tasks/{key}/cancel"]
    finally:
        await core.close()


async def test_late_submission_cannot_overwrite_confirmed_state(backend):
    service, client = backend
    service.release.clear()
    ledger = MusicLedger()
    tools = executor(client, ledger)
    submitting = asyncio.create_task(tools.execute(call()))
    try:
        await asyncio.wait_for(service.started.wait(), 1)
        key = ledger.resolve()
        service.jobs[key][1] = "running"
        status = await tools.execute(call("get_music_task_status", {}))
        assert status.result["status"] == "running"
        service.jobs[key][1] = "queued"
        service.release.set()
        assert (await submitting).result["status"] == "running"
        assert ledger.records[key]["status"] == "running"
    finally:
        service.release.set()
        await submitting


@pytest.mark.parametrize("url", ["https://example.com:18736", "http://other:18736", "http://127.0.0.1:18736/path"])
def test_music_url_is_loopback_only(url):
    with pytest.raises(ValueError, match="loopback"):
        Settings(music_service_url=url)


def test_download_requires_session_ownership():
    class Audio:
        async def audio(self, ledger, key):
            return b"RIFFtest"

    with TestClient(create_app(Settings()), base_url="http://localhost:8000") as client:
        service = client.app.state.voice
        service.providers.music = Audio()
        session, token = service.store.create()
        other, other_token = service.store.create()
        key = session.music.create(SONG)
        session.music.records[key]["status"] = "succeeded"
        url = f"/api/music/{key}/audio"
        headers = {"origin": "http://localhost:8000"}
        for sid, credential, expected in [(other.id, other_token, 404), (session.id, "bad", 403),
                                          (session.id, token, 200)]:
            response = client.post(url, json={"session_id": sid, "resume_token": credential}, headers=headers)
            assert response.status_code == expected
        assert response.content == b"RIFFtest"
