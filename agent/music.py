"""Response-independent music submissions and session-private task records."""
import asyncio
import hashlib
import json
import secrets
from dataclasses import dataclass, field
from uuid import uuid4

import httpx

from .executor import ToolInputError
from .registry import ToolSchema

MUSIC_TOOLS = frozenset({"generate_music", "get_music_task_status", "cancel_music_task"})
STATES = {"queued", "running", "succeeded", "failed", "cancel_requested", "cancelled"}
TERMINAL = {"succeeded", "failed", "cancelled"}
NOTICES = {
    "queued": "音乐任务已提交，正在排队。",
    "running": "音乐正在生成中。",
    "succeeded": "音乐生成完成，可以下载了。",
    "failed": "这次音乐生成失败了。",
    "cancel_requested": "已请求取消，正在等待生成停止。",
    "cancelled": "音乐任务已取消。",
    "unknown": "暂时无法确认音乐任务状态，请稍后查询。",
}


def wants_cancellation(text):
    # A voice interruption, a question about cancellation or a negation is
    # insufficient authorization to stop a server-side job.
    if any(word in text for word in ("不取消", "不要取消", "别取消", "不要停止", "别停止",
                                      "不用取消", "能否", "可以取消吗", "怎么取消", "如何取消",
                                      "取消了吗", "取消了没", "取消成功", "能取消吗", "能不能取消",
                                      "不想取消", "不要终止", "别终止", "停止播报", "停止说话")):
        return False
    return (any(word in text for word in ("取消", "终止", "停止", "别生成", "不要生成"))
            and any(word in text for word in ("音乐", "歌曲", "任务", "生成", "这首", "那首", "这段")))


@dataclass
class MusicLedger:
    owner: str = field(default_factory=lambda: secrets.token_hex(32), repr=False)
    records: dict = field(default_factory=dict)
    submissions: dict = field(default_factory=dict, repr=False)

    def create(self, payload):
        fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).digest()
        for key, digest in self.submissions.items():
            if digest == fingerprint and self.records[key]["status"] == "unknown":
                raise ToolInputError("上一次提交结果尚未确认，请先查询该任务。")
        if len(self.records) >= 32:
            oldest = next((key for key, value in self.records.items() if value["status"] in TERMINAL), None)
            if oldest is None:
                raise ToolInputError("当前会话的音乐任务已达上限，请先查询已有任务。")
            del self.records[oldest]
            del self.submissions[oldest]
        key = uuid4().hex
        self.submissions[key] = fingerprint
        self.records[key] = {"task_id": key, "status": "unknown", "result": None}
        return key

    def resolve(self, task_id=None):
        if task_id is None:
            task_id = next(reversed(self.records), None)
        if task_id not in self.records:
            raise ToolInputError("当前会话没有找到这项音乐任务。")
        return task_id


class MusicClient:
    def __init__(self, url, *, transport=None):
        self.http = httpx.AsyncClient(base_url=url, trust_env=False, transport=transport,
                                     timeout=httpx.Timeout(4, connect=2), follow_redirects=False)
        self.pending = set()

    async def close(self):
        if self.pending:
            _, pending = await asyncio.wait(self.pending, timeout=4)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        await self.http.aclose()

    async def request(self, ledger, key, operation, payload=None):
        headers = {"X-Music-Owner": ledger.owner, "X-Request-Id": key}
        path = "/tasks" if payload is not None else "/tasks/" + key
        if operation == "cancel":
            path += "/cancel"
        reply = await self.http.request("GET" if operation == "status" else "POST", path,
                                        headers=headers, json=payload)
        if reply.status_code in (400, 409, 422, 429) and payload is not None:
            ledger.records[key].update(status="failed", rejected=True)
            return ledger.records[key].copy()
        reply.raise_for_status()
        value = reply.json()
        if value["task_id"] != key or value["status"] not in STATES:
            raise ValueError("Invalid task response")
        status = value["status"]
        result = value.get("result")
        if status == "succeeded":
            if (not isinstance(result, dict) or result.get("audio_url") != f"/tasks/{key}/audio"
                    or result.get("format") != "WAV" or result.get("sample_rate") != 48000
                    or type(result.get("duration")) not in (int, float) or not 5 <= result["duration"] <= 30):
                raise ValueError("Missing audio")
            result = {"audio_url": result["audio_url"], "duration": result["duration"],
                      "format": result["format"], "sample_rate": result["sample_rate"]}
        else:
            result = None
        progress = value.get("progress", status)
        if progress != status and not (status == "running" and progress in ("loading_model", "rendering")):
            raise ValueError("Invalid task progress")
        record = {"task_id": key, "status": status, "progress": progress, "result": result}
        previous = ledger.records[key]["status"]
        # A delayed POST must not overwrite a later status or a terminal result.
        if previous not in TERMINAL and not (previous == "cancel_requested" and status in ("queued", "running")) \
                and not (previous == "running" and status == "queued"):
            ledger.records[key] = record
        return ledger.records[key].copy()

    async def call(self, ledger, key, operation, execution, payload=None):
        # The HTTP task belongs to the service, not to a voice response.
        execution.request_id = key
        task = asyncio.create_task(self.request(ledger, key, operation, payload))
        execution.external_task = task
        self.pending.add(task)
        task.add_done_callback(self.pending.discard)
        return await asyncio.shield(task)

    async def audio(self, ledger, key):
        if ledger.records[key]["status"] != "succeeded":
            raise ToolInputError("音乐尚未生成完成。")
        async with self.http.stream("GET", f"/tasks/{key}/audio", headers={"X-Music-Owner": ledger.owner}) as response:
            response.raise_for_status()
            audio = bytearray()
            async for data in response.aiter_bytes():
                audio.extend(data)
                if len(audio) > 12 * 1024 * 1024:
                    raise ValueError("Audio size limit")
            return bytes(audio)


def register_music(registry, client, ledger):
    async def generate_music(*, execution, style, duration, instrumental, lyrics="", language="zh"):
        if not style.strip() or (instrumental and lyrics.strip()) or (
            not instrumental and (not lyrics.strip() or lyrics.strip().casefold() == "[instrumental]")
        ):
            raise ToolInputError("请提供音乐风格，人声歌曲还需要歌词，纯伴奏请留空歌词。")
        payload = dict(style=style.strip(), duration=duration, instrumental=instrumental,
                       lyrics=lyrics.strip(), language=language)
        key = ledger.create(payload)
        return await client.call(ledger, key, "submit", execution, payload)

    async def get_music_task_status(*, execution, task_id=None):
        return await client.call(ledger, ledger.resolve(task_id), "status", execution)

    async def cancel_music_task(*, execution, task_id=None):
        return await client.call(ledger, ledger.resolve(task_id), "cancel", execution)

    registry.register(ToolSchema("generate_music",
        "用户明确要求生成原创音乐时提交一次。仅返回任务状态，提交不代表生成完成。"
        "明确风格、秒数、纯音乐或人声，缺少必要信息先询问。人声需提供歌词，纯音乐不传歌词。",
        {"type": "object", "properties": {
            "style": {"type": "string", "minLength": 1, "maxLength": 220},
            "duration": {"type": "integer", "minimum": 5, "maximum": 30},
            "instrumental": {"type": "boolean"},
            "lyrics": {"type": "string", "maxLength": 1600},
            "language": {"type": "string", "enum": ["zh", "en", "ja", "ko"]}},
         "required": ["style", "duration", "instrumental"], "additionalProperties": False,
         "if": {"properties": {"instrumental": {"const": False}}},
         "then": {"required": ["lyrics"], "properties": {"lyrics": {"minLength": 1}}},
         "else": {"properties": {"lyrics": {"maxLength": 0}}}}), generate_music, external=True)
    task_schema = {"type": "object", "properties": {
        "task_id": {"type": "string", "pattern": "^[0-9a-f]{32}$"}}, "additionalProperties": False}
    registry.register(ToolSchema("get_music_task_status",
        "用户询问音乐进度或结果时查询一次。省略 task_id 表示当前会话最近提交的任务，禁止猜测编号。",
        task_schema), get_music_task_status, external=True)
    registry.register(ToolSchema("cancel_music_task",
        "仅当用户明确要求取消音乐任务时调用。省略 task_id 表示当前会话最近提交的任务。打断说话不算取消。",
        task_schema), cancel_music_task, external=True)
