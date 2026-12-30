import asyncio
import secrets
import time
from collections import deque
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from livekit import rtc

from .config import FRAME_MS, OUTPUT_HZ, Settings
from .endpoint import LiveKitEndpoint
from .metrics import Metrics, log
from .protocol import MAX_DELTA, PROTOCOL, Command, encode
from .providers import LLMHTTPError, PCM_PACKET_BYTES, Providers
from .store import Session, Turn
from .streaming_asr import StreamingASR
from .turn import MAX_UTTERANCE_FRAMES, TextCommit, TurnDetector, Utterance, interrupt_intent, normalized

if TYPE_CHECKING:
    from agent import ToolExecution

PLAYBACK_WINDOW = OUTPUT_HZ * 4 // 5
PARTIAL_FRAMES = 25
MAX_PARTIAL_FRAMES = 4_000 // FRAME_MS
MAX_REPLY_CHARS = 1600
MAX_REPLY_SAMPLES = OUTPUT_HZ * 60
TASK_CLOSE_TIMEOUT = 1.0


@dataclass
class Response:
    id: int
    turn: Turn
    trace: str
    started: float
    sent: int = 0
    played: int = 0
    seq: int = 0
    state: str = "generating"
    complete: bool = False
    browser_ended: bool = False
    underruns: int = 0
    segments: deque = field(default_factory=deque)
    signal: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None
    transition: str = ""
    executions: dict[str, "ToolExecution"] = field(default_factory=dict)


class Connection:
    def __init__(self, cfg: Settings, session: Session, providers: Providers, metrics: Metrics, send):
        self.cfg, self.session, self.providers, self.metrics = cfg, session, providers, metrics
        self.send = send
        self.id, self.version = secrets.token_hex(8), session.version
        self.frames = asyncio.Queue(maxsize=25)
        self.finals = asyncio.Queue(maxsize=2)
        self.detector = TurnDetector(cfg)
        self.endpoint = LiveKitEndpoint(self) if cfg.eot_mode == "hybrid" and not cfg.eot_fixed else None
        self.audio_output = None
        self.vad = providers.vad()
        self.agent_loop = None
        if cfg.agent_enabled:
            from agent import AgentLoop, ToolExecutor, build_registry

            registry = build_registry()
            if getattr(providers, "music", None) is not None:
                from agent.music import register_music

                register_music(registry, providers.music, session.music)
            self.agent_loop = AgentLoop(providers.chat_events, ToolExecutor(registry),
                                        total_timeout=cfg.llm_timeout)
        self.tasks = set()
        self.writer = asyncio.Lock()
        self.closed = asyncio.Event()
        self.last_seen = time.monotonic()
        self.ready = False
        self.joined = False
        self.ready_task = None
        self.partial_task = None
        self.partial_frame = 0
        self.asr_stream: StreamingASR | None = None
        self.latest_end = 0
        self.response: Response | None = None
        self.overlap_response = None
        self.pause_task = None

    def live(self):
        return not self.closed.is_set() and self.session.version == self.version

    def start(self):
        self.spawn(self.process_audio())
        self.spawn(self.process_finals())

    def spawn(self, coroutine):
        task = asyncio.create_task(coroutine)
        self.tasks.add(task)

        def finished(done):
            self.tasks.discard(done)
            if not done.cancelled() and done.exception() is not None:
                self.metrics.count("task_failure")
                self.closed.set()

        task.add_done_callback(finished)
        return task

    def add_frame(self, frame):
        if not self.live() or not self.ready:
            return
        try:
            self.frames.put_nowait(frame)
        except asyncio.QueueFull:
            self.fail("input_overload")

    def fail(self, code):
        if self.live():
            self.closed.set()
            self.metrics.count(code)

    async def close(self):
        self.closed.set()
        self.response = None
        tasks = tuple(self.tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=TASK_CLOSE_TIMEOUT)
            if pending:
                self.metrics.count("connection_close_timeout", len(pending))

    async def emit(self, event, *, response=None, guard=None, pcm=b"", **fields):
        if response is not None:
            fields.update(turn_id=response.turn.id, response_id=response.id, trace_id=response.trace)
        packet = encode({"v": PROTOCOL, "type": event, "connection_id": self.id,
                         "connection_version": self.version, **fields}, pcm)
        async with asyncio.timeout(2):
            async with self.writer:
                if not self.live() or (guard is not None and self.response is not guard):
                    self.metrics.count("stale_send_dropped")
                    return
                await self.send(packet)

    def control(self, command: Command):
        if not self.live():
            return
        self.last_seen = time.monotonic()
        if command.type == "hello":
            self.joined = True
            if self.ready_task is None or self.ready_task.done():
                self.ready_task = self.spawn(self.hello())
        elif command.type == "leave":
            self.closed.set()
        elif command.type == "playback_error":
            self.fail("playback_error")
        elif command.type.startswith("playback_"):
            if self.audio_output is None:
                self.ack(command)

    async def hello(self):
        history = [{"role": item["role"], "content": item["content"][:600]}
                   for item in self.session.messages()[-2:]] if self.version > 1 else []
        await self.emit("session_ready", session_id=self.session.id, resumed=self.version > 1,
                        history=history)
        self.ready = True

    def ack(self, command: Command):
        resp = self.response
        if resp is None or command.response != resp.id or not resp.played <= command.samples <= resp.sent:
            self.metrics.count("stale_ack_dropped")
            return
        if command.underruns >= resp.underruns:
            self.metrics.count("client_underruns", command.underruns - resp.underruns)
            resp.underruns = command.underruns
        if resp.played == 0 and command.samples:
            elapsed = (time.monotonic() - resp.started) * 1000
            self.metrics.observe("turn_to_first_playback_ack", elapsed)
            if resp.transition:
                self.metrics.observe("transition_to_first_playback_ack", elapsed)
        resp.played = command.samples
        if command.type == "playback_end" and resp.complete and resp.played == resp.sent:
            resp.browser_ended = True
        self.commit_played(resp)
        resp.signal.set()

    def commit_played(self, resp):
        while resp.segments and resp.segments[0][0] <= resp.played:
            _, text = resp.segments.popleft()
            if not resp.turn.heard and resp.transition == text:
                self.metrics.count("agent_transition_committed")
            resp.turn.heard += text
            self.session.trim()
            self.metrics.count("played_segments_committed")

    async def process_audio(self):
        while self.live():
            frame = await self.frames.get()
            now = time.monotonic()
            score = self.vad(frame)
            event, item = self.detector.feed(frame, score, now, self.response is not None)
            if item is None:
                continue
            if self.endpoint is not None:
                self.endpoint.update(item, event)
            if event == "speech_start":
                self.overlap_response = self.response
                self.partial_frame = 0
                self.asr_stream = self.providers.open_asr()
                await self.emit(event, utterance_id=item.id)
            if event == "speech_end":
                self.metrics.observe("eot_silence", item.silence * FRAME_MS)
                self.metrics.count("eot_model_used" if item.end_probability is not None else "eot_rules_used")
                stream = self.asr_stream
                pending = self.partial_task if stream is not None else None
                final_offset = self.partial_frame if stream is not None else 0
                if stream is not None:
                    self.asr_stream = None
                    self.partial_task = None
                elif self.partial_task and not self.partial_task.done():
                    self.partial_task.cancel()
                if not item.overlap or item.confirmed:
                    self.latest_end = item.id
                try:
                    self.finals.put_nowait((item, now, self.overlap_response, stream, pending, final_offset))
                except asyncio.QueueFull:
                    await self.emit("error", code="final_asr_queue_full", utterance_id=item.id)
                    self.fail("final_asr_queue_full")
                    return
                limit = len(item.frames) >= MAX_UTTERANCE_FRAMES
                if limit:
                    self.metrics.count("utterance_limit")
                await self.emit(event, utterance_id=item.id, limit=limit, silence_ms=item.silence * FRAME_MS,
                                end_probability=item.end_probability)
                continue
            if (item.overlap and self.cfg.barge_in and not item.paused
                    and not item.confirmed and item.voiced_ms >= 128):
                await self.pause(item, self.overlap_response)
            stream = self.asr_stream
            if stream is not None:
                if self.partial_task is None or self.partial_task.done():
                    # Keep one real frame for the final flush and send only whole chunks here.
                    end = (len(item.frames) - 1) // stream.chunk_frames * stream.chunk_frames
                    if end > self.partial_frame:
                        pcm = b"".join(item.frames[self.partial_frame:end])
                        self.partial_frame = end
                        self.partial_task = self.spawn(self.partial(item, pcm, self.overlap_response, stream))
                continue
            step = 8 if item.overlap and self.partial_frame == 0 else PARTIAL_FRAMES
            if (len(item.frames) - self.partial_frame >= step
                    and (not self.partial_task or self.partial_task.done())):
                self.partial_frame = len(item.frames)
                pcm = b"".join(item.frames[-MAX_PARTIAL_FRAMES:])
                self.partial_task = self.spawn(self.partial(item, pcm, self.overlap_response))

    async def partial(self, item, pcm, overlap, stream=None):
        started = time.monotonic()
        try:
            if stream is not None:
                text = await stream.feed(pcm)
            else:
                async with asyncio.timeout(min(3, self.cfg.asr_timeout)):
                    text = await self.providers.transcribe(pcm, partial=True)
            text = text[:1500].strip()
        except Exception:
            self.metrics.count("asr_partial_failure")
            return
        if not text or not self.live() or self.detector.current is not item:
            return
        item.stable = normalized(text) == normalized(item.partial)
        item.partial = text
        request_id = secrets.token_hex(6)
        self.metrics.span("asr_partial", started, f"{self.id}-{item.id}", request_id, utterance_id=item.id)
        await self.emit("asr_partial", utterance_id=item.id, request_id=request_id, text=text)
        if (self.cfg.barge_in and overlap is not None and self.response is overlap and self.detector.current is item
                and interrupt_intent(text, item.voiced_ms, item.stable, final=False)):
            item.confirmed = True
            await self.stop_response("barge_in")

    async def pause(self, item, resp):
        if resp is None or self.response is not resp or resp.played >= resp.sent:
            return
        item.paused = True
        resp.state = "paused"
        self.metrics.count("playback_pause")
        await self.emit("pause_audio", response=resp, guard=resp)
        self.pause_task = self.spawn(self.pause_deadline(resp))

    async def pause_deadline(self, resp):
        await asyncio.sleep(0.75)
        await self.resume(resp)

    async def resume(self, resp):
        if resp is not None and self.response is resp and resp.state == "paused":
            resp.state = "playing"
            resp.signal.set()
            self.metrics.count("playback_resume")
            await self.emit("resume_audio", response=resp, guard=resp)

    async def stop_response(self, reason):
        resp = self.response
        if resp is None:
            return
        self.response = None
        resp.state = "cancelled"
        if self.audio_output is not None:
            self.audio_output.clear_queue()
        if resp.task is not asyncio.current_task() and resp.task:
            resp.task.cancel()
        if self.pause_task and self.pause_task is not asyncio.current_task():
            self.pause_task.cancel()
        self.metrics.count("response_" + reason)
        await self.emit("stop_audio", response=resp, reason=reason)

    async def process_finals(self):
        while self.live():
            item, endpoint, overlap, stream, pending, final_offset = await self.finals.get()
            request = secrets.token_hex(6)
            trace = secrets.token_hex(12)
            started = time.monotonic()
            self.metrics.observe("final_dispatch_queue", (started - endpoint) * 1000)
            try:
                async with asyncio.timeout(self.cfg.asr_timeout):
                    if stream is not None:
                        if pending is not None:
                            await asyncio.shield(pending)
                        text = await stream.feed(b"".join(item.frames[final_offset:]), final=True)
                    else:
                        text = await self.providers.transcribe(b"".join(item.frames), partial=False)
                    text = text[:1500].strip()
            except Exception as error:
                if self.live():
                    log.warning("asr_final_failed trace_id=%s provider=%s error=%s",
                                trace, self.cfg.asr_provider, type(error).__name__)
                    self.metrics.count("asr_final_failure")
                    await self.emit("error", code="asr_final_failed", utterance_id=item.id)
                    await self.resume(overlap)
                continue
            if not self.live():
                return
            accepted = bool(text) and (not item.overlap or item.confirmed or (
                interrupt_intent(text, item.voiced_ms, item.stable, final=True) if self.cfg.barge_in
                else not (self.response is overlap and overlap is not None)
            ))
            self.metrics.span("asr_final", started, trace, request, utterance_id=item.id,
                              connection_version=self.version)
            if not accepted:
                await self.emit("speech_ignored", utterance_id=item.id)
                await self.resume(overlap)
                continue
            if self.response is not None:
                await self.stop_response("barge_in" if self.response is overlap else "superseded")
            if not self.live():
                return
            turn = self.session.add_turn(text)
            await self.emit("asr_final", utterance_id=item.id, turn_id=turn.id, request_id=request,
                            trace_id=trace, text=text)
            if self.live() and item.id >= self.latest_end:
                self.session.response_index += 1
                resp = Response(self.session.response_index, turn, trace, endpoint)
                self.response = resp
                resp.task = self.spawn(self.reply(resp))

    async def reply(self, resp):
        # A reply contains at most MAX_REPLY_CHARS nonempty parts. Allow the
        # entire bounded reply to drain from SSE even when playback stalls.
        queue = asyncio.Queue(maxsize=MAX_REPLY_CHARS)
        try:
            await self.emit("response_start", response=resp, guard=resp)
            async with asyncio.TaskGroup() as pipeline:
                pipeline.create_task(self.generate(resp, queue))
                pipeline.create_task(self.synthesize(resp, queue))
            if not resp.sent:
                raise ValueError("no audio produced")
            resp.complete = True
            if self.audio_output is None:
                await self.emit("tts_end", response=resp, guard=resp, samples=resp.sent)
                async with asyncio.timeout(12):
                    while not resp.browser_ended:
                        resp.signal.clear()
                        await resp.signal.wait()
            if self.response is resp and self.live():
                self.response = None
                resp.state = "done"
                self.metrics.count("response_complete")
                metric = "turn_to_playback_end_ack" if self.audio_output is None else "turn_to_track_drained"
                self.metrics.observe(metric, (time.monotonic() - resp.started) * 1000)
                await self.emit("response_done", response=resp)
        except Exception as error:
            if self.response is resp and self.live():
                self.metrics.count("response_pipeline_failure")
                failures = error.exceptions if isinstance(error, ExceptionGroup) else (error,)
                llm_error = next((failure for failure in failures if isinstance(failure, LLMHTTPError)), None)
                code = llm_error.code if llm_error else "reply_failed"
                if llm_error:
                    self.metrics.count(code)
                    log.warning("llm_reply_failed trace_id=%s http_status=%s", resp.trace, llm_error.status)
                await self.stop_response("pipeline_failed")
                await self.emit("error", response=resp, code=code)

    async def generate(self, resp, queue):
        if self.agent_loop is not None:
            await self.generate_agent(resp, queue)
            return
        buffer = TextCommit()
        length = 0
        started = time.monotonic()
        request = secrets.token_hex(6)
        previous = None
        async with asyncio.timeout(self.cfg.llm_timeout):
            async with aclosing(self.providers.chat(self.session.messages())) as stream:
                async for text in stream:
                    if not isinstance(text, str) or not text:
                        continue
                    now = time.monotonic()
                    if previous is None:
                        self.metrics.span("llm_first_delta", started, resp.trace, request, response_id=resp.id)
                    else:
                        self.metrics.observe("llm_delta_interval", (now - previous) * 1000)
                    previous = now
                    length += len(text)
                    if length > MAX_REPLY_CHARS:
                        raise ValueError("reply exceeds text limit")
                    for index in range(0, len(text), MAX_DELTA):
                        await self.emit("llm_delta", response=resp, guard=resp, request_id=request,
                                        text=text[index:index + MAX_DELTA])
                    for part in buffer.feed(text, low_buffer=resp.sent - resp.played < OUTPUT_HZ // 3):
                        await queue.put((part, time.monotonic()))
            for part in buffer.feed("", final=True):
                await queue.put((part, time.monotonic()))
            await queue.put(None)
        self.metrics.span("llm_stream", started, resp.trace, request, response_id=resp.id)

    async def generate_agent(self, resp, queue):
        from agent import TextEvent, ToolCallEvent, ToolResultEvent
        from agent.music import MUSIC_TOOLS, NOTICES, wants_cancellation
        from .agent_speech import AgentSpeech, TRANSITIONS

        speech = AgentSpeech(resp.executions)
        started = time.monotonic()
        request = secrets.token_hex(6)
        length = 0
        previous = None
        messages = self.session.messages()
        cancel_requested = getattr(self.providers, "music", None) is not None and wants_cancellation(resp.turn.user)
        first_part = True

        async def submit(parts):
            nonlocal first_part
            for part in parts:
                if not self.live() or self.response is not resp:
                    return
                if first_part and normalized(part) in TRANSITIONS:
                    resp.transition = part
                    self.metrics.count("agent_transition_emitted")
                first_part = False
                for offset in range(0, len(part), MAX_DELTA):
                    await self.emit("llm_delta", response=resp, guard=resp, request_id=request,
                                    text=part[offset:offset + MAX_DELTA])
                if self.live() and self.response is resp:
                    await queue.put((part, time.monotonic()))

        async with asyncio.timeout(self.cfg.llm_timeout):
            async with aclosing(self.agent_loop.run(messages, executions=resp.executions)) as stream:
                async for event in stream:
                    if not self.live() or self.response is not resp:
                        return
                    if isinstance(event, ToolCallEvent):
                        self.metrics.count("agent_tool_calls")
                        if event.name == "cancel_music_task" and not wants_cancellation(resp.turn.user):
                            await submit(["请明确告诉我是否要取消音乐任务。"])
                            await queue.put(None)
                            return
                        await submit(speech.tool_boundary())
                        continue
                    if isinstance(event, ToolResultEvent):
                        self.metrics.count("agent_tool_success" if event.ok else "agent_tool_failure")
                        self.metrics.count("agent_tool_" + event.status.value.lower())
                        if event.name in MUSIC_TOOLS:
                            # End this turn after one operation. The model cannot
                            # invent the final state or start a follow-up poll.
                            result = event.result or {}
                            status = result.get("status", "unknown")
                            notice = NOTICES[status]
                            if result.get("progress") == "loading_model":
                                notice = "音乐任务正在加载模型。"
                            if not event.ok and event.error.code == "invalid_arguments":
                                notice = event.error.message
                            if result.get("rejected"):
                                notice = "音乐服务未接受提交，请检查参数或稍后再试。"
                            task_id = result.get("task_id") or resp.executions[event.call_id].request_id
                            if task_id:
                                await self.emit("music_task", response=resp, guard=resp,
                                                task_id=task_id, status=status,
                                                progress=result.get("progress", status),
                                                result=result.get("result"))
                            await submit([notice])
                            await queue.put(None)
                            return
                        continue
                    if not isinstance(event, TextEvent) or not event.text:
                        continue
                    now = time.monotonic()
                    if previous is None:
                        self.metrics.span("llm_first_delta", started, resp.trace, request, response_id=resp.id)
                    else:
                        self.metrics.observe("llm_delta_interval", (now - previous) * 1000)
                    previous = now
                    length += len(event.text)
                    if length > MAX_REPLY_CHARS:
                        raise ValueError("reply exceeds text limit")
                    if not cancel_requested:
                        await submit(speech.feed(event.text, low_buffer=resp.sent - resp.played < OUTPUT_HZ // 3))
            if not self.live() or self.response is not resp:
                return
            if cancel_requested:
                await submit(["尚未发送取消请求，请再明确一下要取消的音乐任务。"])
            else:
                await submit(speech.finish())
            await queue.put(None)
        self.metrics.span("llm_stream", started, resp.trace, request, response_id=resp.id)

    @asynccontextmanager
    async def segment_deadline(self):
        started = time.perf_counter()
        budget = asyncio.timeout(self.cfg.tts_timeout)
        try:
            async with budget:
                yield
        except Exception as error:
            self.metrics.tts_failure("segment_timeout" if budget.expired() else "segment", error)
            raise
        finally:
            self.metrics.observe("tts_segment_elapsed", (time.perf_counter() - started) * 1000)

    async def synthesize(self, resp, queue):
        segment = 0
        text_offset = 0
        while (item := await queue.get()) is not None:
            text, committed = item
            span = [text_offset, text_offset + len(text)]
            text_offset = span[1]
            segment += 1
            request = secrets.token_hex(6)
            started = time.monotonic()
            self.metrics.observe("tts_queue", (started - committed) * 1000)
            sent_before = resp.sent
            async with self.segment_deadline():
                async with aclosing(self.providers.speech(text)) as stream:
                    async for pcm in stream:
                        if not pcm or len(pcm) > PCM_PACKET_BYTES or len(pcm) % 2:
                            raise ValueError("invalid provider PCM packet")
                        if resp.sent == sent_before:
                            self.metrics.span("tts_first_pcm", started, resp.trace, request, response_id=resp.id)
                            if not sent_before and resp.transition:
                                self.metrics.observe("transition_tts_first_pcm", (time.monotonic() - started) * 1000)
                        samples = len(pcm) // 2
                        if resp.sent + samples > MAX_REPLY_SAMPLES:
                            raise ValueError("reply exceeds audio limit")
                        async with asyncio.timeout(5):
                            while (resp.state == "paused" if self.audio_output is not None
                                   else resp.sent + samples - resp.played > PLAYBACK_WINDOW):
                                resp.signal.clear()
                                await resp.signal.wait()
                        if not self.live() or self.response is not resp:
                            return
                        if resp.state == "generating":
                            resp.state = "playing"
                        start = resp.sent
                        if self.audio_output is not None:
                            await self.audio_output.capture_frame(rtc.AudioFrame(pcm, OUTPUT_HZ, 1, samples))
                            if not self.live() or self.response is not resp:
                                return
                            if not start:
                                elapsed = (time.monotonic() - resp.started) * 1000
                                self.metrics.observe("turn_to_first_track_frame", elapsed)
                                if resp.transition:
                                    self.metrics.observe("transition_to_first_track_frame", elapsed)
                            resp.sent += samples
                            continue
                        resp.sent += samples
                        resp.seq += 1
                        await self.emit("tts_audio", response=resp, guard=resp, pcm=pcm, request_id=request,
                                        seq=resp.seq, chunk_id=resp.seq, segment_id=segment, text_span=span,
                                        start=start, samples=samples, codec="pcm_s16le", sample_rate=OUTPUT_HZ,
                                        channels=1)
            if resp.sent == sent_before:
                raise ValueError("no PCM for committed text")
            resp.segments.append((resp.sent, text))
            if self.audio_output is not None:
                # Only a fully drained segment may enter history. Cancel clears the source queue.
                await self.audio_output.wait_for_playout()
                if not self.live() or self.response is not resp:
                    return
                resp.played = resp.sent
            self.commit_played(resp)
            self.metrics.span("tts_segment", started, resp.trace, request, response_id=resp.id)
