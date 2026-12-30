import asyncio
import time
from datetime import timedelta

from livekit import api, rtc

from .config import INPUT_HZ, OUTPUT_HZ
from .protocol import TOPIC, decode_control
from .runtime import Connection
from .turn import Framer

SDK_FRAMES = 32
CONNECT_CLOSE_TIMEOUT = 1.0


class ReceiveLimit(rtc.FrameProcessor[rtc.AudioFrame]):
    def __init__(self, fail):
        self._enabled = True
        self.pending = 0
        self.fail = fail

    @property
    def enabled(self):
        return self._enabled

    @enabled.setter
    def enabled(self, value):
        self._enabled = value

    def _process(self, frame):
        self.pending += 1
        if self.pending > SDK_FRAMES:
            self.fail("rtc_audio_overload")
        return frame

    def _close(self):
        pass


def jwt(settings, room, identity, *, microphone=False):
    native = settings.playback_mode == "webrtc"
    return (
        api.AccessToken(settings.lk_key, settings.lk_secret)
        .with_identity(identity)
        .with_ttl(timedelta(minutes=5))
        .with_grants(api.VideoGrants(
            room_join=True, room=room, can_publish=microphone or native,
            can_publish_sources=["microphone"] if microphone or native else None,
            can_subscribe=not microphone or native, can_publish_data=True,
        ))
        .to_jwt()
    )


class LiveKitGateway:
    def __init__(self, cfg, session, providers, metrics):
        self.cfg, self.metrics = cfg, metrics
        self.room = rtc.Room()
        self.core = Connection(cfg, session, providers, metrics, self.send)
        self.output_track = None
        self.room_name = f"voice-{self.core.id}"
        self.user = f"user-{self.core.id}"
        self.agent = f"assistant-{self.core.id}"
        self.track_task = None
        self.track_sid = None
        self.rate_second = 0
        self.rate_count = 0
        self.connect_task = None
        self.close_task = None
        self.pending_cleanup = set()

        self.room.on("track_subscribed", self.track_subscribed)
        self.room.on("track_unsubscribed", self.track_unsubscribed)
        self.room.on("track_muted", self.track_muted)
        self.room.on("data_received", self.data)
        self.room.on("participant_disconnected", self.departed)
        self.room.on("disconnected", lambda *_: self.core.fail("livekit_disconnect"))
        self.room.on("reconnecting", lambda: self.core.fail("livekit_reconnecting"))

    async def open(self):
        if not self.core.live():
            raise RuntimeError("connection replaced")
        self.connect_task = asyncio.create_task(self.room.connect(
            self.cfg.lk_url, jwt(self.cfg, self.room_name, self.agent),
            rtc.RoomOptions(auto_subscribe=True, connect_timeout=4),
        ))
        async with asyncio.timeout(9):
            await self.connect_task
            if self.core.live() and self.cfg.playback_mode == "webrtc":
                source = rtc.AudioSource(OUTPUT_HZ, 1, queue_size_ms=100)
                self.core.audio_output = source
                self.output_track = rtc.LocalAudioTrack.create_audio_track("assistant", source)
                await self.room.local_participant.publish_track(
                    self.output_track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))
        if self.core.live():
            self.core.start()

    def invite(self):
        return {
            "url": self.cfg.lk_url,
            "token": jwt(self.cfg, self.room_name, self.user, microphone=True),
            "agent_identity": self.agent,
            "playback": self.cfg.playback_mode,
            "eot": "fixed" if self.cfg.eot_fixed else self.cfg.eot_mode,
            "session_id": self.core.session.id,
            "connection_id": self.core.id,
            "connection_version": self.core.version,
        }

    async def send(self, payload):
        await self.room.local_participant.publish_data(
            payload, reliable=True, destination_identities=[self.user], topic=TOPIC,
        )

    def data(self, packet):
        if (not self.core.live() or packet.topic != TOPIC or packet.participant is None
                or packet.participant.identity != self.user):
            return
        second = int(time.monotonic())
        if second != self.rate_second:
            self.rate_second, self.rate_count = second, 0
        self.rate_count += 1
        if self.rate_count > 35:
            self.core.fail("control_rate_limit")
            return
        try:
            command = decode_control(packet.data, self.core.version)
        except (ValueError, RecursionError):
            self.metrics.count("invalid_control")
            return
        self.core.control(command)

    def departed(self, participant):
        if participant.identity == self.user:
            self.core.closed.set()

    def track_subscribed(self, track, publication, participant):
        if (self.core.live() and participant.identity == self.user
                and publication.source == rtc.TrackSource.SOURCE_MICROPHONE
                and track.kind == rtc.TrackKind.KIND_AUDIO):
            if self.track_task and not self.track_task.done():
                self.core.fail("duplicate_microphones")
                return
            self.track_sid = publication.sid
            self.track_task = self.core.spawn(self.ingest(track))

    def track_unsubscribed(self, _track, publication, participant):
        self.track_muted(participant, publication)

    def track_muted(self, participant, publication):
        if participant.identity == self.user and publication.sid == self.track_sid:
            self.core.fail("microphone_interrupted")

    async def ingest(self, track):
        framer = Framer()
        limit = ReceiveLimit(self.core.fail)
        stream = rtc.AudioStream(track, sample_rate=INPUT_HZ, num_channels=1,
                                 capacity=SDK_FRAMES, frame_size_ms=20, noise_cancellation=limit)
        try:
            async for event in stream:
                limit.pending -= 1
                if not self.core.live():
                    return
                pcm = event.frame.data.tobytes()
                for frame in framer.feed(pcm):
                    self.core.add_frame(frame)
            self.core.fail("microphone_stream_ended")
        finally:
            async with asyncio.timeout(3):
                await stream.aclose()

    async def close(self):
        if self.close_task is None:
            self.core.closed.set()
            self.close_task = asyncio.create_task(self.shutdown())
        await asyncio.shield(self.close_task)

    async def wait_cleanup(self, task, seconds, stage):
        self.pending_cleanup.add(task)

        def finished(done):
            self.pending_cleanup.discard(done)
            if not done.cancelled() and done.exception() is not None:
                self.metrics.count("livekit_close_failure")

        task.add_done_callback(finished)
        _, pending = await asyncio.wait({task}, timeout=seconds)
        if pending:
            self.metrics.count("livekit_" + stage + "_close_timeout")
            task.cancel()

    async def shutdown(self):
        if self.connect_task is not None and not self.connect_task.done():
            self.connect_task.cancel()
            await self.wait_cleanup(self.connect_task, CONNECT_CLOSE_TIMEOUT, "connect")
        try:
            await self.core.close()
            if self.core.audio_output is not None:
                await self.wait_cleanup(asyncio.create_task(self.core.audio_output.aclose()), 2, "audio")
        finally:
            await self.wait_cleanup(asyncio.create_task(self.room.disconnect()), 5, "room")
