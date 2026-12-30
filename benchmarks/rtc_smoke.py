"""Exercise actual local LiveKit signaling, Opus mic input and reliable ACK/data output."""
import argparse
import asyncio
import json
import math
import statistics
import time
from array import array

import httpx
from livekit import rtc

TOPIC = "voice.v1"
HZ = 16000


class Client:
    def __init__(self, invite):
        self.invite = invite
        self.room = rtc.Room()
        self.events = asyncio.Queue(maxsize=256)
        self.room.on("data_received", self.receive)
        self.source = None
        self.first_audio = None
        self.audio_task = None
        self.room.on("track_subscribed", self.subscribe)

    def subscribe(self, track, publication, participant):
        if participant.identity == self.invite["agent_identity"] and track.kind == rtc.TrackKind.KIND_AUDIO:
            self.audio_task = asyncio.create_task(self.listen(track))

    async def listen(self, track):
        stream = rtc.AudioStream(track, sample_rate=24000, num_channels=1, capacity=32)
        try:
            async for event in stream:
                samples = array("h", event.frame.data.tobytes())
                if max(map(abs, samples), default=0) > 900:
                    self.first_audio = time.perf_counter()
                    break
        finally:
            await stream.aclose()

    def receive(self, packet):
        if (packet.topic != TOPIC or packet.participant is None
                or packet.participant.identity != self.invite["agent_identity"]):
            return
        wire = packet.data
        size = int.from_bytes(wire[:2], "big")
        event = json.loads(wire[2:size + 2])
        if event["type"] == "tts_audio":
            assert len(wire) - size - 2 == event["samples"] * 2
        self.events.put_nowait((time.perf_counter(), event))

    async def command(self, name, **fields):
        control = {"v": 1, "type": name, "connection_version": self.invite["connection_version"], **fields}
        await self.room.local_participant.publish_data(
            json.dumps(control), reliable=True, topic=TOPIC,
            destination_identities=[self.invite["agent_identity"]],
        )

    async def connect(self):
        await self.room.connect(self.invite["url"], self.invite["token"])
        async with asyncio.timeout(5):
            while True:
                await self.command("hello")
                try:
                    _, event = await asyncio.wait_for(self.events.get(), 0.35)
                    break
                except TimeoutError:
                    pass
        assert event["type"] == "session_ready", event["type"]
        return event

    async def voice(self, amplitude=5600):
        self.source = self.source or rtc.AudioSource(HZ, 1, queue_size_ms=40)
        track = rtc.LocalAudioTrack.create_audio_track("bench-mic", self.source)
        options = rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
        await self.room.local_participant.publish_track(track, options)
        await asyncio.sleep(0.2)
        samples = 320
        sound = array("h", (int(amplitude * math.sin(2 * math.pi * 250 * n / HZ))
                             for n in range(samples))).tobytes()
        for _ in range(30):
            await self.source.capture_frame(rtc.AudioFrame(sound, HZ, 1, samples))
        await self.source.wait_for_playout()
        ended = time.perf_counter()
        for _ in range(60):
            await self.source.capture_frame(rtc.AudioFrame(bytes(samples * 2), HZ, 1, samples))
        return ended

    async def acknowledge(self):
        async with asyncio.timeout(18):
            response = None
            first_audio = None
            samples = 0
            while True:
                arrival, event = await self.events.get()
                kind = event["type"]
                assert kind != "error", event.get("code")
                if kind == "response_start":
                    response = event["response_id"]
                elif kind == "tts_audio":
                    first_audio = first_audio or arrival
                    assert event["response_id"] == response and event["start"] == samples
                    # Consume at nominal PCM rate. Browser/OS playout is outside this benchmark.
                    await asyncio.sleep(event["samples"] / 24000)
                    samples += event["samples"]
                    await self.command("playback_progress", response_id=response, samples=samples)
                elif kind == "tts_end":
                    assert samples == event["samples"] and samples > 0
                    await self.command("playback_end", response_id=response, samples=samples)
                elif kind == "response_done":
                    if self.invite.get("playback") == "webrtc":
                        assert self.audio_task is not None
                        await self.audio_task
                        assert self.first_audio is not None
                        return self.first_audio
                    return first_audio

    async def close(self):
        if self.audio_task:
            self.audio_task.cancel()
            await asyncio.gather(self.audio_task, return_exceptions=True)
        await self.room.disconnect()
        if self.source:
            await self.source.aclose()


def credentials(invite):
    return {key: invite[key] for key in ("session_id", "resume_token")}


async def one(http, *, verify_resume=False):
    response = await http.post("/api/session", json={})
    response.raise_for_status()
    invite = response.json()
    assert invite["mode"] == "demo", "Refusing to benchmark a paid provider"
    client = Client(invite)
    try:
        try:
            await client.connect()
        except TimeoutError as error:
            raise TimeoutError("LiveKit room handshake") from error
        try:
            ended, first_audio = await asyncio.gather(client.voice(), client.acknowledge())
        except TimeoutError as error:
            raise TimeoutError("input or reply pipeline") from error
        latency = (first_audio - ended) * 1000
    finally:
        await client.close()
        if not verify_resume:
            await http.request("DELETE", "/api/session", json=credentials(invite))
    if verify_resume:
        cred = credentials(invite)
        rejected = await http.post("/api/session", json={**cred, "resume_token": "invalid"})
        assert rejected.status_code == 403
        restored = await http.post("/api/session", json=cred)
        restored.raise_for_status()
        fresh = restored.json()
        assert fresh["connection_id"] != invite["connection_id"]
        assert fresh["connection_version"] == invite["connection_version"] + 1
        resumed = Client(fresh)
        try:
            event = await resumed.connect()
            assert event["resumed"] and len(event["history"]) == 2
            assert event["history"][1]["role"] == "assistant"
            assert event["history"][1]["content"].endswith("播放进度。")
        finally:
            await resumed.close()
            deleted = await http.request("DELETE", "/api/session", json=cred)
            assert deleted.status_code == 204
    return latency


async def main(args):
    async with httpx.AsyncClient(base_url=args.url, headers={"Origin": args.url}, timeout=14) as http:
        health = await http.get("/readyz")
        health.raise_for_status()
        assert health.json()["mode"] == "demo", "Run against demo mode"
        await one(http, verify_resume=True)
        print("LiveKit smoke passed:", health.json().get("playback"), "audio, reconnect, history and auth")
        for count in args.concurrency:
            start = time.perf_counter()
            results = await asyncio.gather(*(one(http) for _ in range(count)), return_exceptions=True)
            elapsed = time.perf_counter() - start
            latencies = sorted(x for x in results if isinstance(x, float))
            report = {"concurrency": count, "samples": len(latencies), "failures": count - len(latencies),
                      "completed_per_s": round(len(latencies) / elapsed, 2)}
            if latencies:
                report.update(mean=round(statistics.mean(latencies), 1), p50=round(statistics.median(latencies), 1),
                              p95=round(latencies[math.ceil(len(latencies) * .95) - 1], 1),
                              p99=round(latencies[math.ceil(len(latencies) * .99) - 1], 1))
            print(json.dumps(report))
            for result in results:
                if isinstance(result, BaseException):
                    print(type(result).__name__, str(result))
            if not args.allow_failures:
                assert len(latencies) == count
            await asyncio.sleep(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 5, 10])
    parser.add_argument("--allow-failures", action="store_true")
    asyncio.run(main(parser.parse_args()))
