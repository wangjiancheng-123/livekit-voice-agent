from contextlib import aclosing

import av
import edge_tts

PCM_RATE = 24000
PCM_PACKET_BYTES = PCM_RATE * 2 * 60 // 1000
MAX_MP3_BYTES = 1024 * 1024


async def edge_pcm(text: str, voice: str):
    """Decode one Edge synthesis request into bounded PCM16LE playback packets."""
    decoder = av.CodecContext.create("mp3", "r")
    resampler = av.AudioResampler(format="s16", layout="mono", rate=PCM_RATE)
    pending = bytearray()
    received = 0
    produced = False

    def push_frames(frames):
        for frame in frames:
            # Plane buffers can contain padding after the valid mono samples.
            pending.extend(bytes(frame.planes[0])[:frame.samples * 2])
            while len(pending) >= PCM_PACKET_BYTES:
                yield bytes(pending[:PCM_PACKET_BYTES])
                del pending[:PCM_PACKET_BYTES]

    def decode_packets(packets):
        for packet in packets:
            for frame in decoder.decode(packet):
                yield from push_frames(resampler.resample(frame))

    communicate = edge_tts.Communicate(text, voice)
    async with aclosing(communicate.stream()) as stream:
        async for event in stream:
            if event["type"] != "audio":
                continue
            data = event["data"]
            received += len(data)
            if received > MAX_MP3_BYTES:
                raise ValueError("Edge TTS audio exceeds segment limit")
            for pcm in decode_packets(decoder.parse(data)):
                produced = True
                yield pcm

    if received:
        for pcm in decode_packets(decoder.parse(None)):
            produced = True
            yield pcm
        for frame in decoder.decode(None):
            for pcm in push_frames(resampler.resample(frame)):
                produced = True
                yield pcm
        for pcm in push_frames(resampler.resample(None)):
            produced = True
            yield pcm
    if pending:
        yield bytes(pending)
    elif not produced:
        raise ValueError("Edge TTS returned no decodable audio")
