import assert from 'node:assert/strict';
import test from 'node:test';
import { Sequence, packet } from '../web/protocol.js';

globalThis.sampleRate = 44100;
globalThis.currentFrame = 0;
globalThis.AudioWorkletProcessor = class {
  constructor() { this.messages = []; this.port = { postMessage: message => this.messages.push(message) }; }
};
globalThis.registerProcessor = () => {};
const { Player } = await import('../web/playback.js');

test('reject stale connection, duplicates and packet gaps', () => {
  const event = { v: 1, connection_id: 'a', connection_version: 3, type: 'tts_audio',
    codec: 'pcm_s16le', sample_rate: 24000, channels: 1, samples: 1 };
  const header = new TextEncoder().encode(JSON.stringify(event));
  const raw = new Uint8Array(4 + header.length);
  new DataView(raw.buffer).setUint16(0, header.length);
  raw.set(header, 2);
  new DataView(raw.buffer).setInt16(2 + header.length, -16384, true);
  assert.equal(packet(raw, { connection_id: 'a', connection_version: 4 }), null);
  assert.equal(packet(raw, { connection_id: 'a', connection_version: 3 }).audio[0], -0.5);
  const seq = new Sequence();
  assert.equal(seq.start(3), true);
  assert.equal(seq.accept({ response_id: 2, seq: 1, start: 0, samples: 10 }), false);
  assert.equal(seq.accept({ response_id: 3, seq: 1, start: 0, samples: 10 }), true);
  assert.equal(seq.accept({ response_id: 3, seq: 1, start: 0, samples: 10 }), false);
  assert.throws(() => seq.accept({ response_id: 3, seq: 3, start: 10, samples: 10 }));
});

test('pause preserves consumed position and finish ACK uses source rate', () => {
  const player = new Player();
  const audio = new Float32Array(2880).fill(0.3);
  player.command({ type: 'reset', id: 1 });
  player.command({ type: 'audio', id: 1, audio });
  player.command({ type: 'finish', id: 1, samples: 2880 });
  const render = () => {
    const block = new Float32Array(128);
    player.process([], [[block]]);
    globalThis.currentFrame += 128;
    return block;
  };
  assert.ok(render().every(x => x > 0));
  player.command({ type: 'pause', id: 1 });
  const { samples } = player.messages.at(-1);
  assert.ok(render().every(x => x === 0));
  assert.equal(player.completed + Math.floor(player.offset), samples);
  player.command({ type: 'resume', id: 1 });
  for (let i = 0; i < 45; i++) render();
  assert.equal(player.messages.at(-1).type, 'playback_end');
  assert.equal(player.messages.at(-1).samples, 2880);
  player.command({ type: 'stop', id: 1 });
  player.command({ type: 'audio', id: 1, audio });
  assert.ok(render().every(x => x === 0));
});
