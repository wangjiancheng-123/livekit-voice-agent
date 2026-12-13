export const TOPIC = 'voice.v1';
export const SAMPLE_RATE = 24000;
export const MAX_PACKET = 8192;

export function packet(data, invite) {
  if (data.length < 3 || data.length > MAX_PACKET) throw new Error('音频包大小无效');
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const size = view.getUint16(0);
  if (size < 2 || size + 2 > data.length) throw new Error('音频包头部无效');
  const event = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(data.subarray(2, 2 + size)));
  if (event.v !== 1 || event.connection_id !== invite.connection_id ||
      event.connection_version !== invite.connection_version) return null;
  if (event.type !== 'tts_audio') return { event };
  if (event.codec !== 'pcm_s16le' || event.sample_rate !== SAMPLE_RATE || event.channels !== 1 ||
      !Number.isInteger(event.samples) || event.samples < 1 ||
      data.length - 2 - size !== event.samples * 2) throw new Error('PCM 格式无效');
  const audio = new Float32Array(event.samples);
  for (let i = 0; i < audio.length; i++) audio[i] = view.getInt16(2 + size + i * 2, true) / 32768;
  return { event, audio };
}

export class Sequence {
  constructor() { this.response = 0; this.seq = 0; this.samples = 0; }
  start(id) {
    if (!Number.isSafeInteger(id) || id <= this.response) return false;
    this.response = id;
    this.seq = 0;
    this.samples = 0;
    return true;
  }
  accept(event) {
    if (event.response_id !== this.response || event.seq <= this.seq) return false;
    if (event.seq !== this.seq + 1 || event.start !== this.samples) throw new Error('回复音频缺包');
    this.seq = event.seq;
    this.samples += event.samples;
    return true;
  }
}
