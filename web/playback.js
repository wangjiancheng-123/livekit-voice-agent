/* global AudioWorkletProcessor, sampleRate, currentFrame, registerProcessor */
const SOURCE_HZ = 24000;
const START = SOURCE_HZ * 0.12;
const LIMIT = SOURCE_HZ;
export class Player extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = SOURCE_HZ / sampleRate;
    this.id = 0;
    this.lastReport = 0;
    this.port.onmessage = ({ data }) => this.command(data);
    this.reset(0);
  }
  reset(id) {
    this.id = id;
    this.queue = [];
    this.queued = 0;
    this.offset = 0;
    this.completed = 0;
    this.paused = this.started = this.ended = this.starved = false;
    this.final = null;
    this.underruns = 0;
  }
  report(end = false) {
    this.port.postMessage({
      type: end ? 'playback_end' : 'playback_progress',
      response_id: this.id, samples: this.completed + Math.floor(this.offset), underruns: this.underruns,
    });
    this.lastReport = currentFrame;
  }
  command(data) {
    if (data.type === 'reset') { this.reset(data.id); return; }
    if (!this.id || this.id !== data.id) return;
    switch (data.type) {
      case 'audio':
        if (this.queued + data.audio.length > LIMIT) {
          this.port.postMessage({ type: 'playback_error' });
          this.reset(0);
        } else {
          this.queue.push(data.audio);
          this.queued += data.audio.length;
        }
        break;
      case 'pause': this.paused = true; this.report(); break;
      case 'resume': this.paused = false; break;
      case 'finish': this.final = data.samples; break;
      case 'stop': this.reset(0); break;
    }
  }
  process(_inputs, outputs) {
    const channel = outputs[0][0];
    if (!channel || !this.id || this.paused || this.ended) return true;
    if (this.queued >= START || this.final !== null) {
      this.started = true;
      this.starved = false;
    }
    if (!this.started) return true;
    for (let i = 0; i < channel.length; i++) {
      if (!this.queue.length) {
        this.offset = 0;
        if (this.final !== null && this.completed === this.final) {
          this.report(true);
          this.ended = true;
        } else if (this.final === null && !this.starved) {
          this.starved = true;
          this.started = false;
          this.underruns++;
          this.report();
        }
        break;
      }
      const frame = this.queue[0];
      const pos = Math.floor(this.offset);
      const fraction = this.offset - pos;
      const next = frame[pos + 1] ?? this.queue[1]?.[0] ?? frame[pos];
      channel[i] = frame[pos] + fraction * (next - frame[pos]);
      this.offset += this.step;
      while (this.queue.length && this.offset >= this.queue[0].length) {
        const size = this.queue.shift().length;
        this.queued -= size;
        this.offset -= size;
        this.completed += size;
      }
    }
    if (!this.ended && currentFrame - this.lastReport >= sampleRate * 0.09) this.report();
    return true;
  }
}
registerProcessor('voice-player', Player);
