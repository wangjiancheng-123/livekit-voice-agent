import { createLocalAudioTrack, Room, RoomEvent, Track } from 'livekit-client';
import workletUrl from './playback.js?url';
import { packet, Sequence, TOPIC } from './protocol.js';
import './style.css';

const byId = id => document.getElementById(id);
const status = byId('status');
const hint = byId('hint');
const messages = byId('messages');
const error = byId('error');
const resumeKey = 'voice.livekit.resume';
let engine = null;
let wanted = false;
let player = null;
let context = null;
let attempt = 0;
let retryTimer;
let operation = 0;

function resumeData() {
  try { return JSON.parse(sessionStorage.getItem(resumeKey) || '{}'); }
  catch { return {}; }
}
function ui(text, active = false) {
  status.textContent = text;
  document.body.dataset.active = String(active);
  byId('connect').disabled = wanted;
  byId('key').disabled = wanted;
  byId('disconnect').disabled = !wanted;
  byId('forget').disabled = !resumeData().session_id;
}
function addMessage(role, text) {
  const line = document.createElement('li');
  line.dataset.role = role;
  const name = document.createElement('strong');
  name.textContent = role === 'user' ? '你' : '助手';
  const body = document.createElement('p');
  body.textContent = text;
  line.append(name, body);
  messages.append(line);
  if (messages.childElementCount > 100) messages.firstElementChild.remove();
  messages.scrollTop = messages.scrollHeight;
  return body;
}
async function api(method, body, authenticatedKey) {
  const response = await fetch('/api/session', {
    method, headers: { 'content-type': 'application/json', authorization: 'Bearer ' + authenticatedKey },
    body: JSON.stringify(body), signal: AbortSignal.timeout(14000),
  });
  if (response.status === 204) return null;
  const result = await response.json();
  if (!response.ok) throw Object.assign(new Error(result.detail || '连接失败'), { status: response.status });
  return result;
}

function control(link, data) {
  if (engine !== link) return;
  const payload = JSON.stringify({ ...data, v: 1, connection_version: link.invite.connection_version });
  // One send in flight. Coalesce cumulative progress and keep a terminal ACK.
  if (data.type === 'playback_progress' || data.type === 'playback_end') {
    if (!link.ack || link.ack.data.type !== 'playback_end' ||
        link.ack.data.response_id !== data.response_id) link.ack = { data, payload };
  } else {
    if (link.commands.length >= 4) return;
    link.commands.push(payload);
  }
  if (link.sending) return;
  link.sending = true;
  void flush(link);
}

async function flush(link) {
  try {
    while (engine === link && (link.commands.length || link.ack)) {
      const payload = link.commands.shift() ?? link.ack?.payload;
      if (payload === link.ack?.payload) link.ack = null;
      await link.room.localParticipant.publishData(new TextEncoder().encode(payload), {
        reliable: true, topic: TOPIC, destinationIdentities: [link.invite.agent_identity],
      });
    }
  } catch {
    if (engine === link) scheduleReconnect(link);
  } finally {
    link.sending = false;
  }
}

async function downloadMusic(link, taskId, button) {
  button.disabled = true;
  try {
    const response = await fetch('/api/music/' + taskId + '/audio', {
      method: 'POST', headers: { 'content-type': 'application/json', authorization: 'Bearer ' + byId('key').value },
      body: JSON.stringify(resumeData()), signal: AbortSignal.timeout(15000),
    });
    if (!response.ok || link !== engine) throw new Error();
    const url = URL.createObjectURL(await response.blob());
    const anchor = document.createElement('a');
    anchor.download = taskId + '.wav';
    anchor.href = url;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  } catch {
    if (link === engine) error.textContent = '音乐下载失败，请重新查询任务状态。';
  } finally {
    button.disabled = false;
  }
}

function onPacket(link, raw, participant, topic) {
  if (engine !== link || topic !== TOPIC || participant?.identity !== link.invite.agent_identity) return;
  try {
    const decoded = packet(raw, link.invite);
    if (!decoded) return;
    const { event, audio } = decoded;
    if (event.response_id && event.type !== 'response_start' &&
        event.type !== 'error' && event.response_id !== link.activeResponse) return;
    switch (event.type) {
      case 'session_ready':
        if (link.ready) break;
        link.ready = true;
        clearInterval(link.helloRetry);
        if (!messages.childElementCount) {
          for (const item of event.history) addMessage(item.role, item.content);
        }
        hint.textContent = event.resumed ? '会话已恢复，可以继续说话。' : '已连接，可以直接说话。';
        if (link.invite.playback !== 'webrtc' || link.audio) void enableMic(link);
        break;
      case 'speech_start': hint.textContent = '正在听…'; break;
      case 'speech_end':
        hint.textContent = event.limit ? '已达到单次输入时长上限，正在识别。' : '正在识别…';
        break;
      case 'speech_ignored': hint.textContent = '可以继续说话。'; break;
      case 'asr_partial': hint.textContent = event.text; break;
      case 'asr_final': addMessage('user', event.text); hint.textContent = '正在生成回复…'; break;
      case 'response_start':
        if (!link.sequence.start(event.response_id)) break;
        error.textContent = '';
        link.activeResponse = event.response_id;
        link.line = null;
        if (link.invite.playback === 'webrtc') link.audio.muted = false;
        else player.port.postMessage({ type: 'reset', id: event.response_id });
        break;
      case 'music_task': {
        if (!/^[a-f0-9]{32}$/.test(event.task_id)) break;
        link.line ??= addMessage('assistant', '');
        const info = document.createElement('small');
        info.textContent = '任务 ' + event.task_id;
        link.line.after(info);
        if (event.status === 'succeeded' && event.result) {
          const button = document.createElement('button');
          button.textContent = '下载 WAV';
          button.onclick = () => downloadMusic(link, event.task_id, button);
          info.after(button);
        }
        break;
      }
      case 'llm_delta':
        link.line ??= addMessage('assistant', '');
        link.line.textContent += event.text;
        messages.scrollTop = messages.scrollHeight;
        break;
      case 'tts_audio':
        if (link.sequence.accept(event)) {
          player.port.postMessage({ type: 'audio', id: event.response_id, audio }, [audio.buffer]);
        }
        break;
      case 'pause_audio':
        hint.textContent = '已暂停，正在判断是否打断…';
        if (link.invite.playback !== 'webrtc') player.port.postMessage({ type: 'pause', id: event.response_id });
        break;
      case 'resume_audio':
        hint.textContent = '继续播放';
        if (link.invite.playback !== 'webrtc') player.port.postMessage({ type: 'resume', id: event.response_id });
        break;
      case 'stop_audio':
        if (link.invite.playback === 'webrtc') link.audio.muted = true;
        else player?.port.postMessage({ type: 'stop', id: event.response_id });
        if (link.line) link.line.closest('li').firstElementChild.textContent = '助手（播放中断）';
        link.activeResponse = 0;
        break;
      case 'tts_end':
        if (event.samples !== link.sequence.samples) throw new Error('回复音频不完整');
        player.port.postMessage({ type: 'finish', id: event.response_id, samples: event.samples });
        break;
      case 'response_done': link.activeResponse = 0; hint.textContent = '可以继续说话。'; break;
      case 'error': error.textContent = ({
        asr_final_failed: '识别超时或失败，请重说一次。',
        final_asr_queue_full: '语音输入积压，请在重新连接后重说。',
        llm_rate_limited: '大模型接口限流（429），请稍后重试。',
        llm_auth_failed: '大模型接口拒绝认证（401），请核对后台 API Key 和服务地域。',
        llm_access_denied: '大模型接口拒绝请求（403），请核对模型权限和可用额度。',
        llm_http_failed: '大模型服务返回错误，请稍后重试。',
        reply_failed: '回复生成或播放失败，可以继续提问。',
      })[event.code] || '语音会话遇到错误。'; break;
    }
  } catch (failure) {
    error.textContent = failure.message;
    player?.port.postMessage({ type: 'reset', id: 0 });
    control(link, { type: 'playback_error' });
    scheduleReconnect(link);
  }
}

async function enableMic(link) {
  if (link.publishing || engine !== link) return;
  link.publishing = true;
  clearTimeout(link.handshake);
  try {
    await link.room.localParticipant.publishTrack(link.mic, { source: Track.Source.Microphone });
    if (engine !== link) return;
    const settings = link.mic.mediaStreamTrack.getSettings();
    byId('device').textContent = settings.echoCancellation === true ? '麦克风已开启，浏览器回声消除已启用。' :
      '麦克风已开启，浏览器未确认回声消除。';
    attempt = 0;
    ui('已连接', true);
  } catch {
    if (engine === link) {
      error.textContent = '麦克风不可用，请检查浏览器权限和输入设备。';
      disconnect();
    }
  }
}

function release(link) {
  if (!link) return;
  engine = null;
  clearTimeout(link.handshake);
  clearInterval(link.helloRetry);
  clearInterval(link.ping);
  player?.port.postMessage({ type: 'reset', id: 0 });
  link.track?.detach();
  link.audio?.remove();
  byId('enable-audio').hidden = true;
  link.mic?.stop();
  void link.room.disconnect();
}
function scheduleReconnect(link) {
  if (link && engine !== link) return;
  release(engine);
  if (!wanted) return;
  if (attempt >= 5) {
    error.textContent = '多次重连失败，请重新连接。';
    disconnect();
    return;
  }
  ui('正在重连');
  clearTimeout(retryTimer);
  retryTimer = setTimeout(() => void open(operation), Math.min(8000, 500 * 2 ** attempt++));
}
async function open(generation) {
  try {
    let invite;
    try {
      invite = await api('POST', resumeData(), byId('key').value);
    } catch (failure) {
      if (failure.status !== 403 || !resumeData().session_id) throw failure;
      sessionStorage.removeItem(resumeKey);
      messages.replaceChildren();
      invite = await api('POST', {}, byId('key').value);
    }
    if (!wanted || generation !== operation) return;
    sessionStorage.setItem(resumeKey, JSON.stringify({
      session_id: invite.session_id, resume_token: invite.resume_token,
    }));
    byId('forget').disabled = false;
    const native = invite.playback === 'webrtc';
    if (!native && !player) {
      await context.audioWorklet.addModule(workletUrl);
      if (!wanted || generation !== operation) return;
      player = new AudioWorkletNode(context, 'voice-player', { outputChannelCount: [1] });
      player.connect(context.destination);
      player.port.onmessage = ({ data }) => {
        const link = engine;
        if (link && (data.type === 'playback_error' || link.activeResponse === data.response_id)) control(link, data);
      };
    }
    const endpoint = { hybrid: 'LiveKit 尾点', fixed: '固定尾点', rules: '规则尾点' }[invite.eot];
    byId('mode').textContent = [invite.mode === 'demo' ? '演示模式' : '模型模式',
      endpoint, native ? 'WebRTC' : 'AudioWorklet'].filter(Boolean).join(' · ');
    const room = new Room();
    const link = { room, invite, sequence: new Sequence(), commands: [], activeResponse: 0 };
    engine = link;
    if (native) {
      room.on(RoomEvent.AudioPlaybackStatusChanged, () => {
        if (engine === link) byId('enable-audio').hidden = room.canPlaybackAudio;
      });
      room.on(RoomEvent.TrackSubscribed, (track, _publication, participant) => {
        if (engine !== link || participant.identity !== invite.agent_identity || track.kind !== Track.Kind.Audio) return;
        link.track = track;
        link.audio = track.attach();
        link.audio.autoplay = true;
        document.body.append(link.audio);
        if (link.ready) void enableMic(link);
      });
      room.on(RoomEvent.TrackUnsubscribed, track => {
        if (engine === link && track === link.track) scheduleReconnect(link);
      });
      void room.startAudio().catch(() => { if (engine === link) byId('enable-audio').hidden = false; });
    }
    room.on(RoomEvent.DataReceived, (payload, participant, _kind, topic) => onPacket(link, payload, participant, topic));
    room.on(RoomEvent.Disconnected, () => scheduleReconnect(link));
    room.on(RoomEvent.Reconnecting, () => scheduleReconnect(link));
    room.on(RoomEvent.ParticipantDisconnected, participant => {
      if (participant.identity === invite.agent_identity) scheduleReconnect(link);
    });
    try {
      link.mic = await createLocalAudioTrack({
        echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1,
      });
    } catch {
      if (engine === link) {
        error.textContent = '麦克风不可用，请检查浏览器权限和输入设备。';
        disconnect();
      }
      return;
    }
    if (engine !== link) {
      link.mic.stop();
      return;
    }
    await room.connect(invite.url, invite.token, {
      autoSubscribe: native, peerConnectionTimeout: 8000, websocketTimeout: 5000, maxRetries: 0,
    });
    if (engine !== link) return;
    control(link, { type: 'hello' });
    link.helloRetry = setInterval(() => control(link, { type: 'hello' }), 350);
    link.handshake = setTimeout(() => scheduleReconnect(link), 5000);
    link.ping = setInterval(() => control(link, { type: 'ping' }), 10000);
  } catch (failure) {
    if (!wanted || generation !== operation) return;
    error.textContent = failure.message;
    if (failure.status === 401 || failure.status === 403) disconnect();
    else scheduleReconnect(engine);
  }
}
function disconnect() {
  wanted = false;
  operation++;
  clearTimeout(retryTimer);
  release(engine);
  byId('device').textContent = '麦克风已断开。';
  ui('未连接');
}
byId('connect').onclick = async () => {
  wanted = true;
  attempt = 0;
  const generation = ++operation;
  error.textContent = '';
  ui('正在连接');
  try {
    if (!window.isSecureContext || !navigator.mediaDevices) throw new Error('请通过 localhost 或 HTTPS 打开。');
    context ??= new AudioContext({ latencyHint: 'interactive' });
    await context.resume();
    if (wanted && generation === operation) await open(generation);
  } catch (failure) {
    error.textContent = failure.message;
    disconnect();
  }
};
byId('disconnect').onclick = disconnect;
byId('enable-audio').onclick = async () => {
  try { await engine?.room.startAudio(); }
  catch (failure) { error.textContent = failure.message; }
};
byId('forget').onclick = async () => {
  const resume = resumeData();
  disconnect();
  byId('forget').disabled = true;
  try {
    if (resume.session_id) await api('DELETE', resume, byId('key').value);
    sessionStorage.removeItem(resumeKey);
    messages.replaceChildren();
    hint.textContent = '连接后直接说话。';
  } catch (failure) {
    error.textContent = failure.message;
    if (failure.status === 403) {
      sessionStorage.removeItem(resumeKey);
      messages.replaceChildren();
    }
  }
  ui('未连接');
};
window.addEventListener('pagehide', () => {
  disconnect();
  if (context) void context.close();
});
ui('未连接');
