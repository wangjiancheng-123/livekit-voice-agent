import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdir, mkdtemp, readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

const origin = process.env.APP_ORIGIN || 'http://localhost:8000';
const edge = process.env.EDGE_EXE ||
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const root = resolve('.browser-test');
await mkdir(root, { recursive: true });
const profile = await mkdtemp(resolve(root, 'profile-'));
const browser = spawn(edge, [
  '--headless=new', '--remote-debugging-port=0', '--no-first-run', '--disable-extensions',
  '--disable-background-networking', '--no-proxy-server', '--autoplay-policy=no-user-gesture-required',
  '--allow-loopback-in-peer-connection',
  '--user-data-dir=' + profile, 'about:blank',
], { stdio: 'ignore', windowsHide: true });

async function waitFor(check, timeout = 12000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) {
    const value = await check();
    if (value) return value;
    await delay(100);
  }
  throw new Error('browser condition timed out');
}

let socket;
try {
  const marker = await waitFor(async () => {
    try { return await readFile(resolve(profile, 'DevToolsActivePort'), 'utf8'); }
    catch { return null; }
  });
  const [port] = marker.trim().split('\n');
  const tabs = await (await fetch('http://127.0.0.1:' + port.trim() + '/json/list')).json();
  const { webSocketDebuggerUrl } = tabs.find(item => item.type === 'page');
  socket = new WebSocket(webSocketDebuggerUrl);
  await new Promise((ok, fail) => {
    socket.addEventListener('open', ok, { once: true });
    socket.addEventListener('error', fail, { once: true });
  });
  const methods = new Map();
  let seq = 0;
  socket.addEventListener('message', ({ data }) => {
    const result = JSON.parse(data);
    const callback = methods.get(result.id);
    if (callback) {
      methods.delete(result.id);
      if (result.error) callback.reject(new Error(result.error.message));
      else callback.resolve(result.result);
    }
  });
  function cdp(method, params = {}) {
    const id = ++seq;
    return new Promise((resolve, reject) => {
      methods.set(id, { resolve, reject });
      socket.send(JSON.stringify({ id, method, params }));
    });
  }
  async function evaluate(expression) {
    const result = await cdp('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true, userGesture: true });
    if (result.exceptionDetails) throw new Error(result.result.description);
    return result.result.value;
  }
  await cdp('Page.enable');
  await cdp('Browser.grantPermissions', { origin, permissions: ['audioCapture'] });
  await cdp('Page.addScriptToEvaluateOnNewDocument', { source: `
    window.addEventListener('DOMContentLoaded', () => {
      navigator.mediaDevices.getUserMedia = async () => {
        const ctx = new AudioContext();
        await ctx.resume();
        const out = ctx.createMediaStreamDestination();
        const oscillator = ctx.createOscillator();
        const gain = ctx.createGain();
        gain.gain.value = 0;
        oscillator.frequency.value = 250;
        oscillator.connect(gain).connect(out);
        oscillator.start();
        window.sendTestVoice = () => {
          gain.gain.setValueAtTime(0.25, ctx.currentTime);
          gain.gain.setValueAtTime(0, ctx.currentTime + 0.65);
        };
        return out.stream;
      };
    });
  ` });
  await cdp('Page.navigate', { url: origin });
  await waitFor(() => evaluate('!!document.querySelector("#connect") && document.readyState === "complete"'));
  await evaluate('document.querySelector("#connect").click()');
  try {
    await waitFor(() => evaluate('document.body.dataset.active === "true"'));
  } catch (error) {
    throw new Error(await evaluate('document.querySelector("#status").textContent + " " + document.querySelector("#error").textContent'), { cause: error });
  }
  await evaluate('window.sendTestVoice()');
  await waitFor(() => evaluate('document.querySelectorAll("#messages li").length === 2'));
  const native = await evaluate('document.querySelector("#mode").textContent.includes("WebRTC")');
  if (native) {
    await waitFor(() => evaluate('!!document.querySelector("audio")?.srcObject && !document.querySelector("audio").paused'));
  }
  await waitFor(async () => {
    const data = await (await fetch(origin + '/api/metrics')).json();
    return data.counters.response_complete && data.counters.played_segments_committed;
  });
  assert.equal(await evaluate('document.querySelector("#error").textContent'), '');
  await evaluate('document.querySelector("#disconnect").click()');
  await evaluate('document.querySelector("#connect").click()');
  await waitFor(() => evaluate('document.body.dataset.active === "true"'));
  assert.equal(await evaluate('document.querySelectorAll("#messages li").length'), 2);
  await evaluate('document.querySelector("#forget").click()');
  await waitFor(() => evaluate('document.querySelectorAll("#messages li").length === 0'));
  console.log('Edge headless: room, injected microphone,', native ? 'WebRTC audio' : 'AudioWorklet ACK',
    'reconnect and deletion passed');
} finally {
  socket?.close();
  browser.kill();
}
