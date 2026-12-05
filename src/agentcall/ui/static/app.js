// Pipecat call UI: WebRTC to the local bot (SmallWebRTC) + RTVI messages on a data channel.
// Kept light on purpose: one requestAnimationFrame loop (only while a call is up and the
// tab is visible) reads two tiny audio analysers to make the orb react to voices.
"use strict";

const $ = (id) => document.getElementById(id);
const RTVI = "rtvi-ai";
const TARGET_MS = 1000;
const icon = (name, cls = "ic sm") => `<svg class="${cls}"><use href="#i-${name}"/></svg>`;

let pc = null;
let dc = null;
let mic = null;
let cam = null;
let camSender = null;
let msgId = 0;
let callState = "offline";
let pendingText = null; // typed before the call was up
const tasks = new Map();
const latencies = [];

// ================================================================ call stage
const STATE_TEXT = {
  offline: "Ready when you are",
  connecting: "Connecting",
  ready: "Listening for you",
  listening: "Listening",
  thinking: "Thinking",
  speaking: "Speaking",
};

function setCall(state) {
  if (state === callState) return;
  callState = state;
  $("call").dataset.state = state;
  $("state-text").textContent = STATE_TEXT[state];
  if (state === "offline") setCaption("Start a call and just talk.", "idle");
  if (state === "ready" && !captionWords) setCaption("Go ahead, I'm listening.", "idle");
}

// Caption: the words being said right now, fading in one by one.
let captionWords = 0;
function setCaption(text, cls = "") {
  const c = $("caption");
  c.className = `caption ${cls}`;
  c.textContent = text;
  captionWords = 0;
}

function appendWords(el, text) {
  const frag = document.createDocumentFragment();
  const parts = text.split(/(\s+)/).filter(Boolean);
  let i = 0;
  for (const p of parts) {
    if (/^\s+$/.test(p)) { frag.appendChild(document.createTextNode(" ")); continue; }
    const s = document.createElement("span");
    s.className = "w";
    s.style.animationDelay = `${Math.min(i++, 12) * 45}ms`;
    s.textContent = p;
    frag.appendChild(s);
  }
  el.appendChild(frag);
  return i;
}

function captionBot(text) {
  const c = $("caption");
  if (!c.classList.contains("bot")) { c.className = "caption bot"; c.textContent = ""; captionWords = 0; }
  if (c.textContent && !/^[\s.,!?;:]/.test(text)) c.appendChild(document.createTextNode(" "));
  captionWords += appendWords(c, text.trim());
  // keep the latest words in view: drop old sentences once the caption gets long
  while (c.textContent.length > 190 && c.firstChild) c.firstChild.remove();
}

// ---------------------------------------------------------------- audio levels
let audioCtx = null;
let botAnalyser = null;
let micAnalyser = null;
let rafId = 0;
let lastPaint = 0;
let level = 0;
const buf = new Uint8Array(256);

function analyserFor(stream) {
  if (!audioCtx) return null;
  const a = audioCtx.createAnalyser();
  a.fftSize = 256;
  a.smoothingTimeConstant = 0.5;
  audioCtx.createMediaStreamSource(stream).connect(a);
  return a;
}

function rms(a) {
  a.getByteTimeDomainData(buf);
  let s = 0;
  for (let i = 0; i < buf.length; i++) { const v = (buf[i] - 128) / 128; s += v * v; }
  return Math.sqrt(s / buf.length);
}

function tick(now) {
  rafId = requestAnimationFrame(tick);
  if (now - lastPaint < 33) return; // ~30 fps is plenty
  lastPaint = now;
  let target = 0;
  if (callState === "speaking" && botAnalyser) target = Math.min(1, Math.max(0, (rms(botAnalyser) - 0.012) * 8));
  else if (callState === "listening" && micAnalyser) target = Math.min(1, Math.max(0, (rms(micAnalyser) - 0.01) * 7));
  const l = level + (target - level) * (target > level ? 0.5 : 0.25);
  if (Math.abs(l - level) > 0.008) $("call").style.setProperty("--level", l.toFixed(3));
  level = l;
}

function startLoop() { if (!rafId && pc && !document.hidden) rafId = requestAnimationFrame(tick); }
function stopLoop() {
  cancelAnimationFrame(rafId);
  rafId = 0;
  level = 0;
  $("call").style.setProperty("--level", 0);
}
document.addEventListener("visibilitychange", () => (document.hidden ? stopLoop() : startLoop()));

// ---------------------------------------------------------------- call timer
let callStart = 0;
let timerId = 0;
function fmt(secs) { return `${String(Math.floor(secs / 60)).padStart(2, "0")}:${String(secs % 60).padStart(2, "0")}`; }
function startTimer() {
  callStart = Date.now();
  $("timer").hidden = $("timer-sep").hidden = false;
  const paint = () => {
    const t = fmt(Math.floor((Date.now() - callStart) / 1000));
    $("timer").textContent = t;
    $("call-sub").textContent = t;
  };
  paint();
  timerId = setInterval(paint, 1000);
}
function stopTimer() {
  clearInterval(timerId);
  $("timer").hidden = $("timer-sep").hidden = true;
  $("call-sub").textContent = "Voice assistant";
}

// ================================================================ config / status
const nice = (s) => s.replace(/[_-]/g, " ").replace(/^\w/, (c) => c.toUpperCase());
const THINKERS = { local: "Local model (Ollama)", openrouter: "OpenRouter", claude_code: "Claude Code", codex: "Codex", gemini_cli: "Gemini CLI" };
const thinkerName = (n) => THINKERS[n] || nice(n);
const THINKER_KEY = "pipecat.thinker";
const shortThinker = (n) => ({ local: "Local model" })[n] || thinkerName(n);

async function loadConfig() {
  const cfg = await (await fetch("/api/config")).json();
  const sel = $("profile");
  sel.innerHTML = "";
  for (const [name, p] of Object.entries(cfg.profiles || {})) {
    const o = new Option(nice(name), name);
    o.dataset.desc = p.description || "";
    sel.add(o);
  }
  sel.value = (cfg.app && cfg.app.profile) || sel.options[0]?.value || "";
  showProfile();
  const th = $("thinker");
  th.innerHTML = "";
  for (const name of Object.keys(cfg.thinkers || {})) th.add(new Option(thinkerName(name), name));
  const saved = localStorage.getItem(THINKER_KEY);
  th.value = saved && cfg.thinkers && saved in cfg.thinkers ? saved : (cfg.thinker && cfg.thinker.default) || "local";
}

function showProfile() {
  const o = $("profile").selectedOptions[0];
  const d = o ? o.dataset.desc : "";
  $("profile-desc").textContent = d ? nice(d) : "";
}

function applyStatus(s) {
  const m = s.memory || {};
  const mem = $("st-mem");
  mem.textContent = m.available_gb != null ? `${m.available_gb.toFixed(1)} of ${m.total_gb} GB` : "–";
  mem.className = `v ${m.level || ""}`;
  if (m.available_gb != null && m.total_gb) $("st-mem-bar").style.transform = `scaleX(${Math.min(1, m.available_gb / m.total_gb).toFixed(3)})`;
  $("st-mlx").textContent = m.mlx_active_gb != null ? `${m.mlx_active_gb.toFixed(1)} GB` : "–";
  const p = s.power || {};
  $("st-power").textContent = p.on_battery == null ? "–" : p.on_battery ? `Battery ${p.battery_percent ?? "?"}%` : "Plugged in";
  $("st-thermal").textContent = p.thermal ? nice(p.thermal) : "–";
  $("st-thermal").className = `v ${["serious", "critical"].includes(p.thermal) ? "critical" : ""}`;
  const v = s.vision || {};
  $("st-vision").textContent = v.camera_interval ? `Camera every ${v.camera_interval}s, screen every ${v.screen_interval}s (${v.reason || "normal"}).` : "";
  if (s.profile && $("profile").value !== s.profile) { $("profile").value = s.profile; showProfile(); }
  if (s.thinkers) {
    for (const o of $("thinker").options) {
      o.disabled = !s.thinkers.includes(o.value);
      o.textContent = thinkerName(o.value) + (o.disabled ? " · unavailable" : "");
    }
  }
  if (s.thinker && $("thinker").value !== s.thinker) {
    const mine = localStorage.getItem(THINKER_KEY);
    if (mine && mine !== s.thinker && s.thinkers?.includes(mine)) clientMessage("set-thinker", { name: mine });
    else $("thinker").value = s.thinker; // e.g. the chosen agent stopped working
  }
  const seen = s.seeing && s.seeing.screen;
  $("seeing").hidden = !(pc && seen && seen.app && $("screen-btn").classList.contains("on"));
  if (seen && seen.app) $("seeing-text").textContent = seen.title ? `${seen.app} · ${seen.title}` : seen.app;
}

// ================================================================ chat thread
// One user bubble per turn: speech segments split by pauses are appended to the same
// bubble until Pipecat starts answering.
let userTurn = null; // { el, text }
let botMsg = null; // { el, body, text }
let thinkingEl = null;
let thinkingTimer = 0;

function thread() {
  $("hero").classList.add("gone");
  return $("thread");
}

function scrollChat() {
  const box = $("chat");
  requestAnimationFrame(() => { box.scrollTop = box.scrollHeight; });
}

function insert(el) {
  const t = thread();
  t.insertBefore(el, thinkingEl && thinkingEl.parentNode === t ? thinkingEl : null);
  scrollChat();
  return el;
}

function note(text) {
  const el = document.createElement("div");
  el.className = "note";
  el.textContent = text;
  insert(el);
}

function userText(text, final) {
  text = (text || "").trim();
  if (!text) return;
  if (!userTurn) {
    const el = document.createElement("div");
    el.className = "msg user";
    userTurn = { el: insert(el), text: "", rec: record("user") };
    botMsg = null;
  }
  const t = userTurn;
  if (final) {
    t.text = t.text ? `${t.text} ${text}` : text;
    t.el.textContent = t.text;
    t.rec.content = t.text;
    saveSoon();
  } else {
    t.el.textContent = t.text ? `${t.text} ` : "";
    const live = document.createElement("span");
    live.className = "live";
    live.textContent = text;
    t.el.appendChild(live);
  }
  if (callState === "listening" || callState === "thinking") setCaption(t.el.textContent, "user");
  scrollChat();
}

function botText(text) {
  if (!text || !text.trim()) return;
  hideThinking();
  userTurn = null; // the bot answered: the next words start a new user bubble
  if (!botMsg) {
    botMsg = botElement();
    botMsg.rec = record("assistant");
    insert(botMsg.el);
  }
  const sep = botMsg.text && !/^[\s.,!?;:]/.test(text) ? " " : "";
  botMsg.text += sep + text.trim();
  botMsg.rec.content = botMsg.text;
  saveSoon();
  if (document.body.dataset.view === "voice") $("vs-dot").hidden = false;
  if (sep) botMsg.body.appendChild(document.createTextNode(" "));
  appendWords(botMsg.body, text.trim());
  captionBot(text);
  scrollChat();
}

function botElement(text = "") {
  const el = document.createElement("div");
  el.className = "msg bot";
  el.innerHTML = `<div class="body"></div><div class="tools"><button class="tool copy" title="Copy">${icon("copy")}Copy</button></div>`;
  const m = { el, body: el.querySelector(".body"), text };
  m.body.textContent = text;
  const btn = el.querySelector(".copy");
  btn.onclick = async () => {
    await navigator.clipboard?.writeText(m.text).catch(() => {});
    btn.innerHTML = `${icon("check")}Copied`;
    setTimeout(() => { btn.innerHTML = `${icon("copy")}Copy`; }, 1400);
  };
  return m;
}

function showThinking() {
  if (thinkingEl) return;
  thinkingEl = document.createElement("div");
  thinkingEl.className = "thinking";
  thinkingEl.innerHTML = `${icon("spark")}<span class="shiny">Thinking</span><span class="secs">0.0s</span>`;
  thread().appendChild(thinkingEl);
  const t0 = performance.now();
  const secs = thinkingEl.querySelector(".secs");
  thinkingTimer = setInterval(() => { secs.textContent = `${((performance.now() - t0) / 1000).toFixed(1)}s`; }, 100);
  scrollChat();
}

function hideThinking() {
  clearInterval(thinkingTimer);
  thinkingEl?.remove();
  thinkingEl = null;
}

function clearThread() {
  hideThinking();
  $("thread").innerHTML = "";
  $("hero").classList.remove("gone");
  userTurn = botMsg = null;
  tasks.clear();
}

function newChat() {
  saveNow();
  current = freshChat();
  clearThread();
  clientMessage("new-chat", {});
  if (pc) setCaption("Fresh start. What's next?", "idle");
  renderHistory();
  openPanel("history", false);
  toast("New chat", "new");
}

// ================================================================ chat history (this browser only)
const CHATS_KEY = "pipecat.chats.v1";
let chats = [];
try { chats = JSON.parse(localStorage.getItem(CHATS_KEY) || "[]"); } catch { chats = []; }
const freshChat = () => ({ id: `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 7)}`, ts: Date.now(), msgs: [] });
let current = freshChat();
let saveTimer = 0;

function record(role) {
  const rec = { role, content: "" };
  current.msgs.push(rec);
  current.ts = Date.now();
  return rec;
}

function saveSoon() { clearTimeout(saveTimer); saveTimer = setTimeout(saveNow, 500); }

function saveNow() {
  clearTimeout(saveTimer);
  const msgs = current.msgs.filter((m) => m.content);
  if (!msgs.length) return;
  const first = msgs.find((m) => m.role === "user") || msgs[0];
  const entry = { id: current.id, ts: current.ts, title: first.content.slice(0, 70), msgs: msgs.map((m) => ({ role: m.role, content: m.content })) };
  chats = [entry, ...chats.filter((c) => c.id !== current.id)].slice(0, 60);
  try { localStorage.setItem(CHATS_KEY, JSON.stringify(chats)); } catch {}
  renderHistory();
}

function when(ts) {
  const d = new Date(ts);
  const days = Math.floor((new Date().setHours(0, 0, 0, 0) - new Date(ts).setHours(0, 0, 0, 0)) / 864e5);
  if (days === 0) return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  return d.toLocaleDateString([], { month: "short", day: "numeric" });
}

function group(ts) {
  const days = Math.floor((new Date().setHours(0, 0, 0, 0) - new Date(ts).setHours(0, 0, 0, 0)) / 864e5);
  return days === 0 ? "Today" : days === 1 ? "Yesterday" : days < 7 ? "Previous 7 days" : "Older";
}

function renderHistory() {
  const list = $("history-list");
  list.innerHTML = "";
  if (!chats.length) {
    list.innerHTML = `<p class="h-empty">Your conversations show up here. They're saved in this browser only.</p>`;
    return;
  }
  let last = "";
  for (const c of chats) {
    const g = group(c.ts);
    if (g !== last) {
      const h = document.createElement("div");
      h.className = "h-group";
      h.textContent = g;
      list.appendChild(h);
      last = g;
    }
    const item = document.createElement("div");
    item.className = `h-item${c.id === current.id ? " active" : ""}`;
    item.setAttribute("role", "button");
    item.tabIndex = 0;
    item.innerHTML = `<span class="h-text"><span class="h-title"></span><span class="h-meta"></span></span>
      <button class="h-del" title="Delete chat" aria-label="Delete chat">${icon("trash")}</button>`;
    item.querySelector(".h-title").textContent = c.title;
    item.querySelector(".h-meta").textContent = `${when(c.ts)} · ${c.msgs.length} messages`;
    item.onclick = () => openChat(c.id);
    item.onkeydown = (e) => { if (e.key === "Enter") openChat(c.id); };
    item.querySelector(".h-del").onclick = (e) => { e.stopPropagation(); deleteChat(c.id); };
    list.appendChild(item);
  }
}

function openChat(id) {
  if (id === current.id) { openPanel("history", false); return; }
  saveNow();
  const c = chats.find((x) => x.id === id);
  if (!c) return;
  current = { id: c.id, ts: c.ts, msgs: c.msgs.map((m) => ({ ...m })) };
  clearThread();
  for (const m of current.msgs) {
    if (m.role === "user") {
      const el = document.createElement("div");
      el.className = "msg user";
      el.textContent = m.content;
      insert(el);
    } else {
      insert(botElement(m.content).el);
    }
  }
  note(`Continued from ${when(c.ts)}`);
  loadIntoCall();
  renderHistory();
  openPanel("history", false);
  setView("chat");
}

function deleteChat(id) {
  chats = chats.filter((c) => c.id !== id);
  try { localStorage.setItem(CHATS_KEY, JSON.stringify(chats)); } catch {}
  if (id === current.id) { current = freshChat(); clearThread(); clientMessage("new-chat", {}); }
  renderHistory();
  toast("Chat deleted", "trash");
}

// Give the call the conversation on screen, so Pipecat remembers it.
function loadIntoCall(skipLast = false) {
  const msgs = current.msgs.filter((m) => m.content).map((m) => ({ role: m.role, content: m.content }));
  if (skipLast) msgs.pop();
  if (msgs.length) clientMessage("load-chat", { messages: msgs });
  return msgs.length > 0;
}

function toast(text, ic = "spark", bad = false) {
  const el = document.createElement("div");
  el.className = `toast${bad ? " bad" : ""}`;
  el.innerHTML = `${icon(bad ? "alert" : ic)}<span></span>`;
  el.querySelector("span").textContent = text;
  $("toasts").appendChild(el);
  setTimeout(() => { el.classList.add("out"); setTimeout(() => el.remove(), 300); }, 3200);
}

// ================================================================ tasks (Thought Line cards)
function taskEvent(ev) {
  let t = tasks.get(ev.id);
  if (!t) {
    const el = document.createElement("div");
    el.className = "task running open";
    el.innerHTML = `<button class="task-head"><span class="state"><span class="spinner"></span></span>
        <span class="title shiny"></span><span class="meta"></span>${icon("chev", "ic sm chev")}</button>
      <div class="task-body"><div><ul class="steps"></ul><div class="out"></div></div></div>`;
    el.querySelector(".title").textContent = ev.instruction;
    el.querySelector(".task-head").onclick = () => el.classList.toggle("open");
    const out = el.querySelector(".out");
    out.innerHTML = `<div class="task-actions"><button class="tool">${icon("stop")}Stop task</button></div>`;
    out.querySelector(".tool").onclick = () => clientMessage("cancel-task", {});
    insert(el);
    t = { el, started: ev.ts, running: true, backend: ev.backend };
    t.tick = setInterval(() => {
      el.querySelector(".meta").textContent = `${shortThinker(t.backend)} · ${Math.round(Date.now() / 1000 - t.started)}s`;
    }, 1000);
    el.querySelector(".meta").textContent = `${shortThinker(ev.backend)} · 0s`;
    tasks.set(ev.id, t);
  }
  if (ev.kind === "progress" || ev.kind === "tool") {
    const li = document.createElement("li");
    li.textContent = ev.kind === "tool" ? `Using ${ev.text}` : ev.text;
    const ul = t.el.querySelector(".steps");
    ul.appendChild(li);
    while (ul.children.length > 6) ul.firstChild.remove();
    scrollChat();
    return;
  }
  clearInterval(t.tick);
  t.running = false;
  const secs = Math.round(ev.ts - t.started);
  const done = ev.kind === "result";
  const cancelled = ev.text === "cancelled";
  t.el.className = `task ${done ? "result" : "error"}`;
  const title = t.el.querySelector(".title");
  title.classList.remove("shiny");
  t.el.querySelector(".state").innerHTML = icon(done ? "check" : cancelled ? "stop" : "alert");
  t.el.querySelector(".meta").textContent = `${shortThinker(t.backend)} · ${done ? `done in ${secs}s` : cancelled ? "stopped" : "failed"}`;
  if (!cancelled) {
    const out = t.el.querySelector(".out");
    out.innerHTML = `<pre></pre><div class="task-actions"><button class="tool">${icon("copy")}Copy result</button></div>`;
    out.querySelector("pre").textContent = ev.text;
    out.querySelector(".tool").onclick = () => { navigator.clipboard?.writeText(ev.text); toast("Copied", "check"); };
  }
}

// ================================================================ latency
function countUp(el, to) {
  const from = parseInt(el.textContent, 10) || 0;
  const t0 = performance.now();
  const step = (now) => {
    const k = Math.min(1, (now - t0) / 450);
    el.textContent = `${Math.round(from + (to - from) * (1 - Math.pow(1 - k, 3)))} ms`;
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function latencyRow(r) {
  latencies.push(r.total_ms);
  const st = r.stages || {};
  const parts = {
    vad: (st.vad_stop || 0) + (st.turn_end || 0),
    stt: st.stt_final || 0,
    llm: st.llm_first || 0,
    tts: (st.tts_first || 0) + (st.bot_audio || 0),
  };
  const ms = Math.round(r.total_ms);
  const cls = ms < TARGET_MS ? "good" : ms < 1300 ? "slow" : "bad";
  $("lat-pill").hidden = false;
  $("lat-last").className = cls;
  countUp($("lat-last"), ms);

  const scale = Math.max(1600, r.total_ms);
  const row = document.createElement("div");
  row.className = "lat-row";
  row.title = `"${r.text}"\n` + Object.entries(st).map(([k, v]) => `${k} +${v} ms`).join("\n");
  row.innerHTML = `<span class="ms ${cls === "good" ? "" : cls}">${ms} ms</span><div class="bar"></div>`;
  const bar = row.querySelector(".bar");
  for (const [k, v] of Object.entries(parts)) {
    const seg = document.createElement("span");
    seg.className = k;
    seg.style.width = `${(100 * v) / scale}%`;
    bar.appendChild(seg);
  }
  const target = document.createElement("span");
  target.className = "target";
  target.style.left = `${(100 * TARGET_MS) / scale}%`;
  bar.appendChild(target);
  const box = $("latency");
  box.querySelector(".hint")?.remove();
  box.prepend(row);
  while (box.children.length > 10) box.lastChild.remove();
  const sorted = [...latencies].sort((a, b) => a - b);
  $("lat-summary").textContent = `median ${Math.round(sorted[Math.floor(sorted.length / 2)])} ms`;
}

// ================================================================ RTVI
function send(type, data) {
  if (!dc || dc.readyState !== "open") return false;
  dc.send(JSON.stringify({ label: RTVI, type, id: `ui-${++msgId}`, data }));
  return true;
}

function clientMessage(t, d) { send("client-message", { t, d }); }

function sendText(text) {
  send("send-text", { content: text, options: { run_immediately: true, audio_response: true } });
}

function setConn(cls, text) {
  $("status-pill").className = `status-pill ${cls}`;
  $("status-text").textContent = text;
}

function onMessage(raw) {
  let m;
  try { m = JSON.parse(raw); } catch { return; }
  if (m.label !== RTVI) return;
  const d = m.data || {};
  switch (m.type) {
    case "bot-ready":
      setConn("live", "Live");
      setCall("ready");
      {
        const loaded = loadIntoCall(!!pendingText);
        if (pendingText) {
          const text = pendingText;
          pendingText = null;
          setTimeout(() => sendText(text), loaded ? 300 : 0);
        }
      }
      break;
    case "user-transcription": userText(d.text, d.final); break;
    case "bot-llm-started": botMsg = null; break;
    case "bot-tts-text": botText(d.text); break;
    case "user-started-speaking": hideThinking(); setCall("listening"); setCaption("", "user"); break;
    case "user-stopped-speaking": setCall("thinking"); showThinking(); break;
    case "bot-started-speaking": userTurn = null; setCall("speaking"); break;
    case "bot-stopped-speaking": setCall("ready"); botMsg = null; break;
    case "server-message": serverMessage(d); break;
    case "error": toast(d.error || "Something went wrong", "alert", true); break;
  }
}

function serverMessage(d) {
  switch (d.type) {
    case "task": taskEvent(d); break;
    case "latency": latencyRow(d); break;
    case "status": applyStatus(d); break;
    case "profile":
      $("profile").value = d.name;
      showProfile();
      toast(`${nice(d.name)} mode`, "spark");
      break;
    case "tool": note(`${d.name}: ${String(d.result).slice(0, 120)}`); break;
  }
}

// ================================================================ media + connection
async function startCamera() {
  cam = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, frameRate: 5 } });
  if (camSender) await camSender.replaceTrack(cam.getVideoTracks()[0]);
  $("preview").srcObject = cam;
  $("preview").hidden = false;
}

async function stopCamera() {
  if (camSender) await camSender.replaceTrack(null);
  cam?.getTracks().forEach((t) => t.stop());
  cam = null;
  $("preview").hidden = true;
}

function waitForIce(pc) {
  if (pc.iceGatheringState === "complete") return Promise.resolve();
  return new Promise((resolve) => {
    const check = () => { if (pc.iceGatheringState === "complete") { pc.removeEventListener("icegatheringstatechange", check); resolve(); } };
    pc.addEventListener("icegatheringstatechange", check);
    setTimeout(resolve, 2000);
  });
}

function setCallButton(mode) {
  const b = $("connect");
  b.classList.toggle("end", mode === "end");
  b.classList.toggle("busy", mode === "busy");
  b.disabled = mode === "busy";
  b.title = mode === "end" ? "End call" : mode === "busy" ? "Connecting" : "Start call";
}

async function connect() {
  if (pc) return;
  setConn("connecting", "Connecting");
  setCall("connecting");
  setCaption("Waking up your local models…", "idle");
  setCallButton("busy");
  try {
    mic = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    audioCtx = audioCtx || new AudioContext();
    if (audioCtx.state === "suspended") await audioCtx.resume();
    micAnalyser = analyserFor(mic);
    pc = new RTCPeerConnection();
    // Order matters for SmallWebRTC: 0 = audio, 1 = camera video.
    pc.addTransceiver(mic.getAudioTracks()[0], { direction: "sendrecv" });
    camSender = pc.addTransceiver("video", { direction: "sendrecv" }).sender;
    if ($("cam-btn").classList.contains("on")) await startCamera();
    pc.ontrack = (e) => {
      if (e.track.kind !== "audio") return;
      const stream = e.streams[0] || new MediaStream([e.track]);
      $("bot-audio").srcObject = stream;
      botAnalyser = analyserFor(stream);
    };
    pc.onconnectionstatechange = () => {
      if (["failed", "closed", "disconnected"].includes(pc?.connectionState)) disconnect();
    };
    dc = pc.createDataChannel("rtvi", { ordered: true });
    dc.onopen = () => {
      send("client-ready", { version: "2.4.0", about: { library: "pipecat-call-ui", library_version: "3" } });
      clientMessage("set-source", { source: "screen", enabled: $("screen-btn").classList.contains("on") });
      if ($("cam-btn").classList.contains("on")) clientMessage("set-source", { source: "camera", enabled: true });
      const mine = localStorage.getItem(THINKER_KEY);
      if (mine) clientMessage("set-thinker", { name: mine });
    };
    dc.onmessage = (e) => onMessage(e.data);

    await pc.setLocalDescription(await pc.createOffer());
    await waitForIce(pc);
    const res = await fetch("/api/offer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sdp: pc.localDescription.sdp, type: pc.localDescription.type }),
    });
    if (!res.ok) throw new Error(`offer failed: ${res.status}`);
    const ans = await res.json();
    await pc.setRemoteDescription({ sdp: ans.sdp, type: ans.type });
    setConn("live", "Live");
    setCall("ready");
    setCaption("Go ahead, I'm listening.", "idle");
    setCallButton("end");
    $("mic-btn").disabled = false;
    $("mic-btn").classList.add("on");
    startTimer();
    startLoop();
    note(`Call started · ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`);
  } catch (err) {
    toast(`Couldn't connect: ${err.message}`, "alert", true);
    disconnect();
  }
}

function disconnect() {
  const wasLive = !!pc;
  try { send("disconnect-bot", {}); } catch {}
  dc?.close();
  pc?.close();
  mic?.getTracks().forEach((t) => t.stop());
  cam?.getTracks().forEach((t) => t.stop());
  pc = dc = mic = cam = camSender = null;
  botAnalyser = micAnalyser = null;
  pendingText = null;
  stopLoop();
  stopTimer();
  $("preview").hidden = true;
  $("seeing").hidden = true;
  $("mic-btn").disabled = true;
  userTurn = botMsg = null;
  hideThinking();
  setConn("", "Offline");
  setCall("offline");
  setCallButton("start");
  if (wasLive && $("thread").children.length) note("Call ended");
}

// ================================================================ controls
function toggle(btn) {
  const on = !btn.classList.contains("on");
  btn.classList.toggle("on", on);
  btn.setAttribute("aria-pressed", on);
  return on;
}

function toggleMic() {
  if (!mic) return;
  const on = toggle($("mic-btn"));
  mic.getAudioTracks().forEach((t) => (t.enabled = on));
  $("mic-btn").title = on ? "Mute (M)" : "Unmute (M)";
  toast(on ? "Microphone on" : "Muted", on ? "mic" : "mic-off");
}

function submitText(text) {
  text = text.trim();
  if (!text) return;
  userTurn = null;
  userText(text, true);
  userTurn = null; // typed messages are their own turn
  botMsg = null;
  showThinking();
  if (pc && dc?.readyState === "open") sendText(text);
  else { pendingText = text; connect(); }
}

function openPanel(id, open) {
  const other = id === "drawer" ? "history" : "drawer";
  if (open) { $(other).classList.remove("open"); $(other).setAttribute("aria-hidden", true); }
  $(id).classList.toggle("open", open);
  $(id).setAttribute("aria-hidden", !open);
  $("scrim").hidden = !($("drawer").classList.contains("open") || $("history").classList.contains("open"));
}
const openDrawer = (open) => openPanel("drawer", open);

function setView(v) {
  document.body.dataset.view = v;
  document.querySelectorAll(".vs-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === v);
    b.setAttribute("aria-selected", b.dataset.view === v);
  });
  if (v === "chat") { $("vs-dot").hidden = true; scrollChat(); }
}

$("connect").onclick = () => (pc ? disconnect() : connect());
$("mic-btn").onclick = toggleMic;
$("cam-btn").onclick = async () => {
  const on = toggle($("cam-btn"));
  if (!pc) { toast(on ? "Camera will turn on with the call" : "Camera off", on ? "video" : "video-off"); return; }
  try {
    if (on) await startCamera(); else await stopCamera();
    clientMessage("set-source", { source: "camera", enabled: on });
  } catch (e) {
    toggle($("cam-btn"));
    toast(`Camera: ${e.message}`, "alert", true);
  }
};
$("screen-btn").onclick = () => {
  const on = toggle($("screen-btn"));
  clientMessage("set-source", { source: "screen", enabled: on });
  if (!on) $("seeing").hidden = true;
  toast(on ? "Pipecat can read your screen" : "Screen reading off", on ? "screen" : "screen-off");
};
$("profile").onchange = () => { showProfile(); clientMessage("switch-profile", { name: $("profile").value }); };
$("thinker").onchange = () => {
  localStorage.setItem(THINKER_KEY, $("thinker").value);
  clientMessage("set-thinker", { name: $("thinker").value });
  toast(`${thinkerName($("thinker").value)} will do background tasks`, "check");
};
$("new-chat").onclick = newChat;
$("open-settings").onclick = $("dock-settings").onclick = () => openDrawer(true);
$("close-settings").onclick = () => openDrawer(false);
$("scrim").onclick = () => { openPanel("drawer", false); openPanel("history", false); };
$("open-history").onclick = () => openPanel("history", !$("history").classList.contains("open"));
$("close-history").onclick = () => openPanel("history", false);
$("history-new").onclick = newChat;
document.querySelectorAll(".vs-btn").forEach((b) => { b.onclick = () => setView(b.dataset.view); });
window.addEventListener("beforeunload", saveNow);
renderHistory();

const input = $("prompt-input");
input.oninput = () => { $("prompt-send").disabled = !input.value.trim(); };
$("prompt").onsubmit = (e) => {
  e.preventDefault();
  submitText(input.value);
  input.value = "";
  $("prompt-send").disabled = true;
};
$("prompt-voice").onclick = () => (pc ? toggleMic() : connect());
document.querySelectorAll(".suggest").forEach((b) => { b.onclick = () => submitText(b.dataset.text); });

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { openPanel("drawer", false); openPanel("history", false); input.blur(); return; }
  if (e.target.closest("select, input, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "m") toggleMic();
  else if (e.key === "n") newChat();
  else if (e.key === "h") openPanel("history", !$("history").classList.contains("open"));
  else if (e.key === "/") { e.preventDefault(); input.focus(); }
});

// The mascot's eyes follow the pointer (only while it's on screen).
let eyeRaf = 0;
document.addEventListener("pointermove", (e) => {
  if (eyeRaf || $("hero").classList.contains("gone")) return;
  eyeRaf = requestAnimationFrame(() => {
    eyeRaf = 0;
    const r = $("mascot").getBoundingClientRect();
    const dx = e.clientX - (r.left + r.width / 2);
    const dy = e.clientY - (r.top + r.height * 0.6);
    const d = Math.hypot(dx, dy) || 1;
    const k = Math.min(1, d / 400);
    $("mascot").style.setProperty("--ex", `${((dx / d) * 5 * k).toFixed(1)}px`);
    $("mascot").style.setProperty("--ey", `${((dy / d) * 4 * k).toFixed(1)}px`);
  });
});

const hideSplash = () => $("splash").classList.add("gone");
setTimeout(hideSplash, 1400);
loadConfig().catch((e) => toast(`Config: ${e.message}`, "alert", true)).finally(() => setTimeout(hideSplash, 300));
fetch("/api/status").then((r) => r.json()).then((s) => s.memory && applyStatus(s)).catch(() => {});
