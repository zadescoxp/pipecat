// Pipecat call UI: WebRTC to the local bot (SmallWebRTC) + RTVI messages on a data channel.
// Kept light on purpose: one requestAnimationFrame loop (only while a call is up and the
// tab is visible) reads two tiny audio analysers to move the cat's mouth and the orb.
"use strict";

const $ = (id) => document.getElementById(id);
const RTVI = "rtvi-ai";
const TARGET_MS = 1000;

let pc = null;
let dc = null;
let mic = null;
let cam = null;
let camSender = null;
let msgId = 0;
let state = "offline";
const tasks = new Map();
const latencies = [];

// ================================================================ stage / mascot
const STATES = {
  offline:    ["Say hi to Pipecat", "Your local AI on a call. It hears you, reads your screen and can see through your camera."],
  connecting: ["Waking up…", "Connecting to your local models"],
  ready:      ["I'm all ears", "Just start talking. Pause whenever you like."],
  listening:  ["Listening…", ""],
  thinking:   ["Thinking…", ""],
  speaking:   ["Speaking", ""],
};

function setStage(next, sub) {
  const stage = $("stage");
  if (next !== state) {
    state = next;
    stage.dataset.state = next;
    const label = $("state-label");
    label.textContent = STATES[next][0];
    label.classList.remove("swap");
    void label.offsetWidth; // restart the swap-in animation
    label.classList.add("swap");
  }
  $("state-sub").textContent = sub ?? STATES[next][1];
  if (next !== "thinking") hideTyping();
}

function hop() {
  const cat = $("cat");
  cat.classList.remove("hop");
  void cat.getBoundingClientRect();
  cat.classList.add("hop");
  setTimeout(() => cat.classList.remove("hop"), 800);
}

// ---------------------------------------------------------------- audio levels
let audioCtx = null;
let botAnalyser = null;
let micAnalyser = null;
let rafId = 0;
let lastPaint = 0;
let mouth = 0;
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
  if (now - lastPaint < 33) return; // ~30 fps is plenty for a mouth
  lastPaint = now;
  let targetMouth = 0;
  let targetLevel = 0;
  if (state === "speaking" && botAnalyser) {
    targetMouth = Math.min(1, Math.max(0, (rms(botAnalyser) - 0.012) * 9));
    targetLevel = targetMouth;
  } else if (state === "listening" && micAnalyser) {
    targetLevel = Math.min(1, Math.max(0, (rms(micAnalyser) - 0.01) * 7));
  }
  let m = mouth + (targetMouth - mouth) * (targetMouth > mouth ? 0.7 : 0.35);
  if (m < 0.02) m = 0;
  const l = level + (targetLevel - level) * 0.35;
  if (Math.abs(m - mouth) > 0.01 || (m === 0 && mouth !== 0)) $("cat").style.setProperty("--mouth", m.toFixed(2));
  if (Math.abs(l - level) > 0.01) $("stage").style.setProperty("--level", l.toFixed(2));
  mouth = m;
  level = l;
}

function startLoop() { if (!rafId && pc && !document.hidden) rafId = requestAnimationFrame(tick); }
function stopLoop() {
  cancelAnimationFrame(rafId);
  rafId = 0;
  mouth = level = 0;
  $("cat").style.setProperty("--mouth", 0);
  $("stage").style.setProperty("--level", 0);
}
document.addEventListener("visibilitychange", () => (document.hidden ? stopLoop() : startLoop()));

// ================================================================ config / status
const nice = (s) => s.replace(/[_-]/g, " ").replace(/^\w/, (c) => c.toUpperCase());
const THINKERS = { local: "Local model (Ollama)", openrouter: "OpenRouter", claude_code: "Claude Code", codex: "Codex", gemini_cli: "Gemini CLI" };
const thinkerName = (n) => THINKERS[n] || nice(n);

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
  th.value = (cfg.thinker && cfg.thinker.default) || "local";
}

function showProfile() {
  const o = $("profile").selectedOptions[0];
  $("profile-desc").textContent = o ? o.dataset.desc : "";
  const pill = $("profile-pill");
  pill.hidden = !o;
  if (o) pill.textContent = `${o.textContent} mode`;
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
  $("st-vision").textContent = v.camera_interval ? `camera every ${v.camera_interval}s · screen every ${v.screen_interval}s` : "–";
  if (s.profile && $("profile").value !== s.profile) { $("profile").value = s.profile; showProfile(); }
  if (s.thinkers) {
    for (const o of $("thinker").options) {
      o.disabled = !s.thinkers.includes(o.value);
      o.textContent = thinkerName(o.value) + (o.disabled ? " (unavailable)" : "");
    }
  }
  if (s.thinker && $("thinker").value !== s.thinker) $("thinker").value = s.thinker;
  $("cancel").disabled = !(s.running_tasks > 0);
  const seen = s.seeing && s.seeing.screen;
  $("seeing").hidden = !(pc && seen && seen.app);
  if (seen && seen.app) $("seeing-text").textContent = seen.title ? `${seen.app} — ${seen.title}` : seen.app;
}

// ================================================================ transcript
// One user bubble per turn: speech segments split by pauses are appended to the same
// bubble until Pipecat starts answering.
let userTurn = null; // { el, text }
let botBubble = null;
let typingEl = null;

function chatBox() {
  const box = $("transcript");
  box.querySelector(".empty-hero")?.remove();
  return box;
}

function scrollChat() {
  const box = $("transcript");
  box.scrollTop = box.scrollHeight;
}

function addMsg(kind, text) {
  const el = document.createElement("div");
  el.className = `msg ${kind}`;
  el.textContent = text;
  const box = chatBox();
  box.insertBefore(el, typingEl && typingEl.parentNode === box ? typingEl : null);
  scrollChat();
  return el;
}

function userText(text, final) {
  text = (text || "").trim();
  if (!text) return;
  if (!userTurn) {
    userTurn = { el: addMsg("user", ""), text: "" };
    botBubble = null;
  }
  const t = userTurn;
  if (final) {
    t.text = t.text ? `${t.text} ${text}` : text;
    t.el.textContent = t.text;
  } else {
    t.el.textContent = t.text ? `${t.text} ` : "";
    const live = document.createElement("span");
    live.className = "live";
    live.textContent = text;
    t.el.appendChild(live);
  }
  scrollChat();
}

function botText(text) {
  if (!text) return;
  hideTyping();
  userTurn = null; // the bot answered: the next words start a new user bubble
  if (!botBubble) botBubble = addMsg("bot", "");
  const sep = botBubble.textContent && !/^[\s.,!?;:]/.test(text) ? " " : "";
  botBubble.textContent += sep + text.trim();
  if (state === "speaking") $("state-sub").textContent = text.trim();
  scrollChat();
}

function showTyping() {
  if (typingEl) return;
  typingEl = document.createElement("div");
  typingEl.className = "typing";
  typingEl.innerHTML = "<i></i><i></i><i></i>";
  chatBox().appendChild(typingEl);
  scrollChat();
}

function hideTyping() {
  typingEl?.remove();
  typingEl = null;
}

function toast(text, bad = false) {
  const el = document.createElement("div");
  el.className = `toast${bad ? " bad" : ""}`;
  el.textContent = text;
  $("toasts").appendChild(el);
  setTimeout(() => { el.classList.add("out"); setTimeout(() => el.remove(), 300); }, 3800);
}

// ================================================================ tasks
function updateWorkChip() {
  const running = [...tasks.values()].filter((t) => t.running);
  const n = running.length;
  $("task-count").hidden = n === 0;
  $("task-count").textContent = n;
  $("work-chip").hidden = n === 0;
  if (n) $("work-text").textContent = `${thinkerName(running[0].backend)}: ${running[0].instruction}`;
}

function taskEvent(ev) {
  const box = $("tasks");
  box.querySelector(".empty")?.remove();
  let t = tasks.get(ev.id);
  if (!t) {
    const el = document.createElement("div");
    el.className = "task running";
    el.innerHTML = `<div class="top"><span class="backend"></span><span class="badge">running</span></div>
      <div class="instr"></div><ul class="events"></ul>`;
    el.querySelector(".backend").textContent = thinkerName(ev.backend);
    el.querySelector(".instr").textContent = ev.instruction;
    box.prepend(el);
    t = { el, started: ev.ts, running: true, backend: ev.backend, instruction: ev.instruction };
    tasks.set(ev.id, t);
  }
  if (ev.kind === "progress" || ev.kind === "tool") {
    const li = document.createElement("li");
    li.textContent = ev.kind === "tool" ? `tool · ${ev.text}` : ev.text;
    const ul = t.el.querySelector(".events");
    ul.appendChild(li);
    while (ul.children.length > 6) ul.firstChild.remove();
  } else {
    t.running = false;
    const secs = Math.round(ev.ts - t.started);
    const done = ev.kind === "result";
    const cancelled = ev.text === "cancelled";
    t.el.className = `task ${done ? "result" : "error"}`;
    t.el.querySelector(".badge").textContent = done ? `done · ${secs}s` : cancelled ? "cancelled" : "failed";
    if (!cancelled) {
      const d = document.createElement("details");
      d.open = done;
      d.innerHTML = `<summary>${done ? "Result" : "Error"}</summary><pre></pre>`;
      d.querySelector("pre").textContent = ev.text;
      t.el.appendChild(d);
    }
  }
  updateWorkChip();
}

// ================================================================ latency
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
  $("lat-last").textContent = `${ms} ms`;
  $("lat-last").className = cls;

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
  box.querySelector(".empty")?.remove();
  box.prepend(row);
  while (box.children.length > 12) box.lastChild.remove();
  const sorted = [...latencies].sort((a, b) => a - b);
  $("lat-summary").textContent = `median ${Math.round(sorted[Math.floor(sorted.length / 2)])} ms · ${sorted.length} replies`;
}

// ================================================================ RTVI
function send(type, data) {
  if (!dc || dc.readyState !== "open") return;
  dc.send(JSON.stringify({ label: RTVI, type, id: `ui-${++msgId}`, data }));
}

function clientMessage(t, d) { send("client-message", { t, d }); }

function setConn(cls, text) {
  $("conn").className = `pill ${cls}`;
  $("conn-text").textContent = text;
}

function onMessage(raw) {
  let m;
  try { m = JSON.parse(raw); } catch { return; }
  if (m.label !== RTVI) return;
  const d = m.data || {};
  switch (m.type) {
    case "bot-ready": setConn("live", "Live"); setStage("ready"); break;
    case "user-transcription": userText(d.text, d.final); break;
    case "bot-llm-started": botBubble = null; break;
    case "bot-tts-text": botText(d.text); break;
    case "user-started-speaking": hideTyping(); setStage("listening"); break;
    case "user-stopped-speaking": setStage("thinking"); showTyping(); break;
    case "bot-started-speaking": userTurn = null; setStage("speaking"); break;
    case "bot-stopped-speaking": setStage("ready"); botBubble = null; break;
    case "server-message": serverMessage(d); break;
    case "error": toast(`Error: ${d.error || JSON.stringify(d)}`, true); break;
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
      toast(`Switched to ${nice(d.name)} mode`);
      break;
    case "tool": addMsg("note", `${d.name}: ${String(d.result).slice(0, 160)}`); break;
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
  $("connect-text").textContent = mode === "end" ? "End call" : mode === "busy" ? "Connecting" : "Start call";
}

async function connect() {
  setConn("connecting", "Connecting");
  setStage("connecting");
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
      send("client-ready", { version: "2.4.0", about: { library: "pipecat-call-ui", library_version: "2" } });
      clientMessage("set-source", { source: "screen", enabled: $("screen-btn").classList.contains("on") });
      if ($("cam-btn").classList.contains("on")) clientMessage("set-source", { source: "camera", enabled: true });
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
    setStage("ready");
    hop();
    addMsg("note", `Call started · ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`);
    setCallButton("end");
    $("mic-btn").disabled = false;
    $("mic-btn").classList.add("on");
    startLoop();
  } catch (err) {
    toast(`Couldn't connect: ${err.message}`, true);
    disconnect();
  }
}

function disconnect() {
  try { send("disconnect-bot", {}); } catch {}
  dc?.close();
  pc?.close();
  mic?.getTracks().forEach((t) => t.stop());
  cam?.getTracks().forEach((t) => t.stop());
  pc = dc = mic = cam = camSender = null;
  botAnalyser = micAnalyser = null;
  stopLoop();
  $("preview").hidden = true;
  $("seeing").hidden = true;
  $("mic-btn").disabled = true;
  userTurn = botBubble = null;
  hideTyping();
  setConn("", "Offline");
  setStage("offline");
  setCallButton("start");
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
  $("mic-btn").title = on ? "Mute microphone" : "Unmute microphone";
  toast(on ? "Microphone on" : "Muted");
}

$("connect").onclick = () => (pc ? disconnect() : connect());
$("mic-btn").onclick = toggleMic;
$("cam-btn").onclick = async () => {
  const on = toggle($("cam-btn"));
  if (!pc) return;
  try {
    if (on) await startCamera(); else await stopCamera();
    clientMessage("set-source", { source: "camera", enabled: on });
  } catch (e) {
    toggle($("cam-btn"));
    toast(`Camera: ${e.message}`, true);
  }
};
$("screen-btn").onclick = () => {
  const on = toggle($("screen-btn"));
  clientMessage("set-source", { source: "screen", enabled: on });
  if (!on) $("seeing").hidden = true;
  toast(on ? "Pipecat can read your screen" : "Screen reading off");
};
$("profile").onchange = () => { showProfile(); clientMessage("switch-profile", { name: $("profile").value }); };
$("thinker").onchange = () => clientMessage("set-thinker", { name: $("thinker").value });
$("cancel").onclick = () => clientMessage("cancel-task", {});

document.querySelectorAll(".tab").forEach((tab, i) => {
  tab.onclick = () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
    document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.dataset.view === tab.dataset.tab));
    document.querySelector(".tab-ink").style.transform = `translateX(${i * 100}%)`;
  };
});

document.addEventListener("keydown", (e) => {
  if (e.target.closest("select, input, textarea") || e.metaKey || e.ctrlKey) return;
  if (e.key === "m") toggleMic();
});

const hideSplash = () => $("splash").classList.add("gone");
setTimeout(hideSplash, 1500);
loadConfig().catch((e) => toast(`Config: ${e.message}`, true)).finally(() => setTimeout(hideSplash, 250));
fetch("/api/status").then((r) => r.json()).then((s) => s.memory && applyStatus(s)).catch(() => {});
