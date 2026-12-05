// agentcall call UI: WebRTC to the local bot (SmallWebRTC) + RTVI messages on a data channel.
"use strict";

const $ = (id) => document.getElementById(id);
const RTVI = "rtvi-ai";
const TARGET_MS = 1000;

let pc = null;
let dc = null;
let mic = null;
let cam = null;
let camSender = null;
let botBubble = null;
let userInterim = null;
let msgId = 0;
const tasks = new Map();
const latencies = [];

// ---------------------------------------------------------------- config / status
async function loadConfig() {
  const cfg = await (await fetch("/api/config")).json();
  const profiles = cfg.profiles || {};
  const sel = $("profile");
  sel.innerHTML = "";
  for (const [name, p] of Object.entries(profiles)) {
    const o = new Option(name, name);
    o.dataset.desc = p.description || "";
    sel.add(o);
  }
  sel.value = (cfg.app && cfg.app.profile) || sel.options[0]?.value || "";
  showProfileDesc();
  const th = $("thinker");
  th.innerHTML = "";
  for (const name of Object.keys(cfg.thinkers || {})) th.add(new Option(name, name));
  th.value = (cfg.thinker && cfg.thinker.default) || "local";
}

function showProfileDesc() {
  const o = $("profile").selectedOptions[0];
  $("profile-desc").textContent = o ? o.dataset.desc : "";
}

function applyStatus(s) {
  const m = s.memory || {};
  const mem = $("st-mem");
  mem.textContent = m.available_gb != null ? `${m.available_gb.toFixed(1)} / ${m.total_gb} GB` : "–";
  mem.className = m.level || "";
  $("st-mlx").textContent = m.mlx_active_gb != null ? `${m.mlx_active_gb.toFixed(1)} GB` : "–";
  const p = s.power || {};
  $("st-power").textContent = p.on_battery ? `battery ${p.battery_percent ?? "?"}%` : "plugged in";
  $("st-thermal").textContent = p.thermal || "–";
  $("st-thermal").className = ["serious", "critical"].includes(p.thermal) ? "critical" : "";
  const v = s.vision || {};
  $("st-vision").textContent = v.camera_interval ? `cam ${v.camera_interval}s · screen ${v.screen_interval}s` : "–";
  if (s.profile) { $("profile").value = s.profile; showProfileDesc(); }
  if (s.thinkers) {
    for (const o of $("thinker").options) o.disabled = !s.thinkers.includes(o.value);
  }
  if (s.thinker && $("thinker").value !== s.thinker) $("thinker").value = s.thinker;
  $("cancel").disabled = !(s.running_tasks > 0);
}

// ---------------------------------------------------------------- transcript
function clearEmpty(el) { el.querySelector(".empty")?.remove(); }

function addMsg(kind, text) {
  const box = $("transcript");
  clearEmpty(box);
  const el = document.createElement("div");
  el.className = `msg ${kind}`;
  el.textContent = text;
  box.appendChild(el);
  box.scrollTop = box.scrollHeight;
  return el;
}

function userText(text, final) {
  if (!text) return;
  if (!userInterim) userInterim = addMsg("user interim", text);
  userInterim.textContent = text;
  if (final) { userInterim.classList.remove("interim"); userInterim = null; botBubble = null; }
}

function botText(text) {
  if (!text) return;
  if (!botBubble) botBubble = addMsg("bot", "");
  const sep = botBubble.textContent && !/^[\s.,!?;:]/.test(text) ? " " : "";
  botBubble.textContent += sep + text.trim();
  $("transcript").scrollTop = $("transcript").scrollHeight;
}

// ---------------------------------------------------------------- tasks
function taskEvent(ev) {
  const box = $("tasks");
  clearEmpty(box);
  let t = tasks.get(ev.id);
  if (!t) {
    const el = document.createElement("div");
    el.className = "task running";
    el.innerHTML = `<div class="top"><span class="backend"></span><span class="badge">running</span></div>
      <div class="instr"></div><ul class="events"></ul>`;
    el.querySelector(".backend").textContent = ev.backend;
    el.querySelector(".instr").textContent = ev.instruction;
    box.prepend(el);
    t = { el, started: ev.ts };
    tasks.set(ev.id, t);
  }
  const badge = t.el.querySelector(".badge");
  if (ev.kind === "progress" || ev.kind === "tool") {
    const li = document.createElement("li");
    li.textContent = ev.kind === "tool" ? `🔧 ${ev.text}` : ev.text;
    t.el.querySelector(".events").appendChild(li);
  } else {
    const secs = Math.round(ev.ts - t.started);
    const done = ev.kind === "result";
    t.el.className = `task ${done ? "result" : "error"}`;
    badge.textContent = done ? `done · ${secs}s` : (ev.text === "cancelled" ? "cancelled" : "failed");
    const d = document.createElement("details");
    d.open = done;
    d.innerHTML = `<summary>${done ? "Result" : "Error"}</summary><pre></pre>`;
    d.querySelector("pre").textContent = ev.text;
    t.el.appendChild(d);
  }
}

// ---------------------------------------------------------------- latency
function latencyRow(r) {
  latencies.push(r.total_ms);
  const st = r.stages || {};
  const parts = {
    vad: (st.vad_stop || 0) + (st.turn_end || 0),
    stt: st.stt_final || 0,
    llm: st.llm_first || 0,
    tts: (st.tts_first || 0) + (st.bot_audio || 0),
  };
  const scale = Math.max(1600, r.total_ms);
  const row = document.createElement("div");
  row.className = "lat-row";
  row.title = `"${r.text}"\n` + Object.entries(st).map(([k, v]) => `${k} +${v} ms`).join("\n");
  const cls = r.total_ms < TARGET_MS ? "" : r.total_ms < 1300 ? "slow" : "bad";
  row.innerHTML = `<span class="ms ${cls}">${Math.round(r.total_ms)} ms</span><div class="bar"></div>`;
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
  box.prepend(row);
  while (box.children.length > 12) box.lastChild.remove();
  const sorted = [...latencies].sort((a, b) => a - b);
  $("lat-summary").textContent = `· median ${Math.round(sorted[Math.floor(sorted.length / 2)])} ms over ${sorted.length}`;
}

// ---------------------------------------------------------------- RTVI
function send(type, data) {
  if (!dc || dc.readyState !== "open") return;
  dc.send(JSON.stringify({ label: RTVI, type, id: `ui-${++msgId}`, data }));
}

function clientMessage(t, d) { send("client-message", { t, d }); }

function setState(cls, text) {
  $("state").className = `state ${cls}`;
  $("state-text").textContent = text;
}

function onMessage(raw) {
  let m;
  try { m = JSON.parse(raw); } catch { return; }
  if (m.label !== RTVI) return;
  const d = m.data || {};
  switch (m.type) {
    case "bot-ready": setState("connected", "Connected"); break;
    case "user-transcription": userText(d.text, d.final); break;
    case "bot-llm-started": botBubble = null; break;
    case "bot-tts-text": botText(d.text); break;
    case "user-started-speaking": setState("user", "Listening…"); break;
    case "user-stopped-speaking": setState("connected", "Thinking…"); break;
    case "bot-started-speaking": setState("bot", "Speaking"); break;
    case "bot-stopped-speaking": setState("connected", "Connected"); botBubble = null; break;
    case "server-message": serverMessage(d); break;
    case "error": addMsg("note", `error: ${d.error || JSON.stringify(d)}`); break;
  }
}

function serverMessage(d) {
  switch (d.type) {
    case "task": taskEvent(d); break;
    case "latency": latencyRow(d); break;
    case "status": applyStatus(d); break;
    case "profile": addMsg("note", `profile → ${d.name}`); $("profile").value = d.name; showProfileDesc(); break;
    case "tool": addMsg("note", `tool ${d.name}: ${String(d.result).slice(0, 160)}`); break;
  }
}

// ---------------------------------------------------------------- media + connection
async function startCamera() {
  cam = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, frameRate: 5 } });
  const track = cam.getVideoTracks()[0];
  if (camSender) await camSender.replaceTrack(track);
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

async function connect() {
  setState("connecting", "Connecting…");
  $("connect").disabled = true;
  try {
    mic = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    pc = new RTCPeerConnection();
    // Order matters for SmallWebRTC: 0 = audio, 1 = camera video.
    pc.addTransceiver(mic.getAudioTracks()[0], { direction: "sendrecv" });
    camSender = pc.addTransceiver("video", { direction: "sendrecv" }).sender;
    if ($("camera").checked) await startCamera();
    pc.ontrack = (e) => { if (e.track.kind === "audio") $("bot-audio").srcObject = e.streams[0] || new MediaStream([e.track]); };
    pc.onconnectionstatechange = () => {
      if (["failed", "closed", "disconnected"].includes(pc?.connectionState)) disconnect();
    };
    dc = pc.createDataChannel("rtvi", { ordered: true });
    dc.onopen = () => {
      send("client-ready", { version: "2.4.0", about: { library: "agentcall-ui", library_version: "1" } });
      clientMessage("set-source", { source: "screen", enabled: $("screen").checked });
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
    setState("connected", "Connected");
    addMsg("note", `call started · ${new Date().toLocaleTimeString()}`);
    $("connect").textContent = "Hang up";
    $("connect").className = "danger";
  } catch (err) {
    addMsg("note", `Could not connect: ${err.message}`);
    disconnect();
  } finally {
    $("connect").disabled = false;
  }
}

function disconnect() {
  try { send("disconnect-bot", {}); } catch {}
  dc?.close();
  pc?.close();
  mic?.getTracks().forEach((t) => t.stop());
  cam?.getTracks().forEach((t) => t.stop());
  pc = dc = mic = cam = camSender = null;
  $("preview").hidden = true;
  setState("", "Not connected");
  $("connect").textContent = "Connect";
  $("connect").className = "primary";
}

// ---------------------------------------------------------------- controls
$("connect").onclick = () => (pc ? disconnect() : connect());
$("mic").onchange = (e) => mic?.getAudioTracks().forEach((t) => (t.enabled = e.target.checked));
$("camera").onchange = async (e) => {
  if (!pc) return;
  if (e.target.checked) await startCamera(); else await stopCamera();
  clientMessage("set-source", { source: "camera", enabled: e.target.checked });
};
$("screen").onchange = (e) => clientMessage("set-source", { source: "screen", enabled: e.target.checked });
$("profile").onchange = () => { showProfileDesc(); clientMessage("switch-profile", { name: $("profile").value }); };
$("thinker").onchange = () => clientMessage("set-thinker", { name: $("thinker").value });
$("cancel").onclick = () => clientMessage("cancel-task", {});

loadConfig().catch((e) => addMsg("note", `config: ${e.message}`));
fetch("/api/status").then((r) => r.json()).then((s) => s.memory && applyStatus(s)).catch(() => {});
