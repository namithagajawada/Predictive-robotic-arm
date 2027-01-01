// Guided sample collection: 15 prompted rounds, each uploaded as hand landmarks only (no video). Same pipeline as app.js.
import { FilesetResolver, HandLandmarker } from "./vendor/vision_bundle.mjs";
import { GRU, Round, ShakeCounter, ThrowGate, RestingFist, LastShakeRock, CFG, rawFeatures, LABELS } from "./core.js";
const $ = id => document.getElementById(id), video = $("video"), overlay = $("overlay"), octx = overlay.getContext("2d");
const PER = 5, AFTER_COMMIT = 2.2, NO_COMMIT = 4, LOST = 0.8;
const hex = n => [...crypto.getRandomValues(new Uint8Array(n))].map(b => b.toString(16).padStart(2, "0")).join("");
let sid = hex(4), model, round, landmarker, shaker = new ShakeCounter(3), gate = new ThrowGate(), rest = new RestingFist(), lastShake = new LastShakeRock(), shakeIdx = 0, plan = [], results = [], phase = "IDLE", buf = [], throwIdx = 0, commitIdx = null, throwT = 0, lost = null, fps = 25, last = 0, inflight = Promise.resolve();
const msg = t => { $("msg").textContent = t; }, hint = t => { $("hint").textContent = t; };

function shuffled() {                                   // balanced and random, so the order gives nothing away
  const a = LABELS.flatMap(l => Array(PER).fill(l)); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a;
}
function ui() {
  $("prog").textContent = `Round ${Math.min(results.length + 1, plan.length)} of ${plan.length}`; $("target").textContent = `Throw ${plan[results.length] ?? ""}`;
  [...$("dots").children].forEach((d, i) => d.classList.toggle("on", phase === "THROW" || i < shaker.count));
}
function reset(text = "Make a fist and pump it 3 times") { round.reset(); shaker.reset(); lastShake.on = false; phase = "SHAKE"; buf = []; commitIdx = null; lost = null; hint(text); ui(); }

// On Firebase the round goes to the write-only database; on the Mac server (scripts/host_server.py) it goes to /api.
const DB = /\.(web\.app|firebaseapp\.com)$/.test(location.hostname) ? "https://rps-early-guess-2568-default-rtdb.europe-west1.firebasedatabase.app" : null;
const put = (path, v) => post(`${DB}/${path}.json?print=silent`, v, "PUT");
async function saveRemote(b) { if (!DB) return post("/api/round", b); const id = hex(12); await put("rounds/" + id, { session: b.session, label: b.label, at: { ".sv": "timestamp" }, data: JSON.stringify(b) }); return { id }; }
const discardRemote = id => DB ? put("discards/" + id, sid) : post("/api/discard", { session: sid, id });

async function post(url, body, method = "POST") {
  for (let k = 0; ; k++) {
    try { const r = await fetch(url, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); if (r.ok) return r.status === 204 ? {} : await r.json(); if (r.status < 500) throw Object.assign(new Error("rejected"), { stop: true }); throw new Error("server " + r.status); }
    catch (e) { if (e.stop || k >= 3) throw e; await new Promise(s => setTimeout(s, 800 * 2 ** k)); }
  }
}
function finish() {
  const label = plan[results.length], res = { label, predicted: round.commit?.label ?? "", saved: false };
  const body = { session: sid, nickname: $("name").value.trim(), n: results.length, label, predicted: res.predicted, conf: round.commit?.conf ?? 0, ms: round.commit?.ms ?? 0, fps, throw_idx: throwIdx, commit_idx: commitIdx ?? buf.length - 1,
    device: /Mobi|Android|iPhone/.test(navigator.userAgent) ? "phone" : "computer", t: buf.map(b => +b[0].toFixed(4)), lm: buf.map(b => b[1] && b[1].map(v => +v.toFixed(5))) };
  results.push(res); $("undo").disabled = false;
  res.up = saveRemote(body).then(r => { res.saved = true; res.id = r.id; }).catch(() => { hint("That round could not be saved. Check your internet connection."); });
  inflight = Promise.all([inflight, res.up]);
  if (results.length >= plan.length) end(); else reset("Next one: make a fist and pump it 3 times");
}
async function end() {
  phase = "IDLE"; hint("Saving…"); ui(); await inflight; if (results.length < plan.length) return;             // redo pressed meanwhile
  const right = results.filter(r => r.predicted === r.label).length, saved = results.filter(r => r.saved).length;
  $("game").hidden = true; $("done").hidden = false; $("score").textContent = `The AI guessed ${right} of your ${results.length} moves`;
  $("thanks").textContent = saved === results.length ? "All rounds are saved. Thank you!" : `${saved} of ${results.length} rounds were saved. The rest failed to upload.`; $("code").textContent = sid;
}

// one camera frame. t in seconds, lm = 21 landmarks already converted to 16:9 units, or null when no hand is visible
export function step(t, lm) {
  if (phase === "IDLE") return;
  if (!lm) {
    if (buf.length) buf.push([t, null]); lost ??= t;
    if (t - lost > LOST && buf.length) { if (commitIdx !== null) finish(); else reset("I lost sight of your hand. Start this round again with a fist"); }
    return;
  }
  lost = null; const raw = rawFeatures(lm), wy = raw[21]; buf.push([t, lm.flatMap(p => [p.x, p.y, p.z])]);
  if (phase === "SHAKE") {
    if (buf.length > 600) { const c = buf.length - 300; buf.splice(0, c); shakeIdx -= c; }
    const was = lastShake.on, t0 = lastShake.update(t, raw, shaker.count, 3); if (lastShake.on && !was) shakeIdx = buf.length - 1;
    if (t0 !== null) { phase = "THROW"; round.reset(); round.t0 = t0; round.forceRock(t); gate.start(t); throwT = t0; throwIdx = Math.max(0, shakeIdx); commitIdx = buf.length - 1; hint("AI says ROCK. Hold it…"); }
    else if (shaker.update(t, wy)) { phase = "THROW"; round.reset(); gate.start(t); rest.start(t); lastShake.on = false; throwT = t; throwIdx = buf.length - 1; hint("Throw now and hold it!"); }
  }
  if (phase === "THROW") {
    round.rockAllowed = gate.update(t, wy);
    let just = commitIdx === null && round.update(t, raw);
    if (commitIdx === null && !just && rest.update(t, raw) && 1000 * (t - throwT) >= CFG.minCommitMs) { round.forceRock(t); just = true; }
    if (just) { commitIdx = buf.length - 1; hint(`AI says ${round.commit.label}. Hold it…`); }
    if (commitIdx !== null ? t - buf[commitIdx][0] > AFTER_COMMIT : t - throwT > NO_COMMIT) return finish();
  }
  ui();
}
const to169 = (lm, a) => { const k = a / (16 / 9); return lm.map(p => ({ x: p.x * k, y: p.y, z: p.z * k })); };         // portrait phones -> the shape the model was trained on

function onFrame(now) {
  if (video.readyState < 2) return;
  const W = video.videoWidth, H = video.videoHeight; if (overlay.width !== W || overlay.height !== H) { overlay.width = W; overlay.height = H; }
  if (last && now > last) fps = 0.9 * fps + 0.1 * 1000 / (now - last); last = now;
  const lm = landmarker.detectForVideo(video, now).landmarks?.[0] ?? null; octx.clearRect(0, 0, W, H); octx.fillStyle = "#00ff80";
  if (lm) for (const p of lm) { octx.beginPath(); octx.arc(p.x * W, p.y * H, Math.max(3, W / 160), 0, 7); octx.fill(); }
  step(now / 1000, lm && to169(lm, W / H));
}
let looping = false;
function loop() {
  if (looping) return; looping = true; let prev = -1;
  const next = () => video.requestVideoFrameCallback ? video.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
  const tick = () => { const now = performance.now(); try { if (now > prev) { prev = now; onFrame(now); } } catch (e) { hint("Error: " + e.message); console.error(e); } next(); }; next();
}
export async function loadModel() {
  model = await (await fetch("model.json")).json(); round = new Round(new GRU(model));
  const fs = await FilesetResolver.forVisionTasks("./vendor/wasm");
  const o = d => ({ baseOptions: { modelAssetPath: "./hand_landmarker.task", delegate: d }, runningMode: "VIDEO", numHands: 1, minHandDetectionConfidence: .5, minHandPresenceConfidence: .5, minTrackingConfidence: .5 });
  try { landmarker = await HandLandmarker.createFromOptions(fs, o("GPU")); } catch { landmarker = await HandLandmarker.createFromOptions(fs, o("CPU")); }
}
export function begin() { plan = shuffled(); results = []; $("undo").disabled = true; $("intro").hidden = $("done").hidden = true; $("game").hidden = false; reset(); return plan; }

$("ok").onchange = () => { $("start").disabled = !$("ok").checked; };
$("start").onclick = async () => {
  $("start").disabled = true;
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("this browser has no camera access. Open the link in Chrome or Safari");
    msg("Allow the camera when asked…"); video.srcObject = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: "user", width: { ideal: 960 }, height: { ideal: 540 }, frameRate: { ideal: 60 } } });
    msg("Loading the AI (about 15 MB the first time)…"); if (!model || !landmarker) await loadModel(); await video.play().catch(() => {}); msg(""); begin(); loop();
  } catch (e) { msg(e.name === "NotAllowedError" ? "Camera access was blocked. Allow it in your browser's site settings, then try again." : "Could not start: " + e.message); $("start").disabled = false; }
};
$("undo").onclick = async () => {
  const r = results.pop(); if (!r) return; $("undo").disabled = true; reset("OK, let's redo that one. Make a fist and pump it 3 times");
  await r.up; if (r.id) discardRemote(r.id).catch(() => {});
};
$("again").onclick = () => { begin(); };
if (location.hostname === "localhost") window.rps = { step, begin, loadModel, get state() { return { phase, results, plan }; } };        // test hook, local only
