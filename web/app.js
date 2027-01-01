import { FilesetResolver, HandLandmarker } from "./vendor/vision_bundle.mjs";
import { GRU, Round, ShakeCounter, ThrowGate, RestingFist, LastShakeRock, CFG, ArmSim, rawFeatures, LABELS, BEATS } from "./core.js";

const $ = id => document.getElementById(id), COLORS = { ROCK: "#e8823c", PAPER: "#78c85a", SCISSORS: "#c86ea0" };
const video = $("video"), overlay = $("overlay"), octx = overlay.getContext("2d"), cap = $("cap"), cctx = cap.getContext("2d");
const NEED = 3, RESET_AFTER_COMMIT = 3.0, HAND_LOST_RESET = 0.8;
let model, round, shaker = new ShakeCounter(NEED), gate = new ThrowGate(), rest = new RestingFist(), lastShake = new LastShakeRock(), arm = new ArmSim(0.3), landmarker, stream, facing = "user";
let statsBase = "", detMs = 0, ageMs = null, phase = "SHAKE", idx = 0, throwIdx = 0, lostSince = null, fpsEst = 0, lastWall = performance.now(), buf = [], bufIdx = { throw: null, commit: null }, saved = [], logLines = [];

$("bars").innerHTML = LABELS.map((l, i) => `<div class="row"><span>${l}</span><span id="p${i}">0%</span></div><div class="bar"><i id="b${i}" style="background:${COLORS[l]}"></i></div>`).join("");
$("dots").innerHTML = Array.from({ length: NEED }, () => "<i></i>").join("");
const msg = t => { $("msg").textContent = t; };

async function init() {
  msg("Loading model…");
  model = await (await fetch("model.json")).json(); round = new Round(new GRU(model));
  const fs = await FilesetResolver.forVisionTasks("./vendor/wasm");
  const opts = d => ({ baseOptions: { modelAssetPath: "./hand_landmarker.task", delegate: d }, runningMode: "VIDEO", numHands: 1, minHandDetectionConfidence: .5, minHandPresenceConfidence: .5, minTrackingConfidence: .5 });
  try { landmarker = await HandLandmarker.createFromOptions(fs, opts("GPU")); } catch (e) { landmarker = await HandLandmarker.createFromOptions(fs, opts("CPU")); }
  msg(""); $("stats").textContent = `model ${model.source} (${model.features})`;
}

async function startCamera() {
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: facing, width: { ideal: 960 }, height: { ideal: 540 }, frameRate: { ideal: 60 } } });
  video.srcObject = stream; await video.play();
  const mirror = facing === "user"; video.classList.toggle("mirror", mirror); overlay.classList.toggle("mirror", mirror);
  const s = stream.getVideoTracks()[0].getSettings(); statsBase = `model ${model.source} · camera ${s.width}×${s.height} @ ${Math.round(s.frameRate || 0)} fps` + (s.height > s.width ? " · rotate phone to landscape for best results" : "");
  overlay.width = video.videoWidth; overlay.height = video.videoHeight; loop();
}

function newRound(saveFirst = true) {
  if (saveFirst) saveRound(); round.reset(); arm.reset(); shaker.reset(); lastShake.on = false; phase = "SHAKE"; setUI();
}
function saveRound() {
  const label = $("rec").value;
  if (label && buf.length > 30 && bufIdx.commit !== null) {
    saved.push({ label, fps: fpsEst, throw_idx: bufIdx.throw ?? 0, commit_idx: bufIdx.commit, predicted: round.commit?.label ?? "", t: buf.map(b => b[0]), lm: buf.map(b => b[1]) });
    $("dl").disabled = false; $("dl").textContent = `Download rounds (${saved.length})`;
  }
  buf = []; bufIdx = { throw: null, commit: null };
}

function draw(lm) {
  octx.clearRect(0, 0, overlay.width, overlay.height); if (!lm) return; octx.fillStyle = "#00ff80";
  for (const p of lm) { octx.beginPath(); octx.arc(p.x * overlay.width, p.y * overlay.height, Math.max(3, overlay.width / 200), 0, 7); octx.fill(); }
}

function snapshot(lm, label, frameNo) {                  // exact frame at the moment of prediction
  cap.width = 480; cap.height = Math.round(480 * video.videoHeight / video.videoWidth);
  cctx.save(); if (facing === "user") { cctx.translate(cap.width, 0); cctx.scale(-1, 1); } cctx.drawImage(video, 0, 0, cap.width, cap.height); cctx.restore();
  cctx.fillStyle = "#00ff80"; for (const p of lm) { const x = facing === "user" ? 1 - p.x : p.x; cctx.beginPath(); cctx.arc(x * cap.width, p.y * cap.height, 3, 0, 7); cctx.fill(); }
  cctx.strokeStyle = COLORS[label]; cctx.lineWidth = 6; cctx.strokeRect(0, 0, cap.width, cap.height);
}

function setUI() {
  if (!round) return;                                    // before the model has loaded
  const r = round, c = r.commit;
  r.probs.forEach((p, i) => { $("p" + i).textContent = Math.round(p * 100) + "%"; $("b" + i).style.width = (p * 100) + "%"; });
  [...$("dots").children].forEach((d, i) => d.classList.toggle("on", i < shaker.count));
  $("banner").textContent = c ? "" : phase === "SHAKE" ? `Shake your fist ×${NEED}  (${shaker.count}/${NEED})` : "THROW!";
  $("commit").textContent = c ? c.label : "—"; $("commit").style.color = c ? COLORS[c.label] : "";
  $("robot").textContent = c ? BEATS[c.label] : "—"; $("robot").style.color = c ? COLORS[BEATS[c.label]] : "";
  $("commitInfo").textContent = c ? `${Math.round(c.conf * 100)}% · ${Math.round(c.ms)} ms after throw` + (c.msSinceOnset != null ? ` · ${Math.round(c.msSinceOnset)} ms after fingers moved` : "") : "waiting…";
  $("armTxt").textContent = arm.target ? `arm → ${arm.target}${arm.tentative ? " (tentative)" : " (confirmed)"}` : "arm idle";
  $("armCnt").textContent = arm.retargets ? `${arm.retargets} correction${arm.retargets > 1 ? "s" : ""}` : "";
  $("arm").style.width = (arm.progress * 100) + "%"; $("arm").style.background = arm.target ? COLORS[arm.target] : "#555";
}

function onFrame(now, meta) {
  const t = now / 1000; idx++;
  fpsEst = fpsEst ? 0.9 * fpsEst + 0.1 * 1000 / Math.max(1, now - lastWall) : 25; lastWall = now;
  const d0 = performance.now(), res = landmarker.detectForVideo(video, now), lm = res.landmarks?.[0] ?? null; draw(lm);
  detMs = 0.9 * detMs + 0.1 * (performance.now() - d0); ageMs = meta?.captureTime ? now - meta.captureTime : null;
  if (!lm) {
    if (buf.length) buf.push([t, null]);
    lostSince ??= t; if (t - lostSince > HAND_LOST_RESET && (round.t0 !== null || shaker.count)) newRound();
  } else {
    lostSince = null; const k169 = video.videoWidth / video.videoHeight / (16 / 9), lmN = lm.map(p => ({ x: p.x * k169, y: p.y, z: p.z * k169 })), raw = rawFeatures(lmN), wy = raw[21];   // portrait -> 16:9 units used in training
    if ($("rec").value) buf.push([t, lmN.flatMap(p => [p.x, p.y, p.z])]);
    let just = false;
    if (phase === "SHAKE") {
      const t0 = lastShake.update(t, raw, shaker.count, NEED);
      if (t0 !== null) { phase = "THROW"; round.reset(); arm.reset(); round.t0 = t0; round.forceRock(t); gate.start(t); throwIdx = idx; bufIdx.throw = buf.length; just = true; }
      else if (shaker.update(t, wy)) { rest.start(t); lastShake.on = false; phase = "THROW"; round.reset(); arm.reset(); round.rockAllowed = false; gate.start(t); throwIdx = idx; bufIdx.throw = buf.length; }
    } else {
      round.rockAllowed = gate.update(t, wy);
      const open = !round.commit; just = round.update(t, raw);
      if (open && !round.commit && rest.update(t, raw) && 1000 * (t - round.t0) >= CFG.minCommitMs) { round.forceRock(t); just = true; }
    }
    if (just) { bufIdx.commit = buf.length; snapshot(lm, round.commit.label, idx); const c = round.commit;
        $("capInfo").textContent = `frame ${idx} (${idx - throwIdx} frames after throw) · ${Math.round(c.ms)} ms · ${c.label} ${Math.round(c.conf * 100)}%`;
        logLines.unshift(`${c.label} ${Math.round(c.conf * 100)}% at frame +${idx - throwIdx} (${Math.round(c.ms)} ms) → robot ${BEATS[c.label]}`); $("log").innerHTML = logLines.slice(0, 40).join("<br>"); }
  }
  if (phase === "THROW") {
    if (round.commit) arm.update(t, BEATS[round.commit.label], false); else if (round.specClass !== null) arm.update(t, BEATS[LABELS[round.specClass]], true); else arm.update(t, null, true);
    if (round.commit && t - round.committedAt > RESET_AFTER_COMMIT) newRound();
  }
  setUI(); $("stats").textContent = `${statsBase} · live ${Math.round(fpsEst)} fps · hand detection ${detMs.toFixed(0)} ms` + (ageMs != null ? ` · camera→screen ${ageMs.toFixed(0)} ms` : "");
}

let looping = false;
function loop() {
  if (looping) return; looping = true;
  const tick = (now, meta) => { try { onFrame(now, meta); } catch (e) { msg("Error: " + e.message); console.error(e); } if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(tick); else requestAnimationFrame(tick); };
  video.requestVideoFrameCallback ? video.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
}

$("start").onclick = async () => { $("start").disabled = true; try { if (!model) await init(); await startCamera(); $("flip").disabled = $("newround").disabled = false; $("start").textContent = "Running"; }
  catch (e) { msg("Could not start: " + e.message + (location.protocol === "http:" && location.hostname !== "localhost" ? " (camera needs https)" : "")); $("start").disabled = false; } };
$("flip").onclick = async () => { facing = facing === "user" ? "environment" : "user"; looping = looping; await startCamera(); };
$("newround").onclick = () => newRound();
$("dl").onclick = () => { saveRound(); const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify({ rounds: saved })], { type: "application/json" })); a.download = `rps_rounds_${Date.now()}.json`; a.click(); };
setUI();
