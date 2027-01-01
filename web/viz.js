import * as THREE from "three";
import { OrbitControls } from "./vendor/three/controls/OrbitControls.js";

const $ = id => document.getElementById(id), COL = { ROCK: "#e8823c", PAPER: "#78c85a", SCISSORS: "#c86ea0" }, LAB = ["ROCK", "PAPER", "SCISSORS"];
const BONES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [9, 10], [10, 11], [11, 12], [13, 14], [14, 15], [15, 16], [0, 17], [17, 18], [18, 19], [19, 20], [5, 9], [9, 13], [13, 17]];
const FCOL = [0xff9f43, 0x54a0ff, 0x1dd1a1, 0xfeca57, 0xff6b81], FINGER_OF = i => i === 0 ? 5 : i <= 4 ? 0 : i <= 8 ? 1 : i <= 12 ? 2 : i <= 16 ? 3 : 4;
let D, ri = 0, epoch = 30, t = 0, playing = false, trainTimer = null, speed = 0.5;

// ---------- three.js scene ----------
const stage = $("stage"), renderer = new THREE.WebGLRenderer({ antialias: true }); renderer.setPixelRatio(Math.min(2, devicePixelRatio)); stage.appendChild(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x0b0b10);
const cam = new THREE.PerspectiveCamera(40, 4 / 3, 0.1, 100); cam.position.set(0.8, 0.6, 6.2); const ctl = new OrbitControls(cam, renderer.domElement); ctl.target.set(0, 0.2, 0); ctl.enableDamping = true;
scene.add(new THREE.AmbientLight(0xffffff, 0.8)); const dl = new THREE.DirectionalLight(0xffffff, 1.1); dl.position.set(3, 6, 5); scene.add(dl);
const grid = new THREE.GridHelper(14, 28, 0x33333f, 0x22222b); grid.position.y = -2.6; scene.add(grid);
const hand = new THREE.Group(); scene.add(hand);
const joints = Array.from({ length: 21 }, (_, i) => { const m = new THREE.Mesh(new THREE.SphereGeometry(i === 0 ? 0.11 : 0.065, 16, 12), new THREE.MeshStandardMaterial({ color: i === 0 ? 0xffffff : FCOL[FINGER_OF(i)], roughness: .4 })); hand.add(m); return m; });
const bones = BONES.map(([a, b]) => { const m = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 1, 8), new THREE.MeshStandardMaterial({ color: FCOL[FINGER_OF(b)], roughness: .5 })); m.userData = { a, b }; hand.add(m); return m; });
const palm = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshStandardMaterial({ color: 0xc9a88a, side: THREE.DoubleSide, transparent: true, opacity: .55 })); hand.add(palm);
const TRAIL_N = 240, trailGeo = new THREE.BufferGeometry(), trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: 0x3ddc84 })); scene.add(trail);
const markers = new THREE.Group(); scene.add(markers); let trailPts = [];

function resize() { const w = stage.clientWidth, h = stage.clientHeight; renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix(); } addEventListener("resize", resize);

// ---------- poses ----------
const mix = (a, b, f) => a + (b - a) * f;
function frameAt(arr, ts, tt) {                            // linear interpolation of per-frame arrays at time tt
  let hi = ts.findIndex(x => x >= tt); if (hi < 0) hi = ts.length - 1; const lo = Math.max(0, hi - 1), f = ts[hi] === ts[lo] ? 0 : (tt - ts[lo]) / (ts[hi] - ts[lo]);
  return arr[lo].map((v, i) => mix(v, arr[hi][i], Math.min(1, Math.max(0, f))));
}
function livePose(r, tt, ctx) {                            // MediaPipe landmarks -> 3D (hand-size units; wrist y relative to this round's mean)
  const f = frameAt(r.lm, r.t, tt), A = 16 / 9, P = [];
  for (let i = 0; i < 21; i++) P.push(new THREE.Vector3(((f[i * 3] - 0.5) * A - ctx.cx) * ctx.S, -(f[i * 3 + 1] - ctx.cy) * ctx.S, -f[i * 3 + 2] * A * ctx.S * 1.0));
  return P;
}
const MCP = [[0.32, 0.97], [0, 1.0], [-0.30, 0.95], [-0.58, 0.85]], SEG = [[.45, .28, .22], [.5, .31, .23], [.46, .29, .22], [.36, .2, .18]];
function simPose(r, tt, ctx) {                              // forward kinematics: 4 curls + wrist height -> 21 joints, palm facing the viewer
  const k = Math.min(r.curl.length - 1, Math.max(0, Math.round(tt * 60))), c = r.curl[k], wy = r.wy[k], oy = -(wy - ctx.wyMean), P = Array.from({ length: 21 }, () => new THREE.Vector3());
  P[0].set(0, oy, 0);
  [[5, 0], [9, 1], [13, 2], [17, 3]].forEach(([base, f]) => {
    const [mx, my] = MCP[f], cu = c[f], ang = [cu * 85, cu * 100, cu * 65].map(d => d * Math.PI / 180); let th = 0, y = my, z = 0;
    P[base].set(mx, oy + my, 0);
    for (let s = 0; s < 3; s++) { th += ang[s]; y += Math.cos(th) * SEG[f][s]; z += Math.sin(th) * SEG[f][s]; P[base + 1 + s].set(mx, oy + y, z); }
  });
  const tc = (c[2] + c[3]) / 2, a0 = mix(1.1, 0.1, tc);                            // thumb folds across the palm with ring/pinky curl
  const th0 = new THREE.Vector3(0.38, oy + 0.28, 0.05); P[1].copy(th0); let cur = th0.clone(), a = a0;
  [0.3, 0.28, 0.26].forEach((L, s) => { cur = cur.clone().add(new THREE.Vector3(Math.sin(a) * L * 0.8, Math.cos(a) * L, tc * 0.25 * L * (s + 1))); a -= tc * 0.7 * 0.9; P[2 + s].copy(cur); });
  return P;
}

function posesFor(r) { return r.src === "sim" ? simPose : livePose; }
function ctxFor(r) {
  if (r.src === "sim") return { wyMean: r.wy.reduce((a, b) => a + b, 0) / r.wy.length };
  const n = r.lm.length, A = 16 / 9; let hs = 0, cy = 0, cx = 0;
  r.lm.forEach(f => { hs += Math.hypot((f[27] - f[0]) * A, f[28] - f[1]); cy += f[1]; cx += f[0]; }); hs /= n; cy /= n; cx /= n;
  return { S: 1 / hs, cy, cx: (cx - 0.5) * A };
}

// ---------- drawing the hand + trail ----------
const up = new THREE.Vector3(0, 1, 0);
function updateHand(P) {
  P.forEach((p, i) => joints[i].position.copy(p));
  bones.forEach(m => { const a = P[m.userData.a], b = P[m.userData.b], d = b.clone().sub(a), L = d.length(); m.position.copy(a).add(b).multiplyScalar(.5); m.scale.set(1, Math.max(L, 1e-4), 1); m.quaternion.setFromUnitVectors(up, d.normalize()); });
  const pos = [0, 5, 9, 13, 17].flatMap(i => P[i].toArray()), idx = [0, 1, 2, 0, 2, 3, 0, 3, 4];     // palm fan
  palm.geometry.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); palm.geometry.setIndex(idx); palm.geometry.computeVertexNormals();
}
function setTrail(r, ctx) {                                  // whole wrist path of the round, drawn once
  trailPts = []; const pose = posesFor(r);
  for (let tt = 0; tt <= r.t[r.t.length - 1]; tt += 1 / 30) trailPts.push(pose(r, tt, ctx)[0].clone());
  trailGeo.setFromPoints(trailPts); markers.clear();
  const mk = (tt, color) => { const m = new THREE.Mesh(new THREE.SphereGeometry(0.13, 12, 10), new THREE.MeshBasicMaterial({ color })); m.position.copy(pose(r, Math.min(tt, r.t[r.t.length - 1]), ctx)[0]); markers.add(m); };
  if (r.src === "live") mk(r.throw_t, 0x00c8ff);
  const c = commitOf(r); if (c) mk(c, 0xffd84d);
}
function commitOf(r) {                                        // absolute round time of the model's commit at the current epoch
  const e = D.epochs[epoch], cm = e && e.commits[r.id]; if (cm) return r.grid_t0 + cm[1] / 1000; return r.src === "live" && !r.heldout ? r.commit_t : null;
}

// ---------- charts ----------
function chart(cv, draw) { const g = cv.getContext("2d"); g.clearRect(0, 0, cv.width, cv.height); draw(g, cv.width, cv.height); }
function drawProbs() {
  const r = D.rounds[ri], e = D.epochs[epoch], p = e.probs[r.id], note = $("probNote");
  chart($("probCh"), (g, W, H) => {
    const L = 34, B = 22, tmax = r.t[r.t.length - 1], X = tt => L + (tt / tmax) * (W - L - 8), Y = v => 8 + (1 - v) * (H - B - 12);
    g.strokeStyle = "#2a2a35"; g.fillStyle = "#8a8a98"; g.font = "11px sans-serif"; [0, .5, 1].forEach(v => { g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(W - 8, Y(v)); g.stroke(); g.fillText(Math.round(v * 100) + "%", 2, Y(v) + 4); });
    for (let s = 0; s <= tmax; s += 0.5) g.fillText(s.toFixed(1), X(s) - 6, H - 6);
    if (r.src === "live") { g.strokeStyle = "#00c8ff"; g.setLineDash([4, 3]); g.beginPath(); g.moveTo(X(r.throw_t), 6); g.lineTo(X(r.throw_t), H - B); g.stroke(); g.setLineDash([]); }
    if (p) {
      LAB.forEach((lab, k) => { g.strokeStyle = COL[lab]; g.lineWidth = lab === r.label ? 3 : 1.5; g.beginPath(); p.forEach((v, i) => { const x = X(r.grid_t0 + i / D.grid_hz), y = Y(v[k]); i ? g.lineTo(x, y) : g.moveTo(x, y); }); g.stroke(); });
      g.lineWidth = 1; const c = commitOf(r); if (c != null) { g.strokeStyle = "#ffd84d"; g.beginPath(); g.moveTo(X(c), 6); g.lineTo(X(c), H - B); g.stroke(); }
    }
    g.strokeStyle = "#fff"; g.lineWidth = 1; g.beginPath(); g.moveTo(X(t), 4); g.lineTo(X(t), H - B); g.stroke();
  });
  const cm = e.commits[r.id];
  note.innerHTML = !p ? "This round was used for training, so there is no held-out prediction. Pick a round marked ‘held-out’ to watch the model learn it." :
    `Thick line = the true gesture (<span class="tag" style="background:${COL[r.label]}">${r.label}</span>). ` + (cm ? `At epoch ${epoch} the model commits <b>${LAB[cm[0]]}</b> after ${cm[1]} ms ${LAB[cm[0]] === r.label ? "✅" : "❌"}` : `At epoch ${epoch} it never reaches a confident commit.`);
}
function drawLoss() {
  chart($("lossCh"), (g, W, H) => {
    const L = 34, B = 20, n = D.epochs.length - 1, X = i => L + (i / n) * (W - L - 8), Y = v => 8 + (1 - v) * (H - B - 12), ml = Math.max(...D.epochs.slice(1).map(e => e.loss));
    g.strokeStyle = "#2a2a35"; g.fillStyle = "#8a8a98"; g.font = "11px sans-serif"; [0, .5, 1].forEach(v => { g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(W - 8, Y(v)); g.stroke(); g.fillText(Math.round(v * 100) + "%", 2, Y(v) + 4); });
    const line = (fn, color, w = 2) => { g.strokeStyle = color; g.lineWidth = w; g.beginPath(); D.epochs.forEach((e, i) => { const v = fn(e); if (v == null || Number.isNaN(v)) return; i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v)); }); g.stroke(); };
    line(e => e.loss / ml, "#ff7a7a"); line(e => e.acc, "#7aa7ff"); line(e => e.heldout_end_acc, "#3ddc84", 3); line(e => e.heldout_commit_acc, "#ffd84d", 3);
    g.fillStyle = "#ff7a7a"; g.fillText("loss (scaled)", L + 4, 14); g.fillStyle = "#7aa7ff"; g.fillText("train acc", L + 90, 14); g.fillStyle = "#3ddc84"; g.fillText("held-out final-pose acc", L + 150, 14); g.fillStyle = "#ffd84d"; g.fillText("held-out commit acc", L + 300, 14);
    g.strokeStyle = "#fff"; g.lineWidth = 1; g.beginPath(); g.moveTo(X(epoch), 4); g.lineTo(X(epoch), H - B); g.stroke(); g.fillStyle = "#8a8a98"; g.fillText("epoch →", W - 56, H - 4);
  });
  const e = D.epochs[epoch]; $("epochTxt").textContent = "epoch " + epoch;
  $("epochNote").textContent = epoch ? `train accuracy ${(e.acc * 100).toFixed(0)}% · held-out rounds: final pose ${(e.heldout_end_acc * 100).toFixed(0)}%, commit ${(e.heldout_commit_acc * 100).toFixed(0)}% (${D.n_test_rounds} rounds the model never trained on)` : "epoch 0 = untrained network (random guesses)";
  $("cm").innerHTML = "<tr><th></th>" + LAB.map(l => `<th>${l.slice(0, 4)}</th>`).join("") + "</tr>" + e.confusion.map((row, i) => `<tr><th>${LAB[i].slice(0, 4)}</th>${row.map((v, j) => `<td style="${i === j && v ? "background:#1f5c3a" : v ? "background:#6a2a2a" : ""}">${v}</td>`).join("")}</tr>`).join("") + "<caption class='mut' style='caption-side:bottom;text-align:left'>rows = true gesture, columns = committed (held-out rounds)</caption>";
}

// ---------- round / time control ----------
function selectRound(i) {
  ri = i; const r = D.rounds[i]; t = 0; ctx = ctxFor(r); setTrail(r, ctx); $("time").value = 0;
  $("srcNote").textContent = (r.src === "sim" ? "SIMULATED hand (forward kinematics from simulated finger curls)" : "YOUR real hand — MediaPipe landmarks from the webcam") + " · drag to rotate, scroll/pinch to zoom";
  draw();
}
let ctx = null;
function draw() {
  const r = D.rounds[ri], pose = posesFor(r)(r, t, ctx); updateHand(pose);
  const tmax = r.t[r.t.length - 1]; $("timeTxt").textContent = t.toFixed(2) + " / " + tmax.toFixed(2) + " s"; $("time").value = Math.round(t / tmax * 1000);
  const phase = r.src === "sim" ? "simulated throw" : t < r.throw_t ? "SHAKING…" : "THROW!", c = commitOf(r), e = D.epochs[epoch];
  const committed = c != null && t >= c; $("hudPhase").innerHTML = `<span class="tag" style="background:${COL[r.label]}">${r.label}</span> ${committed ? "→ model says <span style='color:#ffd84d'>" + LAB[(e.commits[r.id] || [LAB.indexOf(r.predicted)])[0]] + "</span>" : phase}`;
  $("hudInfo").textContent = `${r.src === "sim" ? "simulated" : "real"} round · epoch ${epoch}`;
  drawProbs();
}
let last = performance.now();
function tick(now) {
  const dt = (now - last) / 1000; last = now;
  if (playing) { const r = D.rounds[ri], tmax = r.t[r.t.length - 1]; t += dt * speed; if (t >= tmax) { t = 0; } draw(); }
  ctl.update(); renderer.render(scene, cam); requestAnimationFrame(tick);
}

async function main() {
  D = await (await fetch("viz_data.json", { cache: "no-store" })).json(); resize();
  const opt = (g, i, r) => { const o = document.createElement("option"); o.value = i; o.textContent = `${r.label} · ${r.id}` + (r.src === "live" ? ` (you predicted: ${r.predicted || "-"})` : ""); g.appendChild(o); };
  const groups = [["Your webcam rounds — held-out (watch the model learn these)", r => r.src === "live" && r.heldout], ["Your webcam rounds — used for training", r => r.src === "live" && !r.heldout], ["Simulated hands", r => r.src === "sim"]];
  groups.forEach(([name, f]) => { const g = document.createElement("optgroup"); g.label = name; D.rounds.forEach((r, i) => f(r) && opt(g, i, r)); $("round").appendChild(g); });
  $("round").onchange = e => selectRound(+e.target.value); $("play").onclick = () => { playing = !playing; $("play").textContent = playing ? "⏸ Pause" : "▶ Play"; };
  $("speed").onchange = e => speed = +e.target.value;
  $("time").oninput = e => { const r = D.rounds[ri]; t = e.target.value / 1000 * r.t[r.t.length - 1]; draw(); };
  $("epoch").max = D.epochs.length - 1; $("epoch").value = epoch = D.epochs.length - 1;
  $("epoch").oninput = e => { epoch = +e.target.value; drawLoss(); setTrail(D.rounds[ri], ctx); draw(); };
  $("train").onclick = () => {
    if (trainTimer) { clearInterval(trainTimer); trainTimer = null; $("train").textContent = "▶ Replay training"; return; }
    epoch = 0; playing = true; $("play").textContent = "⏸ Pause"; $("train").textContent = "⏹ Stop";
    trainTimer = setInterval(() => { $("epoch").value = epoch; drawLoss(); setTrail(D.rounds[ri], ctx); draw(); if (epoch >= D.epochs.length - 1) { clearInterval(trainTimer); trainTimer = null; $("train").textContent = "▶ Replay training"; } epoch++; }, 1100);
  };
  const first = D.rounds.findIndex(r => r.src === "live" && r.heldout); $("round").value = first; selectRound(first); drawLoss(); requestAnimationFrame(tick);
}
main().catch(e => { document.body.insertAdjacentHTML("afterbegin", `<pre style="color:#ff8080;padding:12px">${e.stack}</pre>`); });
