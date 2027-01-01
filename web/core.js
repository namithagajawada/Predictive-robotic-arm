// Browser port of scripts/rps_demo.py + scripts/rich_features.py. No DOM here so it can be parity-tested in Node.
export const LABELS = ["ROCK", "PAPER", "SCISSORS"];
export const BEATS = { ROCK: "PAPER", PAPER: "SCISSORS", SCISSORS: "ROCK" };
export const CFG = { thresh: 0.80, hold: 3, minCommitMs: 150, rockThresh: 0.80, rockMinMs: 0, specThresh: 0.60, gridHz: 60 };
const clip = (x, a, b) => Math.min(b, Math.max(a, x));
const FING = [[5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]];

// ---- per-camera-frame features. out[0..21] = rich_features.raw_features, out[22..25] = legacy 2D curls (curl10 models) ----
export function rawFeatures(lm, aspect = 16 / 9) {
  const P = lm.map(p => [p.x * aspect, p.y, p.z * aspect]);
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const n3 = v => Math.hypot(v[0], v[1], v[2]), n2 = v => Math.hypot(v[0], v[1]);
  const ang = (a, b, c) => { const u = sub(a, b), v = sub(c, b); return clip((1 + (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (n3(u) * n3(v) + 1e-9)) / 2, 0, 1); };
  const w = P[0], hs2 = n2(sub(P[9], w)) + 1e-6, out = new Float64Array(26);
  FING.forEach(([m, pi, d, tp], i) => {
    out[i] = clip((2 - n2(sub(P[tp], w)) / (n2(sub(P[m], w)) + 1e-6)) / 1.2, 0, 1);
    out[4 + i] = clip((2 - n3(sub(P[tp], w)) / (n3(sub(P[m], w)) + 1e-6)) / 1.2, 0, 1);
    out[8 + i] = ang(w, P[m], P[pi]); out[12 + i] = ang(P[m], P[pi], P[d]);
    const dt = Math.hypot(lm[tp].x - lm[0].x, lm[tp].y - lm[0].y), dm = Math.hypot(lm[m].x - lm[0].x, lm[m].y - lm[0].y);   // un-aspected, as in finger_curls()
    out[22 + i] = clip((2 - dt / (dm + 1e-6)) / 1.2, 0, 1);
  });
  [[8, 12], [12, 16], [16, 20]].forEach(([a, b], j) => { out[16 + j] = n2(sub(P[a], P[b])) / hs2; });
  out[19] = n3(sub(P[4], P[5])) / hs2; out[20] = n3(sub(P[4], P[17])) / hs2;
  out[21] = lm[0].y / (Math.hypot(lm[9].x - lm[0].x, lm[9].y - lm[0].y) + 1e-6);   // wrist height in hand-size units
  return out;
}

export class GRU {
  constructor(m) { Object.assign(this, { nf: m.nf, u: m.units, W: Float64Array.from(m.W), U: Float64Array.from(m.U), b: Float64Array.from(m.b), Wd: Float64Array.from(m.Wd), bd: Float64Array.from(m.bd), features: m.features }); this.reset(); }
  reset() { this.h = new Float64Array(this.u); }
  step(x) {
    const u = this.u, u3 = 3 * u, xp = new Float64Array(u3), hp = new Float64Array(u3), sig = v => 1 / (1 + Math.exp(-v));
    for (let j = 0; j < u3; j++) { xp[j] = this.b[j]; hp[j] = this.b[u3 + j]; }
    for (let i = 0; i < this.nf; i++) { const xi = x[i], r = i * u3; for (let j = 0; j < u3; j++) xp[j] += xi * this.W[r + j]; }
    for (let i = 0; i < u; i++) { const hi = this.h[i], r = i * u3; for (let j = 0; j < u3; j++) hp[j] += hi * this.U[r + j]; }
    for (let j = 0; j < u; j++) {
      const z = sig(xp[j] + hp[j]), r = sig(xp[u + j] + hp[u + j]), hh = Math.tanh(xp[2 * u + j] + r * hp[2 * u + j]);
      this.h[j] = z * this.h[j] + (1 - z) * hh;
    }
    const o = new Float64Array(3); let mx = -1e9;
    for (let k = 0; k < 3; k++) { let s = this.bd[k]; for (let j = 0; j < u; j++) s += this.h[j] * this.Wd[j * 3 + k]; o[k] = s; mx = Math.max(mx, s); }
    let sum = 0; for (let k = 0; k < 3; k++) { o[k] = Math.exp(o[k] - mx); sum += o[k]; } return o.map(v => v / sum);
  }
}

// ---- one prediction round: lerp camera-frame features onto a 60 Hz grid, run the GRU, commit/speculate ----
export class Round {
  constructor(gru) { this.gru = gru; this.reset(); }
  reset() {
    this.gru.reset(); this.t0 = null; this.last = null; this.probs = [1 / 3, 1 / 3, 1 / 3]; this.streak = 0; this.streakCls = -1;
    this.commit = null; this.committedAt = null; this.startCurl = null; this.onsetT = null; this.tick = 0; this.ema = null; this.prevWy = null; this.prevCurl = null;
    this.rockAllowed = true; this.specC = -1; this.specStreak = 0; this.specClass = null; this.specStartMs = null; this.gridNext = 0;
  }
  _features(g) {
    const f = this.gru.features, curl = f === "curl10" ? [g[22], g[23], g[24], g[25]] : [g[0], g[1], g[2], g[3]], wy = g[21];   // curl10 = legacy un-aspected curls; curl10a/rich27 = aspect-corrected
    const vel = this.prevCurl ? curl.map((c, i) => c - this.prevCurl[i]) : [0, 0, 0, 0]; this.prevCurl = curl;
    this.ema = this.ema === null ? wy : 0.95 * this.ema + 0.05 * wy;
    const vy = this.prevWy === null ? 0 : clip((wy - this.prevWy) * CFG.gridHz / 10, -3, 3); this.prevWy = wy;
    const tail = [(wy - this.ema) / 2, vy];
    return f.startsWith("curl10") ? [...curl, ...vel, ...tail] : [...Array.from(g.slice(0, 21)), ...vel, ...tail];
  }
  forceRock(t) { this.t0 ??= t; this.commit = { label: "ROCK", conf: this.probs[0], ms: 1000 * (t - this.t0), msSinceOnset: null, rule: true }; this.committedAt = t; }   // conf stays the GRU's own Rock probability
  update(t, raw) {                       // returns true on the frame a commit happens
    if (this.t0 === null) this.t0 = t;
    if (!this.last) { this.last = { t, raw }; this.gridNext = t; }
    const { t: tp, raw: rp } = this.last; let just = false, n = 0;
    while (this.gridNext <= t && n < 8 && !this.commit) {
      const a = t === tp ? 0 : clip((this.gridNext - tp) / (t - tp), 0, 1), g = rp.map((v, i) => v + (raw[i] - v) * a);
      const c4 = this.gru.features === "curl10" ? [g[22], g[23], g[24], g[25]] : [g[0], g[1], g[2], g[3]], mc = (c4[0] + c4[1] + c4[2] + c4[3]) / 4;
      if (this.startCurl === null && this.tick >= 4) this.startCurl = mc;
      if (this.onsetT === null && this.startCurl !== null && Math.abs(mc - this.startCurl) > 0.15) this.onsetT = this.gridNext;
      this.probs = Array.from(this.gru.step(this._features(g))); this.tick++;
      const c = this.probs.indexOf(Math.max(...this.probs)), p = this.probs[c];
      if (p >= CFG.thresh && c === this.streakCls) this.streak++; else if (p >= CFG.thresh) { this.streak = 1; this.streakCls = c; } else { this.streak = 0; this.streakCls = -1; }
      this.gridNext += 1 / CFG.gridHz; n++;
      const ms = 1000 * (this.gridNext - this.t0), k = this.streakCls;
      let ok = this.streak >= CFG.hold && ms >= CFG.minCommitMs;
      if (ok && LABELS[k] === "ROCK") ok = this.probs[k] >= CFG.rockThresh && ms >= CFG.rockMinMs && this.rockAllowed;
      const sp = p >= CFG.specThresh && ms >= CFG.minCommitMs && (c !== 0 || (this.rockAllowed && p >= CFG.thresh));
      if (sp && c === this.specC) this.specStreak++; else { this.specC = sp ? c : -1; this.specStreak = sp ? 1 : 0; }
      this.specClass = this.specStreak >= 2 ? this.specC : null;
      if (this.specClass !== null && this.specStartMs === null) this.specStartMs = ms;
      if (ok && !this.commit) {
        this.commit = { label: LABELS[k], conf: this.probs[k], ms, msSinceOnset: this.onsetT === null ? null : 1000 * (this.gridNext - this.onsetT) };
        this.committedAt = t; just = true;
      }
    }
    if (this.gridNext < t - 0.25) this.gridNext = t;
    this.last = { t, raw }; return just;
  }
}

export class ShakeCounter {            // counts fist pumps (wrist bottoms), amplitude in hand-size units
  constructor(need, amp = 0.35, timeout = 2.5) { Object.assign(this, { need, amp, timeout }); this.reset(); }
  reset() { this.count = 0; this.dir = 0; this.ext = null; this.hi = null; this.lo = null; this.y = null; this.lastT = null; }
  update(t, wy) {                      // wy already in hand-size units
    this.y = this.y === null ? wy : 0.5 * this.y + 0.5 * wy; const y = this.y;
    if (this.lastT !== null && this.count && t - this.lastT > this.timeout) { this.reset(); this.y = y; }
    if (this.dir === 0) {
      this.hi = this.hi === null ? y : Math.max(this.hi, y); this.lo = this.lo === null ? y : Math.min(this.lo, y);
      if (this.hi - y > this.amp) { this.dir = -1; this.ext = y; } else if (y - this.lo > this.amp) { this.dir = 1; this.ext = y; }
      return false;
    }
    let bottom = false;
    if (this.dir === 1) { if (y > this.ext) this.ext = y; else if (this.ext - y > this.amp) { this.dir = -1; this.ext = y; bottom = true; } }
    else { if (y < this.ext) this.ext = y; else if (y - this.ext > this.amp) { this.dir = 1; this.ext = y; } }
    if (bottom) { this.count++; this.lastT = t; }
    return bottom && this.count >= this.need;
  }
}

export class ThrowGate {               // Rock allowed marginS after the hand ARRIVES back at its start height (see scripts/rps_demo.py)
  constructor(rise = 0.35, back = 0.85, marginS = 0.10, fallbackS = 2.0) { Object.assign(this, { rise, back, marginS, fallbackS }); }
  start(t) { this.t0 = t; this.first = []; this.startY = null; this.top = null; this.arrivalT = null; }
  update(t, wy) {
    if (this.startY === null) { this.first.push(wy); if (this.first.length >= 3) { this.startY = this.first.reduce((a, b) => a + b, 0) / this.first.length; this.top = this.startY; } return false; }
    this.top = Math.min(this.top, wy);
    if (this.arrivalT === null && this.startY - this.top > this.rise && (wy - this.top) >= this.back * (this.startY - this.top)) this.arrivalT = t;
    return (this.arrivalT !== null && t - this.arrivalT >= this.marginS) || (t - this.t0 >= this.fallbackS);
  }
}

// "Resting closed fist = Rock": port of scripts/rock_rule.py, for throws where the GRU stays unsure (pause before the throw, small downstroke)
export class RestingFist {
  constructor(holdS = 0.35, fallbackS = 2.0, still = 0.20, closed = 0.6, drop = 0.5, rise = 0.35) { Object.assign(this, { holdS, fallbackS, still, closed, drop, rise }); this.start(0); }
  start(t) { this.t0 = t; this.first = []; this.top = null; this.buf = []; }
  update(t, raw) {
    const wy = raw[21]; if (this.first.length < 3) this.first.push(wy);
    const start = this.first.reduce((a, b) => a + b, 0) / this.first.length; this.top = this.top === null ? wy : Math.min(this.top, wy);
    if ((raw[0] + raw[1]) / 2 < this.closed) { this.buf = []; return false; }
    this.buf.push([t, wy]); while (this.buf.length > 1 && t - this.buf[1][0] >= this.holdS) this.buf.shift();
    const ys = this.buf.map(b => b[1]); if (t - this.buf[0][0] < this.holdS - 1e-6 || Math.max(...ys) - Math.min(...ys) > this.still) return false;
    const rose = start - this.top; return (rose > this.rise && wy - this.top >= this.drop * rose) || t - this.t0 >= this.fallbackS;
  }
}
export class LastShakeRock {           // Rock shown ON the last shake: the fist comes down and stays. Returns the time that shake began, or null
  constructor() { this.r = new RestingFist(0.6, Infinity); this.on = false; }
  update(t, raw, count, need) {
    if (count < need - 1) { this.on = false; return null; }
    if (!this.on) { this.on = true; this.r.start(t); }
    if (!this.r.update(t, raw)) return null; this.on = false; return this.r.t0;
  }
}

export class ArmSim {
  constructor(armS = 0.3) { this.armS = armS; this.reset(); }
  reset() { this.target = null; this.progress = 0; this.t = null; this.retargets = 0; this.tentative = true; }
  update(t, target, tentative) {
    const dt = this.t === null ? 0 : Math.max(0, t - this.t); this.t = t; if (target === null) return;
    if (target !== this.target) { if (this.target !== null) this.retargets++; this.target = target; this.progress = 0; }
    this.tentative = tentative; this.progress = Math.min(1, this.progress + dt / this.armS);
  }
  readyInMs(finalTarget) { return this.target === finalTarget ? 1000 * this.armS * (1 - this.progress) : 1000 * this.armS; }
}
