"""Live Rock-Paper-Scissors early-prediction demo (camera or video file).

Start each round with a CLOSED FIST, then play your gesture. The GRU (models/rps_gru_curl.keras) predicts
the gesture while it is still being formed and commits as soon as it is confident. The "robot" then
answers with the winning move.

  .venv/bin/python scripts/rps_demo.py                    # webcam 0
  .venv/bin/python scripts/rps_demo.py --video usable/Paper.mp4
  .venv/bin/python scripts/rps_demo.py --video usable/Paper.mp4 --headless   # print only, no window

Keys: SPACE = new round, Q = quit.  Frame-rate independent: the finger-curl signal is resampled to the
60 Hz grid the model was trained on, so 30 fps and 60 fps cameras both work.
"""
import argparse, os, sys, time
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).parent))
from hand_features import finger_curls
from rich_features import raw_features
from rock_rule import RestingFist

BASE = Path(__file__).resolve().parent.parent
LABELS = ["ROCK", "PAPER", "SCISSORS"]
BEATS = {"ROCK": "PAPER", "PAPER": "SCISSORS", "SCISSORS": "ROCK"}   # robot's winning reply
GRID_HZ = 60.0
THRESH, HOLD = 0.80, 3          # commit: conf >= THRESH for HOLD consecutive 60 Hz steps
MIN_COMMIT_MS = 150             # never commit in the first 150 ms after the throw starts
ROCK_THRESH, ROCK_MIN_MS = 0.80, 0     # Rock timing is governed by ThrowGate (downstroke arrival), not a fixed wait
SPEC_THRESH = 0.60              # speculative arm start: non-Rock class held >= 60% for 2 ticks (may be corrected)
ARM_MS_DEFAULT = 300            # simulated time for the arm to travel to its target
USE_OLD = "--old-model" in sys.argv      # --old-model: the 8-feature curl-only model (no wrist context)
RESET_AFTER_COMMIT_S = 3.0
HAND_LOST_RESET_S = 0.8
COLORS = {"ROCK": (60, 130, 230), "PAPER": (120, 200, 90), "SCISSORS": (200, 110, 160)}


class NumpyGRU:
    """The trained Keras GRU(64)+softmax re-implemented in numpy: one step costs microseconds, so the demo keeps full camera fps."""
    def __init__(self):
        live = (BASE / "models" / "rps_gru_live.keras").exists() and not USE_OLD          # trained on your own webcam rounds (best)
        self.feat = "curl10a" if live else "curl10"                                       # curl10a = aspect-corrected curls (rich_features)
        name = "rps_gru_live.keras" if live else "rps_gru_sim.keras" if (BASE / "models" / "rps_gru_sim.keras").exists() and not USE_OLD else "rps_gru_curl.keras"
        print("model:", name)
        src = tf.keras.models.load_model(BASE / "models" / name)
        self.nf = src.input_shape[-1]                              # 8 = curls only, 10 = + wrist height/speed
        self.W, self.U, self.b = src.layers[0].get_weights()       # kernel (nf,3u), recurrent (u,3u), bias (2,3u) [reset_after]
        self.Wd, self.bd = src.layers[2].get_weights()             # layers[1] is Dropout
        self.u = self.U.shape[0]; self.reset()

    def reset(self): self.h = np.zeros(self.u, np.float32)

    def step(self, x):
        sig = lambda v: 1 / (1 + np.exp(-v))
        xp = x @ self.W + self.b[0]; hp = self.h @ self.U + self.b[1]; u = self.u
        z = sig(xp[:u] + hp[:u]); r = sig(xp[u:2 * u] + hp[u:2 * u])
        hh = np.tanh(xp[2 * u:] + r * hp[2 * u:])
        self.h = z * self.h + (1 - z) * hh
        o = self.h @ self.Wd + self.bd; e = np.exp(o - o.max())
        return e / e.sum()


class Round:
    """One prediction round: feeds the GRU at 60 Hz, tracks commit."""
    def __init__(self, model):
        self.model = model; self.reset()

    def reset(self):
        self.model.reset()
        self.t0 = None; self.last = None          # (t, curl4)
        self.probs = np.full(3, 1 / 3); self.streak = 0; self.streak_cls = -1
        self.commit = None                        # dict(label, conf, ms)
        self.committed_at = None; self.start_curl = None; self.onset_t = None
        self.tick = 0
        self._ema = None; self._prev_wy = None
        self.rock_allowed = True                  # main() sets False until the final downstroke is done (see ThrowGate)
        self._spec_c = -1; self.spec_streak = 0; self.spec_class = None; self.spec_start_ms = None

    def _step(self, curl4, vel4, wy=None):
        x = np.concatenate([curl4, vel4])
        if self.model.nf == 10:                   # causal wrist features, identical to training (feats10 in train_sim_compare.py)
            wy = 0.0 if wy is None else wy
            self._ema = wy if self._ema is None else 0.95 * self._ema + 0.05 * wy
            vy = 0.0 if self._prev_wy is None else float(np.clip((wy - self._prev_wy) * GRID_HZ / 10.0, -3, 3))
            self._prev_wy = wy
            x = np.concatenate([x, [(wy - self._ema) / 2.0, vy]])
        self.probs = self.model.step(x.astype(np.float32))
        c = int(self.probs.argmax())
        if self.probs[c] >= THRESH and c == self.streak_cls: self.streak += 1
        elif self.probs[c] >= THRESH: self.streak, self.streak_cls = 1, c
        else: self.streak, self.streak_cls = 0, -1
        self.tick += 1

    def update(self, t, curl4, wy=0.0):
        """t = seconds (monotonic). Returns True when a commit just happened."""
        if self.t0 is None: self.t0 = t
        if self.last is None: self.last = (t, curl4, wy); self.grid_next = t
        just = False
        t_prev, c_prev, wy_prev = self.last
        n = 0
        while self.grid_next <= t and n < 8 and self.commit is None:
            a = 0 if t == t_prev else (self.grid_next - t_prev) / (t - t_prev)
            c = c_prev + (curl4 - c_prev) * np.clip(a, 0, 1)
            wy_i = wy_prev + (wy - wy_prev) * float(np.clip(a, 0, 1))
            vel = c - getattr(self, "_prev_grid_c", c)
            self._prev_grid_c = c
            if self.start_curl is None and self.tick >= 4: self.start_curl = float(np.mean(c))
            if self.onset_t is None and self.start_curl is not None and abs(float(np.mean(c)) - self.start_curl) > 0.15:
                self.onset_t = self.grid_next
            self._step(c, vel, wy_i)
            self.grid_next += 1 / GRID_HZ; n += 1
            elapsed_ms = 1000 * (self.grid_next - self.t0)
            k = self.streak_cls
            ok = self.streak >= HOLD and elapsed_ms >= MIN_COMMIT_MS
            if ok and LABELS[k] == "ROCK":        # a held fist looks like Rock from frame 0: demand more evidence
                ok = self.probs[k] >= ROCK_THRESH and elapsed_ms >= ROCK_MIN_MS and self.rock_allowed
            pc = int(self.probs.argmax()); pp = self.probs[pc]
            sp = pp >= SPEC_THRESH and elapsed_ms >= MIN_COMMIT_MS and (pc != 0 or (self.rock_allowed and pp >= THRESH))
            if sp and pc == self._spec_c: self.spec_streak += 1
            else: self._spec_c, self.spec_streak = (pc, 1) if sp else (-1, 0)
            self.spec_class = self._spec_c if self.spec_streak >= 2 else None
            if self.spec_class is not None and self.spec_start_ms is None: self.spec_start_ms = elapsed_ms
            if ok and self.commit is None:
                self.commit = dict(label=LABELS[k], conf=float(self.probs[k]), ms=1000 * (self.grid_next - self.t0),
                                   ms_since_onset=None if self.onset_t is None else 1000 * (self.grid_next - self.onset_t))
                self.committed_at = t; just = True
        if self.grid_next < t - 0.25: self.grid_next = t      # fell behind: skip ahead
        self.last = (t, curl4, wy)
        return just

    def force_rock(self, t):
        """Resting closed fist (rock_rule.py): answer Rock although the GRU is still unsure. conf stays the GRU's own Rock probability."""
        if self.t0 is None: self.t0 = t
        self.commit = dict(label="ROCK", conf=float(self.probs[0]), ms=1000 * (t - self.t0), ms_since_onset=None, rule=True); self.committed_at = t


class ThrowGate:
    """Rock gate. After the 3rd shake the fist rises and comes DOWN to throw; fingers only open on that last downstroke, so a fist
    held UP must not be called Rock. Rock is allowed `margin_s` after the hand ARRIVES back at its start height (wrist has risen > 0.35
    hand-sizes, then returned to within 15% of the start). From your 34 rounds: Paper/Scissors fingers start opening a median of
    100 ms before / 0 ms after arrival, so waiting 100 ms costs no accuracy and is ~200 ms faster than waiting for the hand to stop.
    Fallback: allowed after `fallback_s` if arrival was never seen."""
    def __init__(self, rise=0.35, back=0.85, margin_s=0.10, fallback_s=2.0):
        self.rise, self.back, self.margin_s, self.fallback_s = rise, back, margin_s, fallback_s

    def start(self, t):
        self.t0 = t; self.first = []; self.start_y = None; self.top = None; self.arrival_t = None

    def update(self, t, wrist_y, hand_size):
        y = wrist_y / max(hand_size, 1e-4)
        if self.start_y is None:
            self.first.append(y)
            if len(self.first) >= 3: self.start_y = float(np.mean(self.first)); self.top = self.start_y
            return False
        self.top = min(self.top, y)
        if self.arrival_t is None and self.start_y - self.top > self.rise and (y - self.top) >= self.back * (self.start_y - self.top):
            self.arrival_t = t
        return (self.arrival_t is not None and t - self.arrival_t >= self.margin_s) or (t - self.t0 >= self.fallback_s)


class ArmSim:
    """Stand-in for the robot arm: travels toward a target in `arm_s` seconds. Speculative target may change (cost: restart)."""
    def __init__(self, arm_s): self.arm_s = arm_s; self.reset()
    def reset(self): self.target = None; self.progress = 0.0; self.t = None; self.retargets = 0; self.tentative = True
    def update(self, t, target, tentative):
        dt = 0 if self.t is None else max(0, t - self.t); self.t = t
        if target is None: return
        if target != self.target:
            if self.target is not None: self.retargets += 1
            self.target, self.progress = target, 0.0
        self.tentative = tentative
        self.progress = min(1.0, self.progress + dt / self.arm_s)
    def ready_in_ms(self, final_target):
        return 1000 * self.arm_s * (1 - self.progress) if self.target == final_target else 1000 * self.arm_s


class ShakeCounter:
    """Counts fist pumps ("rock... paper... scissors..."): one pump = the wrist reaching a bottom, then rising by > amp
    (amp in hand-size units, so it works at any distance). Resets if the pumps stop for `timeout` s."""
    def __init__(self, need, amp=0.35, timeout=2.5):
        self.need, self.amp, self.timeout = need, amp, timeout
        self.reset()

    def reset(self):
        self.count = 0; self.dir = 0; self.ext = None; self.hi = self.lo = None; self.y = None; self.last_t = None

    def update(self, t, wrist_y, hand_size):
        """Returns True on the frame the required number of pumps is completed."""
        y = wrist_y / max(hand_size, 1e-4)
        self.y = y if self.y is None else 0.5 * self.y + 0.5 * y          # light smoothing
        y = self.y
        if self.last_t is not None and self.count and t - self.last_t > self.timeout:
            self.reset(); self.y = y
        if self.dir == 0:                                              # not yet moving
            self.hi = y if self.hi is None else max(self.hi, y); self.lo = y if self.lo is None else min(self.lo, y)
            if self.hi - y > self.amp: self.dir, self.ext = -1, y       # was at bottom, now rising
            elif y - self.lo > self.amp: self.dir, self.ext = 1, y      # was at top, now falling
            return False
        bottom = False
        if self.dir == 1:                                              # falling (y increasing in image coords)
            if y > self.ext: self.ext = y
            elif self.ext - y > self.amp: self.dir, self.ext, bottom = -1, y, True
        else:                                                          # rising
            if y < self.ext: self.ext = y
            elif y - self.ext > self.amp: self.dir, self.ext = 1, y
        if bottom:
            self.count += 1; self.last_t = t
        return bottom and self.count >= self.need


STRIP_H = 200      # bottom strip under the video: the frame captured at the last commit


def draw(frame, rnd, hand_ok, fps, shakes=None, phase="THROW", need=3, last_cap=None, arm=None):
    h, w = frame.shape[:2]
    pw = 330
    canvas = np.full((h + STRIP_H, w + pw, 3), (28, 28, 32), np.uint8); canvas[:h, :w] = frame
    if last_cap is None:
        cv2.putText(canvas, "Captured prediction frame will appear here", (18, h + 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 120, 120), 1)
    else:
        th, tw = last_cap["thumb"].shape[:2]
        canvas[h + 18:h + 18 + th, 18:18 + tw] = last_cap["thumb"]
        cv2.rectangle(canvas, (18, h + 18), (18 + tw, h + 18 + th), COLORS[last_cap["label"]], 2)
        tx = 18 + tw + 24
        cv2.putText(canvas, "FRAME CAPTURED AT PREDICTION", (tx, h + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)
        cv2.putText(canvas, f"{last_cap['label']}  {last_cap['conf']*100:.0f}%", (tx, h + 85), cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLORS[last_cap["label"]], 2)
        cv2.putText(canvas, f"frame {last_cap['frame']}   ({last_cap['frames_since']} frames after throw)", (tx, h + 118), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        cv2.putText(canvas, f"{last_cap['ms']:.0f} ms after throw   |   robot plays {last_cap['robot']}", (tx, h + 145), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
    x0 = w + 18
    cv2.putText(canvas, "EARLY PREDICTION", (x0, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2)
    cv2.putText(canvas, f"camera {fps:.0f} fps -> model 60 Hz", (x0, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    for i, name in enumerate(LABELS):
        y = 100 + i * 46
        cv2.putText(canvas, name, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        cv2.rectangle(canvas, (x0, y + 8), (x0 + 290, y + 22), (60, 60, 64), -1)
        cv2.rectangle(canvas, (x0, y + 8), (x0 + int(290 * rnd.probs[i]), y + 22), COLORS[name], -1)
        cv2.putText(canvas, f"{rnd.probs[i]*100:3.0f}%", (x0 + 240, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    y = 270
    if rnd.commit:
        c = rnd.commit
        cv2.putText(canvas, "COMMITTED", (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)
        cv2.putText(canvas, c["label"], (x0, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, COLORS[c["label"]], 3)
        cv2.putText(canvas, f"conf {c['conf']*100:.0f}%  at {c['ms']:.0f} ms", (x0, y + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
        if c["ms_since_onset"] is not None:
            cv2.putText(canvas, f"{c['ms_since_onset']:.0f} ms after motion began", (x0, y + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
        cv2.putText(canvas, "ROBOT PLAYS", (x0, y + 135), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)
        cv2.putText(canvas, BEATS[c["label"]], (x0, y + 175), cv2.FONT_HERSHEY_SIMPLEX, 1.1, COLORS[BEATS[c["label"]]], 3)
    elif phase == "SHAKE":
        msg = f"SHAKE your fist x{need}" if hand_ok else "Show your hand (fist)"
        cv2.putText(canvas, msg, (x0, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)
        for i in range(need):
            cv2.circle(canvas, (x0 + 20 + i * 50, y + 60), 16, (0, 200, 255), -1 if shakes and i < shakes else 2)
        cv2.putText(canvas, f"{shakes or 0}/{need} shakes", (x0, y + 105), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    else:
        cv2.putText(canvas, "THROW!", (x0, y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 120), 2)
        cv2.putText(canvas, "predicting...", (x0, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    if arm is not None and arm.target:
        yy = h - 78
        cv2.putText(canvas, f"ARM -> {arm.target}" + ("  (tentative)" if arm.tentative else "  (confirmed)") + (f"  corrections {arm.retargets}" if arm.retargets else ""),
                    (x0, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255) if arm.tentative else (120, 255, 150), 1)
        cv2.rectangle(canvas, (x0, yy + 8), (x0 + 290, yy + 20), (60, 60, 64), -1)
        cv2.rectangle(canvas, (x0, yy + 8), (x0 + int(290 * arm.progress), yy + 20), COLORS[arm.target], -1)
    cv2.putText(canvas, "SPACE new round   Q quit", (x0, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video"); ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--shakes", type=int, help="fist pumps required before predicting (default 3 camera, 0 for --video)")
    ap.add_argument("--thresh", type=float, default=0.80, help="commit confidence (analysis: 0.5-0.8 all work; higher only delays)")
    ap.add_argument("--arm-ms", type=float, default=ARM_MS_DEFAULT, help="simulated arm travel time")
    ap.add_argument("--record", choices=LABELS, help="TRAINING DATA MODE: you promise every round in this session is this gesture; "
                    "each round (shakes + throw + after) is saved to data/live/ with its landmarks, true label and what the model predicted")
    ap.add_argument("--capture-dir", help="where commit screenshots + commits.csv go (default captures/)")
    ap.add_argument("--headless", action="store_true"); ap.add_argument("--save", help="write annotated mp4 here")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video if a.video else a.camera)
    if not a.video: cap.set(cv2.CAP_PROP_FPS, 60)
    if not cap.isOpened(): sys.exit("ERROR: could not open " + (a.video or f"camera {a.camera}"))
    file_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    globals()["THRESH"] = a.thresh
    model = NumpyGRU(); rnd = Round(model); gate = ThrowGate(); arm = ArmSim(a.arm_ms / 1000)
    need = a.shakes if a.shakes is not None else (0 if a.video else 3)     # clips have no shakes -> skip for --video
    shaker = ShakeCounter(need) if need else ShakeCounter(1)
    phase = "SHAKE" if need else "THROW"; throw_frame0 = 0; throw_t0 = 0.0; last_cap = None
    cap_dir = Path(a.capture_dir) if a.capture_dir else BASE / "captures"
    live_dir = BASE / "data" / "live"; round_buf = []; round_idx = {"throw": None, "commit": None}

    def save_round():
        """--record: write the finished round (landmarks for every frame, shakes included) as real training data."""
        if a.record and round_buf and round_idx["commit"] is not None and len(round_buf) > 30:
            live_dir.mkdir(parents=True, exist_ok=True)
            f = live_dir / f"{a.record}_{time.strftime('%Y%m%d_%H%M%S')}_{len(list(live_dir.glob(a.record + '_*')))}.npz"
            np.savez_compressed(f, lm=np.stack([b[1] for b in round_buf]), t=np.array([b[0] for b in round_buf]),
                                fps=fps_est, label=a.record, throw_idx=round_idx["throw"] or 0, commit_idx=round_idx["commit"],
                                predicted=rnd.commit["label"] if rnd.commit else "")
            print(f"          recorded {a.record} round -> {f.name} ({len(round_buf)} frames, model said {rnd.commit['label'] if rnd.commit else '-'})", flush=True)
        round_buf.clear(); round_idx.update(throw=None, commit=None)

    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(BASE / "models" / "hand_landmarker.task")),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=1,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
    writer = None; wall0 = time.time(); idx = 0; lost_since = None; fps_est = file_fps; t_prev_wall = wall0
    last_ms = -1; rest = RestingFist(); last_pump = None; log = []           # log: hand landmarks only (no images), to diagnose missed rounds

    with mp.tasks.vision.HandLandmarker.create_from_options(opts) as lm:
        while True:
            ok, frame = cap.read()
            if not ok: break
            t = idx / file_fps if a.video else time.time() - wall0     # video: exact clip time; camera: wall clock
            if not a.video:
                frame = cv2.flip(frame, 1)
                fps_est = 0.9 * fps_est + 0.1 / max(time.time() - t_prev_wall, 1e-3); t_prev_wall = time.time()
            small = cv2.resize(frame, (960, int(frame.shape[0] * 960 / frame.shape[1]))) if frame.shape[1] > 960 else frame
            ms = max(int(t * 1000), last_ms + 1); last_ms = ms
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB)), ms)
            hand_ok = bool(res.hand_landmarks)
            just = False
            if a.record and (hand_ok or round_buf):
                round_buf.append((t, np.array([[q.x, q.y, q.z] for q in res.hand_landmarks[0]], np.float32) if hand_ok else np.full((21, 3), np.nan, np.float32)))
            if hand_ok:
                lost_since = None
                pts = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], np.float32)
                for p in res.hand_landmarks[0]:
                    cv2.circle(small, (int(p.x * small.shape[1]), int(p.y * small.shape[0])), 4, (0, 255, 0), -1)
                hand_size = float(np.linalg.norm(pts[9, :2] - pts[0, :2]))
                wyn = float(pts[0, 1]) / max(hand_size, 1e-4)
                curl4 = raw_features(pts[None])[0, :4] if model.feat == "curl10a" else finger_curls((pts - pts[0])[None])[0]
                if a.capture_dir: log.append((t, pts))
                if phase == "SHAKE":
                    if shaker.count < need - 1: last_pump = None
                    elif last_pump is None: last_pump = RestingFist(hold_s=0.6, fallback_s=1e9); last_pump.start(t)      # Rock shown ON the last shake: fist comes down and stays
                    if last_pump is not None and last_pump.update(t, wyn, curl4):
                        phase = "THROW"; rnd.reset(); arm.reset(); gate.start(t); rest.start(t); throw_t0 = last_pump.t0; throw_frame0 = idx; rnd.t0 = throw_t0; rnd.force_rock(t); just = True; last_pump = None
                        round_idx["throw"] = round_idx["commit"] = len(round_buf)
                    elif shaker.update(t, float(pts[0, 1]), hand_size):          # last shake done -> start the throw
                        phase = "THROW"; rnd.reset(); arm.reset(); throw_frame0 = idx; throw_t0 = t
                        rnd.rock_allowed = False; gate.start(t); rest.start(t); last_pump = None; round_idx["throw"] = len(round_buf)     # Rock only after the final downstroke finishes
                        print(f"[{t:6.2f}s] {need} shakes done at frame {idx} -> THROW", flush=True)
                else:
                    if need: rnd.rock_allowed = gate.update(t, float(pts[0, 1]), hand_size)
                    resting = bool(need) and rnd.commit is None and rest.update(t, wyn, curl4)
                    just = rnd.update(t, curl4, wyn)
                    if resting and rnd.commit is None and t - throw_t0 >= MIN_COMMIT_MS / 1000: rnd.force_rock(t); just = True
                if just:
                        c = rnd.commit; frame_no = idx - throw_frame0; round_idx["commit"] = len(round_buf)
                        print(f"[{t:6.2f}s] COMMIT {c['label']:8s} conf={c['conf']:.2f} at frame {idx} "
                              f"(throw+{frame_no} frames, {c['ms']:.0f} ms) -> robot {BEATS[c['label']]}" + ("  [resting fist]" if c.get("rule") else ""), flush=True)
            else:
                lost_since = lost_since or t
                if t - lost_since > HAND_LOST_RESET_S and (rnd.t0 is not None or shaker.count):
                    save_round(); rnd.reset(); arm.reset(); shaker.reset(); phase = "SHAKE" if need else "THROW"
            if rnd.commit and not a.video and t - rnd.committed_at > RESET_AFTER_COMMIT_S:
                save_round(); rnd.reset(); arm.reset(); shaker.reset(); phase = "SHAKE" if need else "THROW"

            if phase == "THROW":                                          # speculative arm: tentative target, confirmed at commit
                if rnd.commit: arm.update(t, BEATS[rnd.commit["label"]], False)
                elif rnd.spec_class is not None: arm.update(t, BEATS[LABELS[rnd.spec_class]], True)
                else: arm.update(t, None, True)

            if not a.headless or a.save or just:
                if just:                                                       # grab the frame for the on-screen capture panel
                    c = rnd.commit
                    last_cap = dict(thumb=cv2.resize(small, (int((STRIP_H - 36) * small.shape[1] / small.shape[0]), STRIP_H - 36)),
                                    label=c["label"], conf=c["conf"], frame=idx, frames_since=idx - throw_frame0, ms=c["ms"], robot=BEATS[c["label"]])
                out = draw(small, rnd, hand_ok, fps_est, shaker.count, phase, need, last_cap, arm)
                if just:                                                       # capture the exact frame of the prediction
                    c = rnd.commit; cap_dir.mkdir(exist_ok=True)
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    img = cap_dir / f"{stamp}_frame{idx}_{c['label']}.png"
                    cv2.putText(out, f"frame {idx}  t={t:.3f}s", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    cv2.imwrite(str(img), out)
                    HEADER = ("time,source,commit_frame,throw_start_frame,frames_since_throw,time_s,label,confidence,ms_since_throw,"
                              "ms_since_motion_onset,robot_reply,spec_start_ms,arm_corrections,arm_ready_est_ms,image\n")
                    csv_path = cap_dir / "commits.csv"
                    if csv_path.exists() and csv_path.read_text().split("\n", 1)[0] + "\n" != HEADER:
                        csv_path.rename(cap_dir / f"commits_old_{stamp}.csv")       # older column layout: keep, don't mix
                    new = not csv_path.exists()
                    ready = c["ms"] + arm.ready_in_ms(BEATS[c["label"]])
                    with open(csv_path, "a") as f:
                        if new: f.write(HEADER)
                        f.write(f"{stamp},{a.video or 'camera'},{idx},{throw_frame0},{idx - throw_frame0},{t:.3f},{c['label']},{c['conf']:.3f},"
                                f"{c['ms']:.0f},{'' if c['ms_since_onset'] is None else round(c['ms_since_onset'])},{BEATS[c['label']]},"
                                f"{'' if rnd.spec_start_ms is None else round(rnd.spec_start_ms)},{arm.retargets},{ready:.0f},{img.name}\n")
                    print(f"          saved {img}", flush=True)
                if a.save:
                    if writer is None: writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), file_fps, (out.shape[1], out.shape[0]))
                    writer.write(out)
                if not a.headless:
                    cv2.imshow("Rock Paper Scissors - early prediction", out)
                    k = cv2.waitKey(1) & 0xFF
                    if k == ord("q"): break
                    if k == ord(" "): save_round(); rnd.reset(); arm.reset(); shaker.reset(); phase = "SHAKE" if need else "THROW"
            idx += 1
    save_round()                                                    # flush the last round on exit / end of video
    if log: np.savez_compressed(cap_dir / f"session_{time.strftime('%Y%m%d_%H%M%S')}.npz", t=[q[0] for q in log], lm=np.array([q[1] for q in log]))
    if a.video: print("clip result:", rnd.commit["label"] if rnd.commit else "NO COMMIT",
                       f"(commit {rnd.commit['ms']:.0f} ms)" if rnd.commit else "")
    cap.release(); writer and writer.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
