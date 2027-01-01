"""Kinematic simulator of the real game situation: hand at the bottom of the 3rd shake -> fist rises -> comes DOWN ->
fingers open (Paper / Scissors) or stay closed (Rock). Works in the space the model actually sees: 4 finger curls + wrist height.

Parameters are measured from the 29 real clips (see comments). What the simulator does NOT contain, on purpose:
  * any pre-motion cue (the fingers do not 'warn' before opening) unless --cue > 0. If a model finds earlier signal here,
    it is only because of timing/context, never a cue we hid in the data.
  * real hand shapes/skin/camera effects -> that is what a Blender+MediaPipe render pass would add (Phase II).

Output data/simulated/sim_sequences.npz:
  curl (N,T,4)  wy (N,T) wrist height in hand-size units (image y, larger = lower)  length  y (0 ROCK,1 PAPER,2 SCISSORS)
  onset_s / complete_s (NaN for Rock)  down_start_s / bottom_s (the final downstroke)  group (= sim id)
"""
import argparse
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "data" / "simulated"; OUT.mkdir(exist_ok=True, parents=True)
FPS, T_MAX = 60, 240


def min_jerk(x):
    x = np.clip(x, 0, 1); return 10 * x**3 - 15 * x**4 + 6 * x**5


def simulate_one(rng, label, cue=0.0):
    """label 0 ROCK 1 PAPER 2 SCISSORS -> dict of arrays at 60 fps."""
    t = np.arange(T_MAX) / FPS
    # ---- wrist: bottom -> rise -> (pause at top) -> downstroke -> rest (all in hand-size units) ----
    A = rng.uniform(1.0, 3.0)                       # pump height (measured wrist range per clip: median 3.2, p10 0.7)
    t_rise = rng.uniform(0.18, 0.40); t_pause = rng.choice([0, rng.uniform(0, 0.25)]); t_down = rng.uniform(0.14, 0.34)
    t_wait = rng.uniform(0.0, 0.25)                 # delay before the rise starts
    t_up_start = t_wait; t_top = t_up_start + t_rise; t_down_start = t_top + t_pause; t_bottom = t_down_start + t_down
    y0 = rng.uniform(1.0, 5.0)
    wy = np.full(T_MAX, y0)
    wy -= A * min_jerk((t - t_up_start) / t_rise)                           # rise (y decreases)
    wy += A * min_jerk((t - t_down_start) / t_down)                         # fall
    wy += rng.normal(0, 0.01, T_MAX).cumsum() * 0.05 + rng.normal(0, 0.01, T_MAX)   # hand wobble + tracking noise
    vy = np.gradient(wy, 1 / FPS)

    # ---- finger curls ----
    start = np.clip(rng.normal([0.88, 0.9, 0.95, 0.95], 0.06), 0.6, 1.0)
    if label == 0: end = np.clip(rng.normal([0.92, 0.95, 0.99, 1.0], [0.03, 0.04, 0.02, 0.01]), 0.8, 1.0)
    elif label == 1: end = np.clip(rng.normal([0.19, 0.12, 0.15, 0.21], [0.08, 0.07, 0.09, 0.10]), 0.0, 0.5)
    else: end = np.clip(np.concatenate([rng.normal([0.20, 0.16], [0.18, 0.2], 2), rng.normal([0.93, 0.95], [0.08, 0.06], 2)]), 0.0, 1.0)
    curl = np.tile(start, (T_MAX, 1)).astype(np.float64)
    onset = complete = np.nan
    if label != 0:
        phi = rng.uniform(0.05, 1.05)                                          # where in the downstroke the fingers start opening
        t_on = t_down_start + phi * t_down
        dur = float(np.clip(rng.lognormal(np.log(0.15), 0.55), 0.045, 0.6))   # 10-90% opening time: median 149 ms, p10 47, p90 626
        for f in range(4):
            tf = t_on + rng.uniform(0, 0.04); df = dur * rng.uniform(0.8, 1.25) / 0.8   # 10-90% -> full min-jerk span
            curl[:, f] = start[f] + (end[f] - start[f]) * min_jerk((t - tf) / df)
            if cue > 0:                                                         # optional anticipatory loosening
                curl[:, f] -= cue * start[f] * np.exp(-((t - (tf - 0.12)) / 0.07) ** 2) * (t < tf + 0.05)
        moved = np.abs(curl.mean(1) - start.mean()) > 0.15
        onset = t[moved.argmax()] if moved.any() else np.nan
        done = np.abs(curl.mean(1) - end.mean()) > 0.05
        complete = t[len(t) - 1 - done[::-1].argmax()] if done.any() else np.nan
    # slow drift of fist tightness + motion-blur noise that grows with wrist speed + tracking glitches
    drift = np.zeros((T_MAX, 4)); e = np.zeros(4)
    for i in range(T_MAX):
        e = 0.98 * e + rng.normal(0, 0.006, 4); drift[i] = e
    curl += drift + rng.normal(0, 1, (T_MAX, 4)) * (0.006 + 0.0015 * np.abs(vy))[:, None]
    if rng.random() < 0.4:
        for _ in range(rng.integers(1, 3)):
            i = rng.integers(0, T_MAX - 4); k = rng.integers(1, 5)
            curl[i:i + k, rng.integers(0, 4, rng.integers(1, 4))] += rng.uniform(-0.5, 0.2)
    curl = np.clip(curl, 0, 1)
    n = int(min(T_MAX, np.ceil((t_bottom + rng.uniform(0.5, 1.4)) * FPS)))
    return dict(curl=curl, wy=wy, n=n, onset=onset, complete=complete, down_start=t_down_start, bottom=t_bottom)


def generate(n_per_class, seed=0, cue=0.0):
    rng = np.random.default_rng(seed)
    rows = [(c, simulate_one(rng, c, cue)) for c in range(3) for _ in range(n_per_class)]
    N = len(rows)
    d = dict(curl=np.zeros((N, T_MAX, 4), np.float32), wy=np.zeros((N, T_MAX), np.float32), length=np.zeros(N, np.int32), y=np.zeros(N, np.int32),
             onset_s=np.zeros(N, np.float32), complete_s=np.zeros(N, np.float32), down_start_s=np.zeros(N, np.float32), bottom_s=np.zeros(N, np.float32),
             group=np.array([f"sim{seed}_{i}" for i in range(N)]))
    for i, (c, r) in enumerate(rows):
        n = r["n"]; d["curl"][i] = r["curl"]; d["wy"][i] = r["wy"]
        d["curl"][i, n:] = d["curl"][i, n - 1]; d["wy"][i, n:] = d["wy"][i, n - 1]
        d["length"][i] = n; d["y"][i] = c; d["onset_s"][i] = r["onset"]; d["complete_s"][i] = r["complete"]
        d["down_start_s"][i] = r["down_start"]; d["bottom_s"][i] = r["bottom"]
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("-n", type=int, default=600, help="sequences per class"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cue", type=float, default=0.0, help="optional anticipatory loosening before opening (default 0 = none)")
    ap.add_argument("--out", default="sim_sequences.npz"); a = ap.parse_args()
    d = generate(a.n, a.seed, a.cue); np.savez_compressed(OUT / a.out, **d)
    ok = ~np.isnan(d["onset_s"]); print(f"{len(d['y'])} sequences -> {OUT / a.out}; cue={a.cue}")
    print("opening onset (s) median", np.nanmedian(d["onset_s"]).round(2), "| complete-onset (ms) median", (1000 * np.nanmedian(d["complete_s"][ok] - d["onset_s"][ok])).round(0))
