"""Option 1: landmark-level synthetic data from the real clips.

Per source clip it makes the original (variant 0) plus N augmented sequences using
time-stretch (gesture speed), random start delay, in-plane/3D rotation, hand scale,
finger-length variation, jitter and mirroring (left/right hand).
Everything is resampled to a common 60 fps grid, length T_MAX, padded by holding the last frame.
A 30 fps copy of any sequence = every 2nd frame (see downsample_30fps).

Output data/augmented/augmented_sequences.npz:
  X (N,T_MAX,63) normalised wrist-centred landmarks | length (N,) | y (N,) 0=ROCK 1=PAPER 2=SCISSORS
  group (N,) source clip name  <- split train/test by this, NEVER by row
  is_aug (N,) | speed (N,) | onset_s, complete_s (N,) gesture start/end time (NaN for Rock)
"""
import sys, glob, argparse
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from hand_features import REAL, load_clip, normalise, curl

OUT = REAL.parent / "augmented"; OUT.mkdir(exist_ok=True)
LABELS = ["ROCK", "PAPER", "SCISSORS"]
FPS, T_MAX = 60, 240  # 4 s


def gesture_times(c, fps):
    """onset = curl first moves >0.15 from its start value; complete = last time it moves >0.1 from the end value."""
    k = curl(c)
    s, e = np.median(k[:5]), np.median(k[-8:])
    if abs(e - s) < 0.25:           # Rock: held fist, no clear transition
        return np.nan, np.nan
    on = np.argmax(np.abs(k - s) > 0.15)
    off = len(k) - 1 - np.argmax(np.abs(k[::-1] - e) > 0.1)
    return on / fps, max(off, on) / fps


def resample(lm, fps_in, speed, delay_s):
    """New sequence at FPS: new_t = (t_old / speed) + delay. speed>1 = faster gesture."""
    t_old = np.arange(len(lm)) / fps_in
    n = int(min(T_MAX, np.ceil((t_old[-1] / speed + delay_s) * FPS) + 1))
    t_new = np.arange(n) / FPS
    src = np.clip((t_new - delay_s) * speed, 0, t_old[-1])
    flat = lm.reshape(len(lm), -1)
    out = np.stack([np.interp(src, t_old, flat[:, j]) for j in range(flat.shape[1])], 1)
    return out.reshape(n, 21, 3)


def rot_matrix(rng, max_z, max_xy):
    a, b, g = np.deg2rad([rng.uniform(-max_z, max_z), rng.uniform(-max_xy, max_xy), rng.uniform(-max_xy, max_xy)])
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(g), -np.sin(g)], [0, np.sin(g), np.cos(g)]])
    return Rz @ Ry @ Rx


def finger_scale(x, rng, spread=0.12):
    """Vary finger-bone lengths: scale each finger's joints (from its MCP) by 1+-spread."""
    x = x.copy()
    for mcp, idx in [(5, [6, 7, 8]), (9, [10, 11, 12]), (13, [14, 15, 16]), (17, [18, 19, 20]), (1, [2, 3, 4])]:
        f = 1 + rng.uniform(-spread, spread)
        x[:, idx] = x[:, [mcp]] + (x[:, idx] - x[:, [mcp]]) * f
    return x


def wrist_height(seq):
    """Wrist image-y in hand-size units (larger = lower in the frame). Kept so models can see the shake/throw motion."""
    return seq[:, 0, 1] / (np.linalg.norm(seq[:, 9, :2] - seq[:, 0, :2], axis=1) + 1e-6)


def augment(lm, fps_in, rng):
    speed = float(np.exp(rng.uniform(np.log(0.6), np.log(1.8))))
    delay = rng.uniform(0, 0.6)
    if rng.random() < 0.5:           # mirror => left/right hand
        lm = lm.copy(); lm[..., 0] = 1 - lm[..., 0]
    seq = resample(lm, fps_in, speed, delay)
    wy = wrist_height(seq)
    x = normalise(seq)
    x = finger_scale(x, rng)
    x = x @ rot_matrix(rng, 30, 12).T
    x *= rng.uniform(0.9, 1.1)
    x += rng.normal(0, 0.012, x.shape)              # landmark jitter
    return x.astype(np.float32), speed, delay, wy.astype(np.float32)


def pack(rows):
    N = len(rows)
    X = np.zeros((N, T_MAX, 63), np.float32); L = np.zeros(N, np.int32); WY = np.zeros((N, T_MAX), np.float32)
    for i, r in enumerate(rows):
        n = len(r["x"]); X[i, :n] = r["x"].reshape(n, 63); X[i, n:] = X[i, n - 1]; L[i] = n
        WY[i, :n] = r["wy"]; WY[i, n:] = r["wy"][-1]
    return dict(X=X, wy=WY, length=L, y=np.array([r["y"] for r in rows], np.int32),
                group=np.array([r["g"] for r in rows]), is_aug=np.array([r["aug"] for r in rows]),
                speed=np.array([r["speed"] for r in rows], np.float32),
                onset_s=np.array([r["on"] for r in rows], np.float32),
                complete_s=np.array([r["off"] for r in rows], np.float32))


def downsample_30fps(X, length):
    """Every 2nd frame of the 60 fps grid -> (N,T_MAX//2,63), length//2."""
    return X[:, ::2], (length + 1) // 2


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("-n", type=int, default=40); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    rows = []
    for p in sorted(glob.glob(str(REAL / "*.npz"))):
        c = load_clip(p); y = LABELS.index(c["label"])
        on, off = gesture_times(c["lm"], c["fps"])
        s0 = resample(c["lm"], c["fps"], 1.0, 0.0)
        rows.append(dict(x=normalise(s0), wy=wrist_height(s0), y=y, g=c["name"], aug=False, speed=1.0, on=on, off=off))
        for _ in range(a.n):
            x, sp, d, wy = augment(c["lm"], c["fps"], rng)
            rows.append(dict(x=x, wy=wy, y=y, g=c["name"], aug=True, speed=sp,
                             on=on / sp + d if not np.isnan(on) else np.nan, off=off / sp + d if not np.isnan(off) else np.nan))
    np.savez_compressed(OUT / "augmented_sequences.npz", **pack(rows))
    y = np.array([r["y"] for r in rows])
    print(f"{len(rows)} sequences from {len(set(r['g'] for r in rows))} clips; per class:", {LABELS[i]: int((y == i).sum()) for i in range(3)})


if __name__ == "__main__":
    main()
