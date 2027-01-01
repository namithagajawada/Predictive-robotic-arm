"""Per-frame hand features that survive a front-facing webcam, plus the 60 Hz resampling used by BOTH training and the demo.

raw_features(lm)  (T,21,3) MediaPipe image landmarks -> (T,22):
  0-3  2D finger curl (index..pinky)      4-7  3D finger curl (uses MediaPipe z)
  8-11 MCP bend angle  12-15 PIP bend angle (3D)     16-18 fingertip spreads (idx-mid, mid-ring, ring-pinky)
  19-20 thumb tip to index-MCP / pinky-MCP           21 wrist height (image y / hand size, larger = lower)
Everything is in hand-size units and x/z are corrected for the 16:9 frame, so a phone clip and a webcam feed are comparable.
derive(grid_raw) -> (T,27) causal features at 60 Hz: 21 posture + 4 curl velocities + wrist height vs its recent average + wrist speed.
"""
import numpy as np

ASPECT = 16 / 9
FPS = 60
FING = [(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
NF = 27


def _metric(lm):
    p = lm.astype(np.float64).copy(); p[..., 0] *= ASPECT; p[..., 2] *= ASPECT; return p


def _angle(a, b, c):
    """bend at b between a-b and b-c: 0 straight, 1 fully folded (maps cos -> [0,1])."""
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.clip((1 + cos) / 2, 0, 1)


def raw_features(lm):
    p = _metric(lm); w = p[:, 0]
    hs2 = np.linalg.norm(p[:, 9, :2] - w[:, :2], axis=1) + 1e-6
    out = np.zeros((len(p), 22))
    for i, (m, pi, d, tp) in enumerate(FING):
        r2 = np.linalg.norm(p[:, tp, :2] - w[:, :2], axis=1) / (np.linalg.norm(p[:, m, :2] - w[:, :2], axis=1) + 1e-6)
        r3 = np.linalg.norm(p[:, tp] - w, axis=1) / (np.linalg.norm(p[:, m] - w, axis=1) + 1e-6)
        out[:, i] = np.clip((2.0 - r2) / 1.2, 0, 1); out[:, 4 + i] = np.clip((2.0 - r3) / 1.2, 0, 1)
        out[:, 8 + i] = _angle(w, p[:, m], p[:, pi]); out[:, 12 + i] = _angle(p[:, m], p[:, pi], p[:, d])
    for j, (a, b) in enumerate([(8, 12), (12, 16), (16, 20)]):
        out[:, 16 + j] = np.linalg.norm(p[:, a, :2] - p[:, b, :2], axis=1) / hs2
    out[:, 19] = np.linalg.norm(p[:, 4] - p[:, 5], axis=1) / hs2; out[:, 20] = np.linalg.norm(p[:, 4] - p[:, 17], axis=1) / hs2
    out[:, 21] = lm[:, 0, 1] / (np.linalg.norm(lm[:, 9, :2] - lm[:, 0, :2], axis=1) + 1e-6)
    return out


def to_grid(t, raw, speed=1.0, delay=0.0, T=180, keep=None):
    """Linear-interpolate camera-frame features onto the 60 Hz grid. speed>1 = faster gesture; delay = idle seconds first;
    keep = optional boolean mask of camera frames to use (simulates dropped frames)."""
    if keep is not None: t, raw = t[keep], raw[keep]
    t = np.asarray(t, float); t0 = t[0]
    n = int(min(T, np.ceil(((t[-1] - t0) / speed + delay) * FPS) + 1))
    src = np.clip((np.arange(n) / FPS - delay) * speed + t0, t0, t[-1])
    return np.stack([np.interp(src, t, raw[:, j]) for j in range(raw.shape[1])], 1)


def derive(g, curl_only=False):
    """(T,22) grid -> causal feature matrix. curl_only=True gives the old 10-feature layout (4 curls, 4 vel, wrist y, wrist speed)."""
    wy = g[:, 21]; curl = g[:, :4]
    vel = np.vstack([np.zeros((1, 4)), np.diff(curl, axis=0)])
    ema = np.empty_like(wy); ema[0] = wy[0]
    for i in range(1, len(wy)): ema[i] = 0.95 * ema[i - 1] + 0.05 * wy[i]
    yrel = (wy - ema) / 2.0
    vy = np.clip(np.concatenate([[0], np.diff(wy)]) * FPS / 10.0, -3, 3)
    parts = [curl, vel, yrel[:, None], vy[:, None]] if curl_only else [g[:, :21], vel, yrel[:, None], vy[:, None]]
    return np.concatenate(parts, 1).astype(np.float32)
