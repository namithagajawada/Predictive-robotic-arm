"""Shared helpers: load clips, fill gaps, normalise, finger-curl signal."""
from pathlib import Path
import numpy as np

REAL = Path(__file__).resolve().parent.parent / "data" / "real"
# (mcp, tip) landmark indices for index, middle, ring, pinky
FINGERS = [(5, 8), (9, 12), (13, 16), (17, 20)]


def load_clip(path):
    d = np.load(path, allow_pickle=False)
    return dict(lm=fill_gaps(d["lm"]), detected=d["detected"], fps=float(d["fps"]),
                label=str(d["label"]), hand=d["handed"], name=Path(path).stem)


def fill_gaps(lm):
    """Linear-interpolate frames where no hand was detected."""
    lm = lm.copy()
    t = np.arange(len(lm))
    ok = ~np.isnan(lm[:, 0, 0])
    if ok.all() or not ok.any():
        return lm
    flat = lm.reshape(len(lm), -1)
    for j in range(flat.shape[1]):
        flat[:, j] = np.interp(t, t[ok], flat[ok, j])
    return flat.reshape(lm.shape)


def normalise(lm):
    """Wrist-centred, scaled by wrist->middle-MCP length. (T,21,3)->(T,21,3)"""
    c = lm - lm[:, :1]
    s = np.linalg.norm(c[:, 9, :2], axis=1)[:, None, None] + 1e-6
    return c / s


def curl(lm):
    """Mean finger curl per frame in [~0 open, ~1 closed]. Uses tip/MCP distance to wrist."""
    c = lm - lm[:, :1]
    vals = []
    for mcp, tip in FINGERS:
        ratio = np.linalg.norm(c[:, tip, :2], axis=1) / (np.linalg.norm(c[:, mcp, :2], axis=1) + 1e-6)
        vals.append(ratio)
    r = np.mean(vals, axis=0)          # ~2 open ... ~0.8 closed
    return np.clip((2.0 - r) / 1.2, 0, 1)


def finger_curls(lm):
    c = lm - lm[:, :1]
    out = []
    for mcp, tip in FINGERS:
        r = np.linalg.norm(c[:, tip, :2], axis=1) / (np.linalg.norm(c[:, mcp, :2], axis=1) + 1e-6)
        out.append(np.clip((2.0 - r) / 1.2, 0, 1))
    return np.stack(out, 1)  # (T,4) index, middle, ring, pinky
