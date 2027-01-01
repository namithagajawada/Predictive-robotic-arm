"""Data-grounded "more human rounds": recombine the real webcam rounds into thousands of new ones.

Each synthetic round = FINGER trajectory of one real round (of the target class) + WRIST trajectory of another real round
(any class), with the finger-opening time re-aligned to the wrist's downstroke ARRIVAL by a random offset drawn from what we measured
(Paper/Scissors fingers open between -450 ms and +330 ms around arrival). Plus: speed changes, noise, tracking glitches, and a
random camera frame rate (20-30 fps, jittered) that is re-interpolated to 60 Hz exactly like the live demo does.
Why: (1) more timing variety than 34 rounds contain, (2) the wrist motion can no longer 'give away' the class (shortcut learning from
recording-session style), so the model has to use the fingers. Nothing here invents hand shapes: fingers/wrist come from real recordings.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from rich_features import to_grid, derive

FPS, T = 60, 180


def arrival_tick(wy):
    start = wy[:3].mean(); top = start; rose = False
    for i, y in enumerate(wy):
        top = min(top, y)
        if start - top > 0.35: rose = True
        if rose and (y - top) >= 0.85 * (start - top): return i
    return None


def info(r):
    """r: dict(y, t, raw) from train_live.load_live -> 60 Hz curl/wy series + event ticks."""
    g = to_grid(r["t"], r["raw"], 1.0, 0.0, T); curl = g[:, :4]; wy = g[:, 21]
    mc = curl.mean(1); onset = next((i for i in range(3, len(mc)) if abs(mc[i] - mc[:3].mean()) > 0.15), None)
    return dict(y=r["y"], curl=curl, wy=wy, arr=arrival_tick(wy), onset=onset, n=len(g))


def _at(series, tt):                                       # series (n,k) sampled at 60 Hz, evaluate at times tt (s), hold ends
    idx = np.clip(tt * FPS, 0, len(series) - 1); i0 = np.floor(idx).astype(int); i1 = np.minimum(i0 + 1, len(series) - 1); f = (idx - i0)[:, None]
    return series[i0] * (1 - f) + series[i1] * f


def simulate(infos, rng, n_out):
    by_class = {c: [i for i in infos if i["y"] == c] for c in range(3)}
    wrist_ok = [i for i in infos if i["arr"] is not None]
    X, y, L = [], [], []
    tries = 0
    while len(X) < n_out and tries < n_out * 20:
        tries += 1
        c = int(rng.integers(0, 3))
        if not by_class[c]: continue
        Fi = by_class[c][rng.integers(len(by_class[c]))]
        pool = [i for i in wrist_ok if i["y"] == c] if rng.random() < 0.4 else wrist_ok
        if not pool: continue
        Wi = pool[rng.integers(len(pool))]
        sw = float(np.exp(rng.uniform(np.log(0.8), np.log(1.3))))                  # wrist speed
        n = int(min(T, Wi["n"] / sw)); tt = np.arange(n) / FPS
        wy = _at(Wi["wy"][:, None], tt * sw)[:, 0]; arrW = Wi["arr"] / sw / FPS
        if c != 0 and Fi["onset"] is not None:
            r = rng.uniform(-0.45, 0.33); d = arrW + r - Fi["onset"] / FPS            # shift finger series so onset lands at arrival + r
            if Fi["onset"] / FPS + d > (n / FPS) - 0.12 or Fi["onset"] / FPS + d < 0.03: continue
        else: d = 0.0
        sf = float(np.exp(rng.uniform(np.log(0.85), np.log(1.2))))                  # finger speed (opening duration)
        pivot = (Fi["onset"] / FPS if Fi["onset"] is not None else 0.0)
        curl = _at(Fi["curl"], pivot + (tt - (pivot + d)) * sf)       # output onset = pivot + d; sf stretches the opening speed
        curl = curl + rng.normal(0, 0.01, curl.shape)
        if rng.random() < 0.3:
            for _ in range(rng.integers(1, 3)):
                i = rng.integers(0, max(1, n - 4)); k = rng.integers(1, 4); curl[i:i + k, rng.integers(0, 4, rng.integers(1, 4))] += rng.uniform(-0.4, 0.2)
        curl = np.clip(curl, 0, 1)
        g = np.zeros((n, 22)); g[:, :4] = curl; g[:, 21] = wy + rng.normal(0, 0.01, n)
        if rng.random() < 0.8 and n > 20:                                           # emulate a 20-30 fps webcam with jitter, then back to the 60 Hz grid
            cam = rng.uniform(20, 30); tc = np.arange(0, tt[-1], 1 / cam) + rng.normal(0, 0.004, int(np.ceil(tt[-1] * cam)))
            tc = np.sort(np.clip(tc, 0, tt[-1])); tc[0] = 0; tc[-1] = tt[-1]; tc = np.unique(tc)
            if len(tc) > 4: g = to_grid(tc, np.stack([np.interp(tc, tt, g[:, j]) for j in range(22)], 1), 1.0, 0.0, T); n = len(g)
        f = derive(g, curl_only=True)
        X.append(np.vstack([f, np.repeat(f[-1:], T - len(f), 0)])); y.append(c); L.append(len(f))
    return np.array(X), np.array(y), np.array(L)
