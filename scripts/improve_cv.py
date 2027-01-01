"""Accuracy experiments on the webcam rounds: many seeds in parallel, the live stream evaluated exactly as the demo sees it.
Differences from train_live_rot.py:
  * training rounds end at a fixed time (1.1 s after the throw), not at the older model's commit_idx (config win=old keeps the old cut);
    held-out rounds are always the full 3 s stream;
  * label check: rounds listed in data/live_label_fixes.json are relabelled;
  * 'wait' targets: before the gesture is physically visible (fingers half open / fist landed) the target is 1/3,1/3,1/3, so the
    network learns to stay undecided instead of guessing from the fist.
Saves out-of-fold probabilities to results/improve/<config>.npz; score them with scripts/improve_score.py.
  .venv/bin/python scripts/improve_cv.py --configs old:hard:curl10a full:wait:curl10a --seeds 5 [--session]"""
import sys, os, json, argparse
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, glob
from hand_features import fill_gaps
from rich_features import raw_features, to_grid, derive
from live_rule_sweep import arrival_tick

BASE = Path(__file__).resolve().parent.parent
LABELS = ["ROCK", "PAPER", "SCISSORS"]; T = 180; FPS = 60; FALLBACK = 120
FIX = BASE / "data" / "live_label_fixes.json"


def visible_time(y, t, raw):
    """Seconds after t[0] when the final gesture becomes visible. Offline only (uses the future): used for targets, never as input."""
    if y == 0:
        a = arrival_tick(to_grid(t, raw, 1.0, 0.0, T)[:, 21]); return (a if a is not None else FALLBACK) / FPS
    c = raw[:, :2].mean(1); s = t - t[0]; ok = np.where((s > 0.25) & (s < 1.5))[0]; k = ok[c[ok] < np.quantile(c[ok], 0.1) + 0.1]
    # last moment index+middle were still more than half closed, before the hand first stays open for 3 frames
    k = next((i for i in k if (c[i:i + 3] < 0.4).all()), k[0]); closed = np.where(c[:k] > 0.5)[0]
    return float(s[closed[-1] + 1]) if len(closed) else 0.0


def load(fix=True):
    fixes = json.loads(FIX.read_text()) if fix and FIX.exists() else {}; R = []
    for p in sorted(glob.glob(str(BASE / "data" / "live" / "*.npz"))):
        d = np.load(p); lm = fill_gaps(d["lm"]); t = d["t"]; s = max(0, int(d["throw_idx"]) - 1); n = Path(p).stem
        y = LABELS.index(fixes.get(n, str(d["label"]))); raw = raw_features(lm[s:])
        R.append(dict(name=n, y=y, t=t[s:], lm=lm[s:], raw=raw, cut=min(len(t) - s, int(d["commit_idx"]) + 25 - s), vis=visible_time(y, t[s:], raw)))
        r = R[-1]; r["end"] = int(np.searchsorted(r["t"], r["t"][0] + max(1.1, r["vis"] + 0.35)))      # players close the hand again ~1.2-2 s after the throw: stop before that
    return R


def feats(g, kind):
    f = derive(g, True)
    if kind == "curl17": f = np.hstack([f, g[:, 4:8], g[:, 16:19]]).astype(np.float32)      # + 3D curls + fingertip spreads
    if kind == "curl14": f = np.hstack([f, g[:, 4:8]]).astype(np.float32)
    if kind == "rich27": f = derive(g, False)
    return f


def build(rounds, n_aug, rng, win, target, kind, T=126):
    from train_live_rot import rotate, draw_rot
    X, Y, W = [], [], []
    for r in rounds:
        e = r["cut"] if win == "old" else r["end"]; t, lm, raw0 = r["t"][:e], r["lm"][:e], r["raw"][:e]
        for v in range(n_aug + 1):
            sp, dl = (1.0, 0.0) if v == 0 else (float(np.exp(rng.uniform(np.log(0.7), np.log(1.5)))), rng.uniform(0, 0.3))
            keep = None if v == 0 else rng.random(e) < rng.uniform(0.7, 1.0)
            if keep is not None: keep[0] = keep[-1] = True
            raw = raw_features(rotate(lm, draw_rot(rng))) if v and rng.random() < 0.8 else raw0
            g = to_grid(t, raw, sp, dl, T, keep)
            if v: g[:, :21] += rng.normal(0, 0.01, g[:, :21].shape)
            n = len(g); f = feats(g, kind); X.append(np.vstack([f, np.repeat(f[-1:], T - n, 0)]))
            q = np.zeros((T, 3), np.float32); q[:, r["y"]] = 1; w = (np.arange(T) < n).astype(np.float32)
            if target == "wait":
                on = (r["vis"] / sp + dl) * FPS; q[:int(max(0, np.ceil(on)))] = 1 / 3; w[int(on) + 36:] *= 0.2
            Y.append(q); W.append(w)
    return np.array(X), np.array(Y), np.array(W)


def train(rounds, cfg, seed, n_aug=30, epochs=25, units=64):
    import tensorflow as tf
    win, target, kind = cfg.split(":")[:3]
    rng = np.random.default_rng(seed); X, Y, W = build(rounds, n_aug, rng, win, target, kind)
    tf.keras.utils.set_random_seed(seed)
    m = tf.keras.Sequential([tf.keras.layers.Input((None, X.shape[2])), tf.keras.layers.GRU(units, return_sequences=True),
                             tf.keras.layers.Dropout(0.3), tf.keras.layers.Dense(3, activation="softmax")])
    m.compile("adam", "categorical_crossentropy")
    c = np.array([r["y"] for r in rounds]).repeat(n_aug + 1); cw = len(c) / (3 * np.bincount(c, minlength=3))
    m.fit(X, Y, sample_weight=W * cw[c][:, None].astype(np.float32), epochs=epochs, batch_size=32, verbose=0)
    return m


def job(a):
    cfg, seed, fold, tr, te = a
    import tensorflow as tf
    try: tf.config.threading.set_intra_op_parallelism_threads(1); tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError: pass
    from train_live_rot import rotate, draw_rot
    R = load(); m = train([R[i] for i in tr], cfg, 100 * seed + fold); kind = cfg.split(":")[2]; out = []
    rng = np.random.default_rng(1000 + 10 * seed + fold)
    for rot in (0, 1):
        F, A = [], []
        for i in te:
            r = R[i]; raw = raw_features(rotate(r["lm"], draw_rot(rng))) if rot else r["raw"]
            g = to_grid(r["t"], raw, 1.0, 0.0, T); g = np.vstack([g, np.repeat(g[-1:], T - len(g), 0)]); F.append(feats(g, kind)); A.append(arrival_tick(g[:, 21]))
        P = m.predict(np.array(F), verbose=0)
        out += [(seed, i, rot, -1 if a is None else a, p) for i, a, p in zip(te, A, P)]
    return cfg, out


def main():
    import multiprocessing as mp
    from sklearn.model_selection import StratifiedKFold
    ap = argparse.ArgumentParser(); ap.add_argument("--configs", nargs="+"); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--session", action="store_true", help="train on one recording session, test on the other"); ap.add_argument("--seed0", type=int, default=0, help="first seed; existing results for other seeds are kept"); ap.add_argument("--procs", type=int, default=9); a = ap.parse_args()
    R = load(); y = np.array([r["y"] for r in R]); jobs = []
    late = np.array([r["name"].split("_")[2][:2] == "08" for r in R])
    for cfg in a.configs:
        for s in range(a.seed0, a.seed0 + a.seeds):
            sp = [(np.where(late)[0], np.where(~late)[0]), (np.where(~late)[0], np.where(late)[0])] if a.session else StratifiedKFold(5, shuffle=True, random_state=s).split(y, y)
            jobs += [(cfg, s, k, tr, te) for k, (tr, te) in enumerate(sp)]
    out = {c: [] for c in a.configs}; d = BASE / "results" / "improve"; d.mkdir(exist_ok=True)
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for n, (c, o) in enumerate(pool.imap_unordered(job, jobs)): out[c] += o; print(f"{n+1}/{len(jobs)}", end=" ", flush=True)
    for c, o in out.items():
        f = d / ((("session_" if a.session else "cv_") + c.replace(":", "-")) + ".npz"); new = {q[0] for q in o}
        if a.seed0 and f.exists():
            z = np.load(f); o += [q for q in zip(z["seed"], z["idx"], z["rot"], z["arr"], z["P"]) if q[0] not in new]
        np.savez_compressed(f, seed=[q[0] for q in o], idx=[q[1] for q in o], rot=[q[2] for q in o], arr=[q[3] for q in o], P=np.array([q[4] for q in o], np.float32))


if __name__ == "__main__": main()
