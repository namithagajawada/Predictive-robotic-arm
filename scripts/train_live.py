"""Train/evaluate on the REAL webcam rounds in data/live/ (the deployment domain). 5-fold CV, each fold holds out whole rounds.
Compares feature sets and whether adding the phone clips helps. Test = original (un-augmented) held-out live rounds only.
Metric: commit accuracy with the demo's rule (conf>=0.8 for 3 ticks, >=150 ms; Rock needs 0.9 and >=500 ms), plus plain
argmax accuracy at the end of the throw."""
import sys, glob, json, os, argparse
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from hand_features import fill_gaps, load_clip
from rich_features import raw_features, to_grid, derive
from sklearn.model_selection import StratifiedKFold
import tensorflow as tf

BASE = Path(__file__).resolve().parent.parent
LABELS = ["ROCK", "PAPER", "SCISSORS"]; T = 180; FPS = 60


def load_live():
    R = []
    for p in sorted(glob.glob(str(BASE / "data" / "live" / "*.npz"))):
        d = np.load(p, allow_pickle=True); lm = fill_gaps(d["lm"]); t = d["t"]; ti, ci = int(d["throw_idx"]), int(d["commit_idx"])
        e = min(len(t), ci + 25); s = max(0, ti - 1)
        R.append(dict(name=Path(p).stem, y=LABELS.index(str(d["label"])), t=t[s:e], raw=raw_features(lm[s:e]), lm=lm[s:e], pred=str(d["predicted"])))
    return R


def load_phone():
    R = []
    for p in sorted(glob.glob(str(BASE / "data" / "real" / "*.npz"))):
        c = load_clip(p); R.append(dict(name=c["name"], y=LABELS.index(c["label"]), t=np.arange(len(c["lm"])) / c["fps"], raw=raw_features(c["lm"])))
    return R


def make(rounds, n_aug, rng, curl_only):
    X, y, L = [], [], []
    for r in rounds:
        variants = [(1.0, 0.0, None)] + [(float(np.exp(rng.uniform(np.log(0.7), np.log(1.5)))), rng.uniform(0, 0.3),
                                         rng.random(len(r["t"])) < rng.uniform(0.7, 1.0)) for _ in range(n_aug)]
        for sp, dl, keep in variants:
            if keep is not None: keep[0] = True; keep[-1] = True
            g = to_grid(r["t"], r["raw"], sp, dl, T, keep)
            if keep is not None: g[:, :21] += rng.normal(0, 0.01, g[:, :21].shape)
            f = derive(g, curl_only); n = len(f); pad = np.vstack([f, np.repeat(f[-1:], T - n, 0)])
            X.append(pad); y.append(r["y"]); L.append(n)
    return np.array(X), np.array(y), np.array(L)


def fit(X, y, L, epochs, seed):
    tf.keras.utils.set_random_seed(seed)
    m = tf.keras.Sequential([tf.keras.layers.Input((T, X.shape[2])), tf.keras.layers.GRU(64, return_sequences=True),
                             tf.keras.layers.Dropout(0.3), tf.keras.layers.Dense(3, activation="softmax")])
    m.compile("adam", "sparse_categorical_crossentropy", weighted_metrics=["accuracy"])
    w = (np.arange(T)[None] < L[:, None]).astype(np.float32); cw = {c: len(y) / (3 * max((y == c).sum(), 1)) for c in range(3)}
    m.fit(X, y[:, None].repeat(T, 1), sample_weight=w * np.array([cw[c] for c in y], np.float32)[:, None], epochs=epochs, batch_size=32, verbose=0)
    return m


def commit(p, thr=0.8, hold=3, min_ms=150):
    for t in range(len(p) - hold + 1):
        w = p[t:t + hold]; a = w.argmax(1); c = int(a[0]); ms = 1000 * t / FPS
        if (a == c).all() and ms >= min_ms:
            if c == 0 and not ((w[:, 0] >= 0.9).all() and ms >= 500): continue
            if c != 0 and not (w[:, c] >= thr).all(): continue
            return c, ms
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--n-aug", type=int, default=30)
    ap.add_argument("--configs", nargs="+", default=["curl10_live", "rich27_live", "rich27_live+phone"]); a = ap.parse_args()
    live = load_live(); phone = load_phone(); y = np.array([r["y"] for r in live])
    print(f"{len(live)} live rounds: {np.bincount(y)} | demo's old model was right on {sum(LABELS[r['y']] == r['pred'] for r in live)}/{len(live)}", flush=True)
    res = {}
    for cfg in a.configs:
        curl_only = cfg.startswith("curl10"); use_phone = "phone" in cfg
        rng = np.random.default_rng(0); correct_commit = no_commit = correct_end = 0; conf = np.zeros((3, 3), int); times = []
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(live)), y)):
            Xs, ys, Ls = make([live[i] for i in tr], a.n_aug, rng, curl_only)
            if use_phone:
                Xp, yp, Lp = make(phone, 6, rng, curl_only); Xs, ys, Ls = np.concatenate([Xs, Xp]), np.concatenate([ys, yp]), np.concatenate([Ls, Lp])
            m = fit(Xs, ys, Ls, a.epochs, k)
            Xt, yt, Lt = make([live[i] for i in te], 0, rng, curl_only); P = m.predict(Xt, verbose=0)
            for p, l, yy in zip(P, Lt, yt):
                c = commit(p[:l]); fin = int(p[l - 1].argmax()); correct_end += fin == yy
                if c is None: no_commit += 1
                else: conf[yy, c[0]] += 1; correct_commit += c[0] == yy; times.append(c[1])
        n = len(live)
        res[cfg] = dict(commit_acc=correct_commit / n, no_commit=no_commit, end_argmax_acc=correct_end / n, confusion=conf.tolist(), med_commit_ms=float(np.median(times)) if times else None)
        print(f"\n{cfg}: commit-correct {correct_commit}/{n} ({correct_commit/n*100:.0f}%), no commit {no_commit}, end-argmax {correct_end}/{n}, median commit {np.median(times):.0f} ms")
        print("  confusion rows=true (ROCK,PAPER,SCISSORS) cols=predicted:\n", conf, flush=True)
    (BASE / "results" / "live_cv.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
