"""Train + evaluate baseline (logistic regression) and causal GRU on real+augmented landmark sequences.

Protocol: 5-fold StratifiedGroupKFold by SOURCE CLIP. Train on original+augmented sequences of the training clips;
test ONLY on the original (un-augmented) real sequences of the held-out clips. Run at 60 fps and at simulated 30 fps
(every 2nd frame of the same sequences). Writes results/*.json|csv and figures/*.png.
"""
import sys, json, argparse, os
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from hand_features import finger_curls

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "results"; RES.mkdir(exist_ok=True)
LABELS = ["ROCK", "PAPER", "SCISSORS"]
FRACS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TIMES_MS = [100, 200, 300, 400, 500, 750, 1000]


def load(fps):
    d = np.load(BASE / "data" / "augmented" / "augmented_sequences.npz")
    X, L = d["X"], d["length"]
    if fps == 30:
        X, L = X[:, ::2], (L + 1) // 2
    return X, L, d["y"], d["group"], d["is_aug"]


def features(X):
    """(N,T,63) -> (N,T,71): normalised coords + 4 finger curls + 4 curl velocities."""
    N, T, _ = X.shape
    out = np.zeros((N, T, 71), np.float32)
    for i in range(N):
        lm = X[i].reshape(T, 21, 3)
        # curl() expects wrist-centred; X already wrist-centred so wrist=0
        c = finger_curls(lm)
        v = np.vstack([np.zeros((1, 4)), np.diff(c, axis=0)])
        out[i] = np.concatenate([X[i], c, v], 1)
    return out


def baseline_feats(F, idx_last):
    """Prefix features for sklearn: last-frame coords+curl, curl change from first frame, curl mean."""
    rows = []
    c0 = F.shape[2] - 8                      # curl columns = last 8 features (4 curls + 4 velocities)
    for f, t in zip(F, idx_last):
        rows.append(np.concatenate([f[t], f[t, c0:c0 + 4] - f[0, c0:c0 + 4], f[:t + 1, c0:c0 + 4].mean(0)]))
    return np.array(rows)


def build_gru(T, nf):
    import tensorflow as tf
    from tensorflow.keras import layers, models
    m = models.Sequential([layers.Input((T, nf)), layers.GRU(64, return_sequences=True),
                           layers.Dropout(0.3), layers.Dense(3, activation="softmax")])
    m.compile("adam", "sparse_categorical_crossentropy", weighted_metrics=["accuracy"])
    return m


def mask_weights(L, T, y):
    w = (np.arange(T)[None] < L[:, None]).astype(np.float32)
    cw = {c: len(y) / (3 * (y == c).sum()) for c in range(3)}
    return w * np.array([cw[c] for c in y], np.float32)[:, None]


def idx_at_frac(L, p):  return np.maximum(np.ceil(L * p).astype(int) - 1, 0)
def idx_at_ms(L, ms, fps): return np.minimum(np.round(ms * fps / 1000).astype(int), L - 1)


def commit(prob, L, fps, thr=0.8, hold=3):
    """First frame where argmax is stable with conf>=thr for `hold` frames -> (pred, time_ms, frac); (None) if never."""
    out = []
    for p, l in zip(prob, L):
        c = None
        for t in range(l - hold + 1):
            w = p[t:t + hold]
            a = w.argmax(1)
            if (a == a[0]).all() and (w.max(1) >= thr).all():
                c = (int(a[0]), 1000 * t / fps, t / l); break
        out.append(c)
    return out


def run(fps, epochs, seed=0, feat="curl"):
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    import tensorflow as tf
    X, L, y, g, aug = load(fps); T = X.shape[1]
    F = features(X)
    if feat == "curl": F = F[:, :, 63:]     # orientation-invariant: finger curls + velocities only
    real = np.where(~aug)[0]
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(real, y[real], g[real]))
    acc = {m: {"frac": np.zeros((len(FRACS), 2)), "ms": np.zeros((len(TIMES_MS), 2))} for m in ("baseline", "gru")}
    commits = []
    rng = np.random.default_rng(seed)
    for k, (_, te_rel) in enumerate(folds):
        te = real[te_rel]; te_groups = set(g[te])
        tr = np.where(~np.isin(g, list(te_groups)))[0]
        tf.keras.utils.set_random_seed(seed + k)
        # --- GRU ---
        m = build_gru(T, F.shape[2])
        m.fit(F[tr], y[tr][:, None].repeat(T, 1), sample_weight=mask_weights(L[tr], T, y[tr]),
              epochs=epochs, batch_size=32, verbose=0)
        P = m.predict(F[te], verbose=0)
        # --- baseline: random prefixes of train sequences ---
        rows_i, rows_t = [], []
        for i in tr:
            for t in rng.integers(2, L[i], 8): rows_i.append(i); rows_t.append(t)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        clf.fit(baseline_feats(F[rows_i], rows_t), y[rows_i])
        def base_pred(idx): return clf.predict(baseline_feats(F[te], idx))
        for j, p in enumerate(FRACS):
            idx = idx_at_frac(L[te], p)
            acc["gru"]["frac"][j] += [(P[np.arange(len(te)), idx].argmax(1) == y[te]).sum(), len(te)]
            acc["baseline"]["frac"][j] += [(base_pred(idx) == y[te]).sum(), len(te)]
        for j, ms in enumerate(TIMES_MS):
            idx = idx_at_ms(L[te], ms, fps)
            acc["gru"]["ms"][j] += [(P[np.arange(len(te)), idx].argmax(1) == y[te]).sum(), len(te)]
            acc["baseline"]["ms"][j] += [(base_pred(idx) == y[te]).sum(), len(te)]
        for (c, i) in zip(commit(P, L[te], fps), te):
            commits.append(dict(clip=str(g[i]), y=int(y[i]), committed=c is not None,
                                correct=bool(c and c[0] == y[i]), ms=c[1] if c else None, frac=c[2] if c else None))
        print(f"  fold {k+1}/5 done ({len(te)} test clips)", flush=True)
    res = {m: {"frac": {str(p): float(a[0] / a[1]) for p, a in zip(FRACS, acc[m]["frac"])},
               "ms": {str(t): float(a[0] / a[1]) for t, a in zip(TIMES_MS, acc[m]["ms"])}} for m in acc}
    cm = [c for c in commits if c["committed"]]
    res["commit"] = dict(n=len(commits), committed=len(cm), correct=sum(c["correct"] for c in cm),
                         mean_ms=float(np.mean([c["ms"] for c in cm])) if cm else None,
                         mean_frac=float(np.mean([c["frac"] for c in cm])) if cm else None, detail=commits)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--feat", choices=["curl", "coords"], default="curl"); ap.add_argument("--fps", type=int, nargs="+", default=[60, 30])
    a = ap.parse_args()
    for fps in a.fps:
        print(f"== {fps} fps ==", flush=True)
        r = run(fps, a.epochs, feat=a.feat); (RES / f"cv_{fps}fps_{a.feat}.json").write_text(json.dumps(r, indent=1))
        for m in ("baseline", "gru"):
            print(m, "acc@frac", {k: round(v, 2) for k, v in r[m]["frac"].items()})
            print(m, "acc@ms  ", {k: round(v, 2) for k, v in r[m]["ms"].items()})
        c = r["commit"]; print("commit:", {k: c[k] for k in ("n", "committed", "correct", "mean_ms", "mean_frac")})
