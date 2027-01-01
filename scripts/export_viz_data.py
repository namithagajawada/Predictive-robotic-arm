"""Train the live-round model from scratch while recording a snapshot of its predictions after EVERY epoch, for the 3D viewer.
  .venv/bin/python scripts/export_viz_data.py        ->  web/viz_data.json   (then open  <server>/viz.html)
Held-out rounds (never trained on) show how the model's answer sharpens as training proceeds. Also exports simulated rounds."""
import sys, os, json, glob
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, tensorflow as tf
from hand_features import fill_gaps
from rich_features import raw_features, to_grid, derive
from train_live import load_live, make, BASE, LABELS, T
from simulate_gestures import generate
from sklearn.model_selection import StratifiedKFold

EPOCHS = 30; FPS = 60
r3 = lambda a, n=3: np.round(np.asarray(a, np.float64), n).tolist()

# ---- real rounds, whole round (shakes included) for the 3D hand; trimmed copy (throw start -> commit+25) for the model ----
live = load_live(); y = np.array([r["y"] for r in live]); files = sorted(glob.glob(str(BASE / "data" / "live" / "*.npz")))
rounds = []
for i, (p, r) in enumerate(zip(files, live)):
    d = np.load(p, allow_pickle=True); lm = fill_gaps(d["lm"]); t = d["t"] - d["t"][0]; ti, ci = int(d["throw_idx"]), int(d["commit_idx"])
    rounds.append(dict(id=f"live{i}", src="live", label=LABELS[r["y"]], predicted=str(d["predicted"]), t=r3(t, 3), lm=r3(lm.reshape(len(lm), 63)),
                       throw_t=float(t[ti]), commit_t=float(t[min(ci, len(t) - 1)]), grid_t0=float(t[max(0, ti - 1)]), heldout=False))
te_idx = next(iter(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(live)), y)))[1]; tr_idx = np.setdiff1d(np.arange(len(live)), te_idx)
for i in te_idx: rounds[i]["heldout"] = True

# ---- simulated rounds (curl space) drawn with a forward-kinematics hand in the viewer ----
S = generate(4, seed=11); sim_feats = []
for k in range(len(S["y"])):
    n = int(S["length"][k]); g = np.zeros((n, 22)); g[:, :4] = S["curl"][k, :n]; g[:, 21] = S["wy"][k, :n]
    sim_feats.append(derive(g, True))
    rounds.append(dict(id=f"sim{k}", src="sim", label=LABELS[int(S["y"][k])], predicted="", t=r3(np.arange(n) / FPS), curl=r3(S["curl"][k, :n]), wy=r3(S["wy"][k, :n]),
                       throw_t=0.0, commit_t=None, grid_t0=0.0, heldout=True))

rng = np.random.default_rng(0)
Xtr, ytr, Ltr = make([live[i] for i in tr_idx], 30, rng, True)
Xte, yte, Lte = make([live[i] for i in te_idx], 0, rng, True)
test_ids = [rounds[i]["id"] for i in te_idx] + [f"sim{k}" for k in range(len(sim_feats))]
Xsim = np.zeros((len(sim_feats), T, 10), np.float32); Lsim = np.array([min(len(f), T) for f in sim_feats])
for k, f in enumerate(sim_feats): Xsim[k, :Lsim[k]] = f[:T]; Xsim[k, Lsim[k]:] = f[min(len(f), T) - 1]
Xeval = np.concatenate([Xte, Xsim]); Leval = np.concatenate([Lte, Lsim]); yeval = np.concatenate([yte, [int(v) for v in S["y"]]])


def commit(p, thr=0.8, hold=3, min_ms=150):
    for t in range(len(p) - hold + 1):
        w = p[t:t + hold]; a = w.argmax(1)
        if (a == a[0]).all() and (w[:, a[0]] >= thr).all() and 1000 * t / FPS >= min_ms: return int(a[0]), 1000 * t / FPS
    return None


tf.keras.utils.set_random_seed(0)
m = tf.keras.Sequential([tf.keras.layers.Input((T, 10)), tf.keras.layers.GRU(64, return_sequences=True), tf.keras.layers.Dropout(0.3), tf.keras.layers.Dense(3, activation="softmax")])
m.compile("adam", "sparse_categorical_crossentropy", weighted_metrics=["accuracy"])
w = (np.arange(T)[None] < Ltr[:, None]).astype(np.float32); cw = {c: len(ytr) / (3 * max((ytr == c).sum(), 1)) for c in range(3)}
sw = w * np.array([cw[c] for c in ytr], np.float32)[:, None]
epochs = []


def snapshot(ep, loss, acc):
    P = m.predict(Xeval, verbose=0); probs = {}; cm = np.zeros((3, 3), int); commits = {}
    n_live = len(te_idx)
    for k, rid in enumerate(test_ids):
        p = P[k, :Leval[k]]; probs[rid] = r3(p, 3); c = commit(p); commits[rid] = None if c is None else [c[0], round(c[1])]
        if k < n_live and c is not None: cm[yeval[k], c[0]] += 1
    end_acc = float(np.mean([P[k, Leval[k] - 1].argmax() == yeval[k] for k in range(n_live)]))
    epochs.append(dict(epoch=ep, loss=loss, acc=acc, heldout_end_acc=end_acc, heldout_commit_acc=float(np.trace(cm) / n_live), confusion=cm.tolist(), probs=probs, commits=commits))
    print(f"  epoch {ep:2d} loss {loss:.3f} train-acc {acc:.2f} | held-out: final {end_acc:.2f} commit {np.trace(cm)}/{n_live}", flush=True)


snapshot(0, float("nan"), float("nan"))
class CB(tf.keras.callbacks.Callback):
    def on_epoch_end(self, ep, logs=None): snapshot(ep + 1, float(logs["loss"]), float(logs["accuracy"]))
m.fit(Xtr, ytr[:, None].repeat(T, 1), sample_weight=sw, epochs=EPOCHS, batch_size=32, verbose=0, callbacks=[CB()])
out = dict(labels=LABELS, rounds=rounds, epochs=epochs, n_train_rounds=int(len(tr_idx)), n_test_rounds=int(len(te_idx)), grid_hz=FPS)
f = BASE / "web" / "viz_data.json"; f.write_text(json.dumps(out, separators=(",", ":"))); print("wrote", f, round(f.stat().st_size / 1e6, 1), "MB")
