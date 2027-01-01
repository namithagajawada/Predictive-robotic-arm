"""Orientation robustness. Your own recordings show the model calls Rock/Scissors 'Paper' when the hand is held more upright:
Rock rounds it got right had the hand tilted ~48 deg from vertical, the ones it got wrong ~5-25 deg (curl looked weaker). The training rounds
simply never covered upright hands. Fix = 3D-rotate the real landmarks (roll/pitch/yaw about the wrist) before computing features, so the
model sees every gesture at many orientations, foreshortening included.
CV on all live rounds (grouped by round, 2 fold-seeds): baseline vs rotation augmentation, curl10a features and rich27 features.
Tested twice: on the original held-out rounds, and on the same rounds ROTATED (stress test for orientation)."""
import sys, os, json, argparse
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from train_live import load_live, fit, BASE, T
from rich_features import raw_features, to_grid, derive
from live_rule_sweep import decide, arrival_tick
from sklearn.model_selection import StratifiedKFold

A = 16 / 9


def rot_matrix(roll, pitch, yaw):
    r, p, y = np.deg2rad([roll, pitch, yaw])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    return Rz @ Rx @ Ry


def rotate(lm, R):
    """Rotate hand landmarks about the wrist in metric space (x,z scaled by the 16:9 aspect), return in MediaPipe normalised coords."""
    P = lm.astype(np.float64).copy(); P[..., 0] *= A; P[..., 2] *= A
    w = P[:, :1]; Q = (P - w) @ R.T + w; Q[..., 0] /= A; Q[..., 2] /= A
    return Q.astype(np.float32)


def draw_rot(rng): return rot_matrix(rng.uniform(-45, 45), rng.uniform(-30, 30), rng.uniform(-30, 30))


def make_rot(rounds, n_aug, rng, feat, rot_prob):
    X, y, L = [], [], []
    for r in rounds:
        for v in range(n_aug + 1):
            sp, dl = (1.0, 0.0) if v == 0 else (float(np.exp(rng.uniform(np.log(0.7), np.log(1.5)))), rng.uniform(0, 0.3))
            keep = None if v == 0 else rng.random(len(r["t"])) < rng.uniform(0.7, 1.0)
            if keep is not None: keep[0] = keep[-1] = True
            raw = raw_features(rotate(r["lm"], draw_rot(rng))) if (v > 0 and rng.random() < rot_prob) else r["raw"]
            g = to_grid(r["t"], raw, sp, dl, T, keep)
            if keep is not None: g[:, :21] += rng.normal(0, 0.01, g[:, :21].shape)
            f = derive(g, feat == "curl10a"); X.append(np.vstack([f, np.repeat(f[-1:], T - len(f), 0)])); y.append(r["y"]); L.append(len(f))
    return np.array(X), np.array(y), np.array(L)


def eval_rounds(m, rounds, feat, rng, rotate_test):
    X, yt, Lt, ARR = [], [], [], []
    for r in rounds:
        raw = raw_features(rotate(r["lm"], draw_rot(rng))) if rotate_test else r["raw"]
        g = to_grid(r["t"], raw, 1.0, 0.0, T); f = derive(g, feat == "curl10a")
        X.append(np.vstack([f, np.repeat(f[-1:], T - len(f), 0)])); yt.append(r["y"]); Lt.append(len(f)); ARR.append(arrival_tick(g[:, 21]))
    P = m.predict(np.array(X), verbose=0); out = []
    for p, l, a, yy in zip(P, Lt, ARR, yt): out.append((yy, decide(p[:l], a, 0.8, 3, 100, 0.8, 3)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--n-aug", type=int, default=30)
    ap.add_argument("--configs", nargs="+", default=["curl10a:0", "curl10a:0.8", "rich27:0.8"]); a = ap.parse_args()
    live = load_live(); y = np.array([r["y"] for r in live]); print(f"{len(live)} rounds {np.bincount(y)}", flush=True); res = {}
    for cfg in a.configs:
        feat, rp = cfg.split(":"); rp = float(rp); tot = {k: dict(c=0, w=0, n=0, fr=0, t=[[], [], []]) for k in ("orig", "rotated")}
        for seed in (0, 1):
            rng = np.random.default_rng(seed)
            for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(live)), y)):
                X, ys, L = make_rot([live[i] for i in tr], a.n_aug, rng, feat, rp); m = fit(X, ys, L, a.epochs, k + 10 * seed)
                for name in ("orig", "rotated"):
                    for yy, r in eval_rounds(m, [live[i] for i in te], feat, np.random.default_rng(100 + seed * 7 + k), name == "rotated"):
                        d = tot[name]
                        if r is None: d["n"] += 1; continue
                        d["n"] += 1
                        if r[0] == yy: d["c"] += 1; d["t"][yy].append(r[1])
                        else: d["w"] += 1; d["fr"] += int(r[0] == 0 and yy != 0)
                print(f"  {cfg} seed {seed} fold {k+1}/5", flush=True)
        res[cfg] = {n: dict(correct=d["c"], n=d["n"], wrong=d["w"], false_rock=d["fr"], median_ms=[float(np.median(t)) if t else None for t in d["t"]]) for n, d in tot.items()}
        for n, d in tot.items(): print(f"{cfg:<12} {n:<8}: correct {d['c']}/{d['n']} ({100*d['c']/d['n']:.0f}%) wrong {d['w']} false-Rock {d['fr']} median ms R/P/S {[round(np.median(t)) if t else None for t in d['t']]}", flush=True)
    (BASE / "results" / "live_rot_cv.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
