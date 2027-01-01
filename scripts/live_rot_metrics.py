"""Per-class precision / recall / F1 and confusion matrices for the FINAL setup (71 webcam rounds, curl10a features, 3D-rotation augmentation).
Same protocol as train_live_rot.py: 5-fold CV grouped by round, two fold-seeds (142 predictions), original and randomly-rotated held-out rounds.
A round with no commit is counted in a 'no commit' column (it counts as wrong for recall). Writes results/live_rot_metrics.json."""
import sys, os, json
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from train_live import load_live, fit, BASE
from train_live_rot import make_rot, eval_rounds
from sklearn.model_selection import StratifiedKFold

LABELS = ["ROCK", "PAPER", "SCISSORS"]


def report(conf, name):
    """conf: 3x4 (rows true, cols pred R/P/S/no-commit)."""
    out = {}; rows = []
    for k, lab in enumerate(LABELS):
        tp = conf[k, k]; fn = conf[k].sum() - tp; fp = conf[:, k].sum() - tp
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0; f = 2 * p * r / (p + r) if p + r else 0.0
        out[lab] = dict(precision=p, recall=r, f1=f, support=int(conf[k].sum())); rows.append(f"  {lab:<9} precision {p:5.1%}  recall {r:5.1%}  F1 {f:5.1%}  support {int(conf[k].sum())}")
    acc = np.trace(conf[:, :3]) / conf.sum(); macro = np.mean([out[l]["f1"] for l in LABELS])
    print(f"\n{name}: accuracy {np.trace(conf[:, :3])}/{conf.sum()} = {acc:.1%} | macro-F1 {macro:.1%}\n" + "\n".join(rows))
    print("  confusion (rows = true, cols = committed ROCK / PAPER / SCISSORS / no-commit):"); print("  " + str(conf).replace("\n", "\n  "))
    return dict(accuracy=float(acc), macro_f1=float(macro), per_class=out, confusion=conf.tolist())


def main():
    live = load_live(); y = np.array([r["y"] for r in live]); res = {}
    conf = {"original": np.zeros((3, 4), int), "rotated": np.zeros((3, 4), int)}
    for seed in (0, 1):
        rng = np.random.default_rng(seed)
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(live)), y)):
            X, ys, L = make_rot([live[i] for i in tr], 30, rng, "curl10a", 0.8); m = fit(X, ys, L, 25, k + 10 * seed)
            for name, rot in (("original", False), ("rotated", True)):
                for yy, r in eval_rounds(m, [live[i] for i in te], "curl10a", np.random.default_rng(100 + seed * 7 + k), rot):
                    conf[name][yy, 3 if r is None else r[0]] += 1
            print(f"  seed {seed} fold {k+1}/5", flush=True)
    for name in conf: res[name] = report(conf[name], f"{name} held-out rounds")
    (BASE / "results" / "live_rot_metrics.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
