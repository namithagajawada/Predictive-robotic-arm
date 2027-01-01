"""Does adding recombined/simulated rounds help on REAL held-out webcam rounds? (5-fold CV by round, 2 fold-seeds)
Simulated rounds for each fold are built ONLY from that fold's training rounds, so nothing from the test rounds leaks in.
Decision rule = the demo's: Paper/Scissors conf>=0.8 for 3 ticks; Rock = arrival+100 ms and conf>=0.8 for 3 ticks."""
import sys, os, json, argparse
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from train_live import load_live, make, fit, BASE, T
from simulate_from_live import info, simulate
from live_rule_sweep import decide, arrival_tick
from rich_features import to_grid
from sklearn.model_selection import StratifiedKFold

FPS = 60


def evaluate(P, Lt, rounds_te):
    out = []
    for p, r in zip(P, rounds_te):
        g = to_grid(r["t"], r["raw"], 1.0, 0.0, T); out.append(decide(p[:len(g)], arrival_tick(g[:, 21]), 0.8, 3, 100, 0.8, 3))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-sim", type=int, default=1200); ap.add_argument("--epochs", type=int, default=25); a = ap.parse_args()
    live = load_live(); y = np.array([r["y"] for r in live]); res = {}
    for name, use_sim in (("live only", False), ("live + simulated", True)):
        c = w = nn = fr = 0; times = [[], [], []]; conf = np.zeros((3, 3), int)
        for seed in (0, 1):
            rng = np.random.default_rng(seed)
            for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(live)), y)):
                X, ys, L = make([live[i] for i in tr], 30, rng, True)
                if use_sim:
                    Xs, yss, Ls = simulate([info(live[i]) for i in tr], rng, a.n_sim); X, ys, L = np.concatenate([X, Xs]), np.concatenate([ys, yss]), np.concatenate([L, Ls])
                m = fit(X, ys, L, a.epochs, k + 10 * seed)
                Xt, yt, Lt = make([live[i] for i in te], 0, rng, True); P = m.predict(Xt, verbose=0)
                for yy, r in zip(yt, evaluate(P, Lt, [live[i] for i in te])):
                    if r is None: nn += 1; continue
                    conf[yy, r[0]] += 1
                    if r[0] == yy: c += 1; times[yy].append(r[1])
                    else:
                        w += 1; fr += int(r[0] == 0 and yy != 0)
                print(f"  {name} seed {seed} fold {k+1}/5", flush=True)
        n = 2 * len(live); res[name] = dict(correct=c, n=n, wrong=w, none=nn, false_rock=fr, median_ms=[float(np.median(t)) if t else None for t in times], confusion=conf.tolist())
        print(f"\n{name}: correct {c}/{n} ({100*c/n:.0f}%) wrong {w} no-commit {nn} false-Rock {fr} | median commit ms R/P/S {[round(np.median(t)) if t else None for t in times]}\n{conf}\n", flush=True)
    (BASE / "results" / "live_sim_cv.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
