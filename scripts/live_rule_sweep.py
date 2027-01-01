"""Which commit rule gives the best accuracy/latency on YOUR real rounds (out-of-fold GRU probabilities, curl10a features)?
Simulates, tick by tick at 60 Hz, the decision rules for Paper/Scissors (confidence + hold) and for Rock
(downstroke-arrival based instead of 'wait for stillness + 500 ms'). All rules are causal, so they can run live."""
import sys, os, json, itertools
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from train_live import load_live, make, fit, BASE, LABELS, T
from rich_features import to_grid
from sklearn.model_selection import StratifiedKFold

FPS = 60


def oof():
    live = load_live(); y = np.array([r["y"] for r in live]); rng = np.random.default_rng(0); P = [None] * len(live)
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(live)), y)):
        X, ys, L = make([live[i] for i in tr], 30, rng, True); m = fit(X, ys, L, 25, k)
        Xt, yt, Lt = make([live[i] for i in te], 0, rng, True); pr = m.predict(Xt, verbose=0)
        for i, p, l in zip(te, pr, Lt): P[i] = p[:l]
        print(f"  fold {k+1}/5", flush=True)
    return live, y, P


def arrival_tick(wy):
    """Causal: after the hand has risen (wy falls below start by >0.35), arrival = first tick wy is back within 15% of the start height.
    Returns None until it happens. wy: grid wrist height (larger = lower), computed per tick."""
    start = wy[:3].mean(); top = start; rose = False
    for i, y in enumerate(wy):
        top = min(top, y)
        if start - top > 0.35: rose = True
        if rose and (y - top) >= 0.85 * (start - top): yield_i = i; return yield_i
    return None


def decide(p, arr, thr, hold, rock_margin_ms, rock_thr, rock_hold, min_ms=150):
    """Return (class, ms) or None. P/S: conf>=thr for `hold` ticks. Rock: only once arrival+margin has passed, conf>=rock_thr for rock_hold ticks."""
    for t in range(len(p)):
        ms = 1000 * t / FPS
        if t >= hold - 1 and ms >= min_ms:
            w = p[t - hold + 1:t + 1]; a = w.argmax(1)
            if a[0] != 0 and (a == a[0]).all() and (w[:, a[0]] >= thr).all(): return int(a[0]), ms
        if arr is not None and t >= arr + int(rock_margin_ms * FPS / 1000) and t >= rock_hold - 1:
            w = p[t - rock_hold + 1:t + 1]
            if (w.argmax(1) == 0).all() and (w[:, 0] >= rock_thr).all(): return 0, ms
    return None


def main():
    live, y, P = oof()
    G = [to_grid(r["t"], r["raw"], 1.0, 0.0, T) for r in live]
    ARR = [arrival_tick(g[:, 21]) for g in G]
    print("\ndownstroke arrival found in", sum(a is not None for a in ARR), "of", len(live), "rounds; median arrival ms", np.median([1000 * a / FPS for a in ARR if a is not None]).round(0))
    rows = []
    def run(name, thr, hold, margin, rthr, rhold, current=False):
        out = [decide(p, a, thr, hold, margin, rthr, rhold) for p, a in zip(P, ARR)]
        if current:   # the demo's existing rule: Rock needs conf>=.9, >=500 ms AND gate (modelled as arrival+~300 ms stillness) -> approximated with margin 300 / min 500ms
            out = []
            for p, a in zip(P, ARR):
                r = decide(p, a, thr, hold, 300, 0.9, 3)
                if r and r[0] == 0 and r[1] < 500: r = decide(np.vstack([np.full((int(500 * FPS / 1000), 3), [0, 0, 1])[:0], p]), a, thr, hold, 300, 0.9, 3)
                out.append(r)
        res = dict(name=name, correct=0, wrong=0, none=0, t=[[], [], []], false_rock=0, n_ps=int((y != 0).sum()))
        for yy, r in zip(y, out):
            if r is None: res["none"] += 1; continue
            if r[0] == yy: res["correct"] += 1; res["t"][yy].append(r[1])
            else:
                res["wrong"] += 1
                if r[0] == 0 and yy != 0: res["false_rock"] += 1
        res["med"] = [float(np.median(v)) if v else None for v in res["t"]]; del res["t"]; rows.append(res)
        print(f"{name:<44} correct {res['correct']:>2}/{len(y)}  wrong {res['wrong']}  none {res['none']}  falseRock {res['false_rock']}  median ms R/P/S {[round(m) if m else None for m in res['med']]}", flush=True)
    print("\nrule sweep (thr/hold = Paper & Scissors rule; margin = ms after downstroke arrival before Rock may fire)")
    run("current-ish (thr .8 hold 3, Rock .9, ~300ms margin)", .8, 3, 300, .9, 3, current=True)
    for thr, hold in [(.8, 3), (.7, 3), (.7, 2), (.6, 2)]:
        for margin in (100, 200, 300):
            run(f"thr {thr} hold {hold} | Rock margin {margin} thr .8 hold 3", thr, hold, margin, .8, 3)
    (BASE / "results" / "live_rule_sweep.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
