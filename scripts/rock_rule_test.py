"""Held-out test of the live decision with and without RestingFist, on the recorded rounds and on harder copies (pause at the top, small/short downstroke, slow).
  .venv/bin/python scripts/rock_rule_test.py      (trains 5 fold models once, caches the streams in results/improve/rock_rule_streams.npz)"""
import sys, os
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3"); sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from improve_cv import load, train, feats, to_grid, arrival_tick, BASE
from rock_rule import RestingFist
N = 270; CACHE = BASE / "results" / "improve" / "rock_rule_streams.npz"
KINDS = ["recorded", "pause0.5", "pause1.0", "half height", "short drop", "slow"]


def variant(r, kind, rng):
    g = to_grid(r["t"], r["raw"], 0.6 if kind == "slow" else 1.0, 0.0, N); vis = int(r["vis"] * 60 / (0.6 if kind == "slow" else 1)); wy = g[:, 21]
    top = int(np.argmin(wy[:max(vis, 5)])); s = wy[:3].mean()
    if kind.startswith("pause"):
        n = int(60 * float(kind[5:])); g = np.vstack([g[:top + 1], np.repeat(g[top:top + 1], n, 0), g[top + 1:]]); g[top:top + n, 21] += np.cumsum(rng.normal(0, .004, n))
    if kind == "half height": g[:, 21] = s + 0.5 * (wy - s)
    if kind == "short drop": q = g[top:, 21]; g[top:, 21] = q[0] + 0.65 * (q - q[0])
    g = g[:N]; return np.vstack([g, np.repeat(g[-1:], N - len(g), 0)])


def job(a):
    k, tr, te = a
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1); tf.config.threading.set_inter_op_parallelism_threads(1)
    R = load(); m = train([R[i] for i in tr], "full:wait:curl10a", k); rng = np.random.default_rng(k); out = []
    for kd in range(len(KINDS)):
        G = np.array([variant(R[i], KINDS[kd], rng) for i in te]); P = m.predict(np.array([feats(g, "curl10a") for g in G]), verbose=0)
        out += [(i, kd, R[i]["y"], g[:, [0, 1, 2, 3, 21]], p) for i, g, p in zip(te, G, P)]
    return out


def live(p, g, rest):
    """Same order of checks as the demo. rest = RestingFist or None."""
    a = arrival_tick(g[:, 4]); gate = min(120, a + 6) if a is not None else 120; st = 0; c0 = -1
    if rest: rest.start(0.0)
    for t in range(len(p)):
        c = int(p[t].argmax()); st = (st + 1 if c == c0 else 1) if p[t][c] >= .8 else 0; c0 = c if st else -1
        rf = rest.update(t / 60, g[t, 4], g[t, :4]) if rest else False
        if t >= 9 and st >= 3 and (c or t >= gate): return c, t / .06
        if rf and t >= 9: return 0, t / .06
    return None


if __name__ == "__main__":
    if not CACHE.exists():
        import multiprocessing as mp
        from sklearn.model_selection import StratifiedKFold
        y = np.array([r["y"] for r in load()]); J = [(k, tr, te) for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(y, y))]
        with mp.get_context("spawn").Pool(5) as pool: o = sum(pool.map(job, J), [])
        np.savez_compressed(CACHE, i=[q[0] for q in o], k=[q[1] for q in o], y=[q[2] for q in o], g=np.array([q[3] for q in o], np.float32), p=np.array([q[4] for q in o], np.float32))
    d = np.load(CACHE); K, Y, G, P = d["k"], d["y"], d["g"], d["p"]
    for name, mk in [("current rule", lambda: None)] + [(f"+ resting fist hold {h} still {s}", (lambda h=h, s=s: RestingFist(h, s))) for h in (.25, .35, .5) for s in (.2, .35)]:
        print("\n" + name)
        for kd, kn in enumerate(KINDS):
            res = [(yy, live(p, g, mk())) for yy, g, p in zip(Y[K == kd], G[K == kd], P[K == kd])]; rk = [r for yy, r in res if yy == 0]; ot = [(yy, r) for yy, r in res if yy]
            ok = [r[1] for r in rk if r and r[0] == 0]
            print(f"  {kn:12s} Rock {len(ok)}/{len(rk)} (none {sum(r is None for r in rk)}, median {np.median(ok) if ok else -1:.0f} ms, slowest {max(ok) if ok else -1:.0f}) | P+S {sum(r is not None and r[0]==yy for yy, r in ot)}/{len(ot)} (called Rock {sum(r is not None and r[0]==0 for _, r in ot)})")
