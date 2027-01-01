"""Score saved probabilities (scripts/improve_cv.py) with the live commit rule. Accuracy / median commit ms for several thresholds and holds."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from improve_cv import load, BASE, FALLBACK
from live_rule_sweep import decide


def score(f, thr, hold, margin=100, rthr=0.8, rhold=3, rot=0, detail=False):
    R = load(); d = np.load(f); conf = np.zeros((3, 4), int); ms = [[], [], []]; rel = []; bad = {}; seeds = {}
    for s, i, ro, a, p in zip(d["seed"], d["idx"], d["rot"], d["arr"], d["P"]):
        if ro != rot: continue
        lim = FALLBACK - int(margin * 0.06); a = lim if a < 0 else min(a, lim); y = R[i]["y"]          # demo: Rock allowed after 2 s at the latest
        r = decide(p, a, thr, hold, margin, rthr, rhold); conf[y, 3 if r is None else r[0]] += 1; seeds.setdefault(s, []).append(r is not None and r[0] == y)
        if r and r[0] == y:
            ms[y].append(r[1]); rel.append(r[1] - 1000 * R[i]["vis"]) if y else None
        else: bad[R[i]["name"]] = bad.get(R[i]["name"], 0) + 1
    return conf, [float(np.median(m)) if m else -1 for m in ms], float(np.median(rel)), [float(np.mean(v)) for v in seeds.values()], bad


if __name__ == "__main__":
    pat = sys.argv[1] if len(sys.argv) > 1 else "cv_*"
    for f in sorted((BASE / "results" / "improve").glob(pat + ".npz")):
        print("\n" + f.stem)
        for thr, hold in [(.8, 3), (.8, 5), (.9, 3), (.9, 5), (.95, 3), (.95, 5), (.95, 8)]:
            c, ms, rel, sd, bad = score(f, thr, hold); cr = score(f, thr, hold, rot=1)[0]
            print(f"  thr {thr} hold {hold}: {np.trace(c[:, :3]) / c.sum():6.1%} (seeds {min(sd):.0%}-{max(sd):.0%}) rotated {np.trace(cr[:, :3]) / cr.sum():6.1%} | ms R/P/S {[round(m) for m in ms]} P/S after half-open {rel:+.0f} | {c.tolist()}")
