"""Live accuracy of the hosted site: what the model said during play vs the move the player was asked to throw, per person and overall."""
import glob, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
L = ["ROCK", "PAPER", "SCISSORS"]; d = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data" / "friends"
C = np.zeros((3, 4), int); who = defaultdict(list); ms = []
for p in sorted(glob.glob(str(d / "*.npz"))):
    z = np.load(p); y, q = str(z["label"]), str(z["predicted"]); C[L.index(y), L.index(q) if q else 3] += 1; who[f"{z['nickname']} {z['session']} {z['device']}".strip()].append(y == q)
    if q: ms.append(float(z["ms"]))
if not C.sum(): sys.exit("no rounds yet")
for k, v in who.items(): print(f"{k:<40} {sum(v)}/{len(v)} = {np.mean(v):.0%}")
print(f"\nTOTAL {np.trace(C[:, :3])}/{C.sum()} = {np.trace(C[:, :3]) / C.sum():.1%} from {len(who)} sessions, median commit {np.median(ms) if ms else 0:.0f} ms\nrows = asked, columns = ROCK PAPER SCISSORS no-commit\n{C}")
