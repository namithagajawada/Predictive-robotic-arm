"""A3: plot finger curl vs time per class to sanity-check labels."""
import sys, glob
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from hand_features import REAL, load_clip, curl, finger_curls

OUT = REAL.parent.parent / "figures"; OUT.mkdir(exist_ok=True)
clips = [load_clip(p) for p in sorted(glob.glob(str(REAL / "*.npz")))]
colors = dict(ROCK="#d95f02", PAPER="#1b9e77", SCISSORS="#7570b3")

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, lab in zip(axes, ["ROCK", "PAPER", "SCISSORS"]):
    for c in (c for c in clips if c["label"] == lab):
        t = np.arange(len(c["lm"])) / c["fps"]
        ax.plot(t, curl(c["lm"]), color=colors[lab], alpha=.6, lw=1)
    ax.set_title(f"{lab} (n={sum(c['label']==lab for c in clips)})"); ax.set_xlabel("time (s)")
axes[0].set_ylabel("mean finger curl (0 open, 1 closed)")
fig.tight_layout(); fig.savefig(OUT / "curl_vs_time_by_class.png", dpi=130)

# scissors: index/middle vs ring/pinky separation
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, lab in zip(axes, ["ROCK", "PAPER", "SCISSORS"]):
    cs = [c for c in clips if c["label"] == lab]
    f = np.mean([finger_curls(c["lm"])[-15:].mean(0) for c in cs], 0)
    ax.bar(["index", "middle", "ring", "pinky"], f, color=colors[lab]); ax.set_title(f"{lab}: final-pose curl")
fig.tight_layout(); fig.savefig(OUT / "final_pose_curl_by_class.png", dpi=130)

print("clip, label, start_curl, end_curl, max, min")
for c in clips:
    k = curl(c["lm"]); print(c["name"], c["label"], round(k[:8].mean(),2), round(k[-8:].mean(),2), round(k.max(),2), round(k.min(),2))
