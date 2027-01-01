import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = Path(__file__).resolve().parent.parent; R = B / "results"; (B / "figures").mkdir(exist_ok=True)
d = {f: json.load(open(R / f"cv_{f}fps_curl.json")) for f in (60, 30)}
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for f, ls in ((60, "-"), (30, "--")):
    for m, c in (("gru", "#1b9e77"), ("baseline", "#7570b3")):
        for a, key, tr in ((ax[0], "frac", lambda k: float(k) * 100), (ax[1], "ms", float)):
            a.plot([tr(k) for k in d[f][m][key]], [v * 100 for v in d[f][m][key].values()], ls, color=c, marker="o", ms=3, label=f"{m} {f} fps")
ax[0].set_xlabel("% of clip seen"); ax[1].set_xlabel("time since clip start (ms)")
for a in ax: a.set_ylabel("accuracy on held-out real clips (%)"); a.grid(alpha=.3); a.axhline(33.3, color="gray", lw=.8, ls=":")
ax[0].legend(fontsize=8); fig.suptitle("Early gesture prediction, 5-fold leave-clips-out CV (29 real clips)")
fig.tight_layout(); fig.savefig(B / "figures" / "accuracy_vs_gesture_seen.png", dpi=130)
