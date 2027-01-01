"""Figures of paper/conference_paper.tex, from the saved held-out predictions in results/improve/."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from improve_cv import load, BASE
from improve_score import score
from live_rule_sweep import decide
C = ["#257de0", "#f47230", "#00b894"]; OUT = BASE / "paper"; INK, MUT = "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUT, "pdf.fonttype": 42})

def example(name_y=1):
    R = load(); d = np.load(BASE / "results/improve/cv_full-wait-curl10a.npz"); best = []
    for s, i, ro, a, p in zip(d["seed"], d["idx"], d["rot"], d["arr"], d["P"]):
        if ro or s or R[i]["y"] != name_y: continue
        a = 114 if a < 0 else min(a, 114); r = decide(p, a, .8, 3, 100, .8, 3)
        if r and r[0] == name_y: best.append((r[1], i, p, r[1]))
    best.sort(key=lambda b: b[0]); _, i, p, ms = best[len(best) // 2]; r = R[i]      # the round with the median commit time
    f, ax = plt.subplots(2, 1, figsize=(3.45, 2.5), sharex=True, height_ratios=[1, 1.5], constrained_layout=True)
    t = 1000 * (r["t"] - r["t"][0]); ax[0].plot(t, r["raw"][:, :2].mean(1), color=INK, lw=1.5, marker="o", ms=2.5)
    ax[0].set_ylabel("curl (index,\nmiddle)"); ax[0].set_ylim(-.05, 1.2); x = 1000 * np.arange(len(p)) / 60
    for k, (n, ls) in enumerate(zip(["Rock", "Paper", "Scissors"], [":", "-", "--"])): ax[1].plot(x, p[:, k], color=C[k], ls=ls, lw=2, label=n)
    ax[1].axhline(.8, color=MUT, lw=.8); ax[1].text(20, .82, r"$\tau$ = 0.8", color=MUT, fontsize=7)
    for q in ax: q.axvline(1000 * r["vis"], color=MUT, lw=.9, ls="--"); q.axvline(ms, color=INK, lw=1.1)
    ax[0].text(1000 * r["vis"] - 12, 1.08, "half open", ha="right", fontsize=7, color=MUT); ax[0].text(ms + 12, 1.08, "commit", fontsize=7)
    ax[1].set(xlim=(0, 1000), ylim=(0, 1.04), ylabel="probability", xlabel="time since throw start (ms)"); ax[1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0, .58))
    f.savefig(OUT / "fig_example.pdf"); print("example round", r["name"], "commit", ms, "half open", round(1000 * r["vis"]))

def thresholds():
    f, ax = plt.subplots(1, 2, figsize=(3.45, 2.0), sharey=True, constrained_layout=True); taus = [.8, .9, .95]
    for a, pre, ti in zip(ax, ["cv", "session"], ["5-fold CV", "Unseen session"]):
        for j, (c, n) in enumerate([("old-hard", "fixed targets"), ("full-wait", "wait targets")]):
            y = []
            for th in taus: m = score(BASE / f"results/improve/{pre}_{c}-curl10a.npz", th, 3)[0]; y.append(100 * np.trace(m[:, :3]) / m.sum())
            a.plot(taus, y, color=[C[1], C[0]][j], ls=["--", "-"][j], marker=["s", "o"][j], ms=5, lw=2, label=n); print(pre, n, np.round(y, 1))
            for q in (0, 2): a.annotate(f"{y[q]:.1f}", (taus[q], y[q]), xytext=(0, [-11, 6][j]), textcoords="offset points", ha="center", fontsize=7, color=INK)
        a.set(title=ti, xticks=taus, xlim=(.77, .98), ylim=(76, 101), xlabel=r"threshold $\tau$"); a.title.set_fontsize(8); a.grid(axis="y", color="#e6e6e6", lw=.6)
    ax[0].set_ylabel("commit accuracy (%)"); ax[0].legend(frameon=False, fontsize=7, loc="lower right", borderaxespad=0); f.savefig(OUT / "fig_threshold.pdf")

if __name__ == "__main__": example(); thresholds()
