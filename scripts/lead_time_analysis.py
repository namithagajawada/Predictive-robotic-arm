"""Lead-time analysis (what a robot arm cares about) from out-of-fold GRU predictions on the 29 real clips.

For each commit threshold: how often it commits, how often it is right, how many ms after motion began it commits,
and the LEAD TIME = gesture-completion time minus commit time (positive = decided before the gesture finished).
Also: how many clips a robot with arm delay D (200/300/500 ms) could answer on time. A speculative start
(arm begins moving at a lower confidence, may be corrected) is analysed too.
Rock has no motion, so it is reported separately (commit time from clip start only).
Note: clips do not contain shake/downstroke context, so the demo's downstroke Rock-gate is not modelled here.
"""
import sys, json, os
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from train_eval import load, features, build_gru, mask_weights, BASE, LABELS
from sklearn.model_selection import StratifiedGroupKFold
import tensorflow as tf

RES = BASE / "results"; RES.mkdir(exist_ok=True)
FPS = 60
THRS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
DELAYS_MS = [200, 300, 500]
HOLD, MIN_MS, ROCK_MS = 3, 150, 500


def oof_probs(epochs=25, seed=0):
    X, L, y, g, aug = load(FPS); F = features(X)[:, :, 63:]; T = F.shape[1]
    real = np.where(~aug)[0]
    out = {}
    for k, (_, te_rel) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(real, y[real], g[real])):
        te = real[te_rel]; tr = np.where(~np.isin(g, list(set(g[te]))))[0]
        tf.keras.utils.set_random_seed(seed + k)
        m = build_gru(T, F.shape[2])
        m.fit(F[tr], y[tr][:, None].repeat(T, 1), sample_weight=mask_weights(L[tr], T, y[tr]), epochs=epochs, batch_size=32, verbose=0)
        P = m.predict(F[te], verbose=0)
        for i, p in zip(te, P): out[int(i)] = p[:L[i]]
        print(f"  fold {k+1}/5", flush=True)
    return out


def first_commit(p, thr, rock_thr, hold=HOLD):
    """First t where the same argmax holds with conf>=thr for `hold` ticks, honouring MIN_MS and the Rock rule."""
    for t in range(len(p) - hold + 1):
        w = p[t:t + hold]; a = w.argmax(1)
        if not (a == a[0]).all(): continue
        c = int(a[0]); ms = 1000 * t / FPS
        need = rock_thr if c == 0 else thr
        if (w[:, c] >= need).all() and ms >= MIN_MS and (c != 0 or ms >= ROCK_MS): return c, ms
    return None


def first_spec(p, thr, hold=2):
    """Speculative arm start: first time a NON-Rock class holds >= thr for `hold` ticks. Returns (class, ms, retargets_before_final)."""
    for t in range(len(p) - hold + 1):
        w = p[t:t + hold]; a = w.argmax(1)
        if (a == a[0]).all() and a[0] != 0 and (w[:, a[0]] >= thr).all() and 1000 * t / FPS >= MIN_MS:
            return int(a[0]), 1000 * t / FPS
    return None


def main():
    X, L, y, g, aug = load(FPS)
    d = np.load(BASE / "data" / "augmented" / "augmented_sequences.npz")
    cache = RES / "oof_probs_60fps.npz"
    if cache.exists() and "--retrain" not in sys.argv:
        z = np.load(cache); P = {int(k): z[k] for k in z.files}
    else:
        P = oof_probs(); np.savez_compressed(cache, **{str(k): v for k, v in P.items()})
    idx = sorted(P)
    onset, comp = d["onset_s"], d["complete_s"]
    mot = [i for i in idx if y[i] != 0 and not np.isnan(onset[i]) and not np.isnan(comp[i])]   # clips with a measurable motion
    rock = [i for i in idx if y[i] == 0]
    print(f"\nclips: {len(idx)} real | {len(mot)} Paper/Scissors with measured onset/completion | {len(rock)} Rock\n")
    dur = [1000 * (comp[i] - onset[i]) for i in mot]
    print(f"gesture duration, motion onset -> completion: median {np.median(dur):.0f} ms, min {min(dur):.0f}, max {max(dur):.0f}")
    rows = []
    print("COMMIT (final decision) -- Paper/Scissors clips")
    print(f"{'thr':>5} {'commit%':>8} {'wrong':>6} {'ms after onset (median)':>24} {'lead before end ms (median)':>28} " + " ".join(f"on-time@{D}ms" for D in DELAYS_MS))
    for thr in THRS:
        rt = max(thr, 0.9)
        res = [(i, first_commit(P[i], thr, rt)) for i in mot]
        cm = [(i, r) for i, r in res if r]
        wrong = sum(r[0] != y[i] for i, r in cm)
        after = [r[1] - 1000 * onset[i] for i, r in cm if r[0] == y[i]]
        lead = [1000 * comp[i] - r[1] for i, r in cm if r[0] == y[i]]
        ontime = [sum(1 for i, r in cm if r[0] == y[i] and 1000 * comp[i] - r[1] >= D) / len(mot) for D in DELAYS_MS]
        row = dict(thr=thr, committed=len(cm) / len(mot), wrong=wrong, med_after_onset=float(np.median(after)) if after else None,
                   med_lead=float(np.median(lead)) if lead else None, ontime=dict(zip(DELAYS_MS, ontime)))
        rows.append(row)
        print(f"{thr:5.2f} {row['committed']*100:7.0f}% {wrong:6d} {row['med_after_onset'] or float('nan'):24.0f} {row['med_lead'] or float('nan'):28.0f} " + " ".join(f"{o*100:10.0f}%" for o in ontime))
    print("\nROCK (held fist) -- commit time from clip start, rule: conf>=0.9 and >=500 ms")
    rr = [first_commit(P[i], 0.8, 0.9) for i in rock]
    print(f"  committed {sum(r is not None for r in rr)}/{len(rock)}; correct {sum(r is not None and r[0]==0 for r in rr)}; "
          f"median {np.median([r[1] for r in rr if r]) if any(rr) else float('nan'):.0f} ms")
    print("\nSPECULATIVE arm start (non-Rock class held >= s for 2 ticks) vs eventual truth -- Paper/Scissors clips")
    print(f"{'s':>5} {'started%':>9} {'wrong target':>13} {'median lead before end ms':>26}")
    spec_rows = []
    for s in (0.5, 0.6, 0.7, 0.8):
        sp = [(i, first_spec(P[i], s)) for i in mot]; st = [(i, r) for i, r in sp if r]
        wrong = sum(r[0] != y[i] for i, r in st)
        lead = [1000 * comp[i] - r[1] for i, r in st if r[0] == y[i]]
        spec_rows.append(dict(s=s, started=len(st) / len(mot), wrong=wrong, med_lead=float(np.median(lead)) if lead else None))
        print(f"{s:5.1f} {len(st)/len(mot)*100:8.0f}% {wrong:13d} {np.median(lead) if lead else float('nan'):26.0f}")
    (RES / "lead_time.json").write_text(json.dumps(dict(commit=rows, speculative=spec_rows, n_motion=len(mot), n_rock=len(rock)), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
