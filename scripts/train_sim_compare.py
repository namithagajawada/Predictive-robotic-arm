"""Does training on simulated shake-and-throw sequences help? Honest comparison, evaluated on REAL held-out clips.

  A  real+aug,  8 features (curl+curl velocity)             <- current deployed model
  B  real+aug, 10 features (+ wrist height rel. to its own recent average, + wrist vertical speed)
  C  real+aug + simulated, 10 features
  D  simulated only, 10 features                             <- how far the simulator alone gets on real hands
Test (every variant): original, un-augmented real clips of held-out clips (5-fold, grouped by clip). Also reported:
  on fresh SIMULATED shake-and-throw data, how often a model calls Rock (wrongly) before the fingers open.
"""
import sys, json, os, argparse
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from train_eval import load, features, build_gru, mask_weights, FRACS, idx_at_frac, BASE
from simulate_gestures import generate
from sklearn.model_selection import StratifiedGroupKFold
import tensorflow as tf

FPS = 60


def feats10(curl, wy):
    """(N,T,4) curl, (N,T) wrist height -> (N,T,10). All causal, so they can run frame by frame in the demo."""
    N, T, _ = curl.shape
    vel = np.concatenate([np.zeros((N, 1, 4)), np.diff(curl, axis=1)], 1)
    ema = np.zeros_like(wy); ema[:, 0] = wy[:, 0]
    for t in range(1, T): ema[:, t] = 0.95 * ema[:, t - 1] + 0.05 * wy[:, t]
    yrel = (wy - ema) / 2.0
    vy = np.clip(np.concatenate([np.zeros((N, 1)), np.diff(wy, axis=1)], 1) * FPS / 10.0, -3, 3)
    return np.concatenate([curl, vel, yrel[..., None], vy[..., None]], 2).astype(np.float32)


def fit(F, y, L, epochs, seed):
    T = F.shape[1]; tf.keras.utils.set_random_seed(seed)
    m = build_gru(T, F.shape[2])
    m.fit(F, y[:, None].repeat(T, 1), sample_weight=mask_weights(L, T, y), epochs=epochs, batch_size=32, verbose=0)
    return m


def first_commit(p, thr=0.8, hold=3, min_ms=150):
    for t in range(len(p) - hold + 1):
        w = p[t:t + hold]; a = w.argmax(1)
        if (a == a[0]).all() and (w[:, a[0]] >= thr).all() and 1000 * t / FPS >= min_ms: return int(a[0]), 1000 * t / FPS
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--n-sim", type=int, default=600)
    a = ap.parse_args()
    X, L, y, g, aug = load(60); F71 = features(X)
    curl_r = F71[:, :, 63:67].astype(np.float64); wy_r = np.load(BASE / "data" / "augmented" / "augmented_sequences.npz")["wy"]
    F8 = F71[:, :, 63:]; F10 = feats10(curl_r, wy_r)
    S = generate(a.n_sim, seed=1); FS = feats10(S["curl"].astype(np.float64), S["wy"].astype(np.float64)); yS, LS = S["y"], S["length"]
    ST = generate(150, seed=123); FST = feats10(ST["curl"].astype(np.float64), ST["wy"].astype(np.float64))     # fresh sim test set
    T = F8.shape[1]
    real = np.where(~aug)[0]
    acc = {k: np.zeros((len(FRACS), 2)) for k in "ABCD"}
    simtest = {k: [] for k in "BCD"}
    models_for_sim = {k: [] for k in "BCD"}
    # D is independent of real clips: train once
    mD = fit(FS, yS, LS, a.epochs, 7)
    for k, (_, te_rel) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(real, y[real], g[real])):
        te = real[te_rel]; tr = np.where(~np.isin(g, list(set(g[te]))))[0]
        mA = fit(F8[tr], y[tr], L[tr], a.epochs, k); mB = fit(F10[tr], y[tr], L[tr], a.epochs, k)
        mC = fit(np.concatenate([F10[tr], FS]), np.concatenate([y[tr], yS]), np.concatenate([L[tr], LS]), a.epochs, k)
        for name, m, F in (("A", mA, F8), ("B", mB, F10), ("C", mC, F10), ("D", mD, F10)):
            P = m.predict(F[te], verbose=0)
            for j, p in enumerate(FRACS):
                idx = idx_at_frac(L[te], p); acc[name][j] += [(P[np.arange(len(te)), idx].argmax(1) == y[te]).sum(), len(te)]
        for name, m in (("B", mB), ("C", mC)): models_for_sim[name].append(m)
        print(f"  fold {k+1}/5", flush=True)
    models_for_sim["D"].append(mD)
    # ---- fresh simulated shake-and-throw test: behaviour in the 'fist held up' situation ----
    rows = []
    for name in "BCD":
        early_rock = wrong = commits = correct_final = n = 0; lead = []; after_onset = []
        for m in models_for_sim[name]:
            P = m.predict(FST, verbose=0)
            for i in range(len(FST)):
                p = P[i, :ST["length"][i]]; c = first_commit(p); n += 1
                correct_final += int(p[-1].argmax() == ST["y"][i])
                if c is None: continue
                commits += 1
                if c[0] != ST["y"][i]:
                    wrong += 1
                    if c[0] == 0 and ST["y"][i] != 0: early_rock += 1
                elif ST["y"][i] != 0:
                    after_onset.append(c[1] - 1000 * ST["onset_s"][i]); lead.append(1000 * ST["complete_s"][i] - c[1])
        rows.append(dict(model=name, n=n, commit_rate=commits / n, wrong_commit_rate=wrong / max(commits, 1), rock_called_before_open=early_rock / n * 3 / 2,
                         final_acc=correct_final / n, med_after_onset_ms=float(np.median(after_onset)) if after_onset else None,
                         med_lead_ms=float(np.median(lead)) if lead else None))
    res = {k: {str(p): float(v[0] / v[1]) for p, v in zip(FRACS, acc[k])} for k in acc}
    (BASE / "results" / "sim_compare.json").write_text(json.dumps(dict(real_acc_vs_frac=res, sim_test=rows), indent=1))
    print("\nREAL held-out clips: accuracy vs % of clip seen")
    print("variant   " + " ".join(f"{int(p*100):>4}%" for p in FRACS))
    for k, lab in zip("ABCD", ["A real 8f", "B real 10f", "C real+sim", "D sim only"]):
        print(f"{lab:<11}" + " ".join(f"{res[k][str(p)]*100:5.0f}" for p in FRACS))
    print("\nFRESH SIMULATED shake-and-throw test (no demo gate): thr .8")
    for r in rows: print(r)
    mC.save(BASE / "models" / "rps_gru_sim_candidate.keras")


if __name__ == "__main__":
    main()
