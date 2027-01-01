"""Final deployable model: all real clips (+augmentation) + simulated shake-and-throw sequences, 10 causal features per frame:
4 finger curls, 4 curl velocities, wrist height relative to its recent average, wrist vertical speed.  -> models/rps_gru_sim.keras"""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, tensorflow as tf
from train_eval import load, features, build_gru, mask_weights, BASE
from train_sim_compare import feats10
from simulate_gestures import generate
X, L, y, g, aug = load(60); F71 = features(X)
F = feats10(F71[:, :, 63:67].astype(np.float64), np.load(BASE / "data" / "augmented" / "augmented_sequences.npz")["wy"].astype(np.float64))
S = generate(600, seed=1); FS = feats10(S["curl"].astype(np.float64), S["wy"].astype(np.float64))
Fa, ya, La = np.concatenate([F, FS]), np.concatenate([y, S["y"]]), np.concatenate([L, S["length"]])
tf.keras.utils.set_random_seed(0); T = Fa.shape[1]
m = build_gru(T, Fa.shape[2]); m.fit(Fa, ya[:, None].repeat(T, 1), sample_weight=mask_weights(La, T, ya), epochs=25, batch_size=32, verbose=0)
m.save(BASE / "models" / "rps_gru_sim.keras"); print("saved", Fa.shape)
