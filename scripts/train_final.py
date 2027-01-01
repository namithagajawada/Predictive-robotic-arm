"""Train the final GRU on ALL clips (real + augmented) at 60 fps with curl features -> models/rps_gru_curl.keras
Input to the model per frame: 4 finger curls + 4 curl velocities (see hand_features.finger_curls). Output: softmax over ROCK, PAPER, SCISSORS at every frame."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, tensorflow as tf
from train_eval import load, features, build_gru, mask_weights, BASE
X, L, y, g, aug = load(60); F = features(X)[:, :, 63:]; T = F.shape[1]
tf.keras.utils.set_random_seed(0)
m = build_gru(T, F.shape[2]); m.fit(F, y[:, None].repeat(T, 1), sample_weight=mask_weights(L, T, y), epochs=25, batch_size=32, verbose=0)
m.save(BASE / "models" / "rps_gru_curl.keras"); print("saved", F.shape)
