"""Export a trained Keras GRU(64)+Dense model to web/model.json for the browser demo.
  .venv/bin/python scripts/export_web_model.py models/rps_gru_sim.keras curl10
  .venv/bin/python scripts/export_web_model.py models/<model>.keras rich27
The feature set name must match how the model was trained (curl10 = legacy 4 curls+4 vel+wrist y/speed, curl10a = same but aspect-corrected curls (the live-trained model), rich27 = scripts/rich_features.py)."""
import sys, json, os
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, tensorflow as tf
BASE = Path(__file__).resolve().parent.parent
path, feats = sys.argv[1], sys.argv[2]
m = tf.keras.models.load_model(path)
W, U, b = m.layers[0].get_weights(); Wd, bd = m.layers[-1].get_weights()
nf = {"curl10": 10, "curl10a": 10, "rich27": 27}[feats]
assert W.shape[0] == nf, f"model expects {W.shape[0]} features but '{feats}' has {nf}"
f = lambda a: np.round(a.astype(np.float64), 7).ravel().tolist()
out = dict(features=feats, nf=nf, units=int(U.shape[0]), W=f(W), U=f(U), b=f(b), Wd=f(Wd), bd=f(bd), labels=["ROCK", "PAPER", "SCISSORS"], source=Path(path).name)
(BASE / "web" / "model.json").write_text(json.dumps(out)); print("wrote web/model.json", feats, W.shape, U.shape, b.shape)
