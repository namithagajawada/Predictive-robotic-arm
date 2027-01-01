"""Convert rounds downloaded from the phone demo (rps_rounds_*.json) into data/live/*.npz, same format as the desktop --record mode.
  .venv/bin/python scripts/import_web_rounds.py ~/Downloads/rps_rounds_123.json"""
import sys, json, time
from pathlib import Path
import numpy as np
live = Path(__file__).resolve().parent.parent / "data" / "live"; live.mkdir(parents=True, exist_ok=True)
for path in sys.argv[1:]:
    for i, r in enumerate(json.load(open(path))["rounds"]):
        lm = np.stack([np.full((21, 3), np.nan, np.float32) if f is None else np.array(f, np.float32).reshape(21, 3) for f in r["lm"]])
        n = len(list(live.glob(r["label"] + "_*")))
        f = live / f"{r['label']}_{time.strftime('%Y%m%d_%H%M%S')}_web{n}.npz"
        np.savez_compressed(f, lm=lm, t=np.array(r["t"]), fps=r["fps"], label=r["label"], throw_idx=r["throw_idx"], commit_idx=r["commit_idx"], predicted=r["predicted"]); print("wrote", f.name)
