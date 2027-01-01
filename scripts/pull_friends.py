"""Download rounds collected by the Firebase site into data/friends/ (needs `firebase login`), then print the accuracy.
  .venv/bin/python scripts/pull_friends.py"""
import json, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from host_server import parse, BASE
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "data" / "friends"; (OUT / "discarded").mkdir(parents=True, exist_ok=True)


def get(path):
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "o.json"; subprocess.run(["firebase", "database:get", path, "-o", str(f)], cwd=BASE, check=True, stdout=subprocess.DEVNULL)
        return json.loads(f.read_text() or "null") or {}


rounds, gone = get("/rounds"), get("/discards"); new = bad = 0
have = {p.stem.rsplit("_", 1)[-1]: p for p in [*OUT.glob("*.npz"), *(OUT / "discarded").glob("*.npz")]}
for rid, v in rounds.items():
    if rid not in have:
        try:
            r = parse(json.loads(v["data"])); assert r["label"] == v["label"] and r["session"] == v["session"]
        except (AssertionError, KeyError, ValueError, TypeError): bad += 1; continue                 # malformed upload: skipped
        have[rid] = OUT / f"{r['label']}_{time.strftime('%Y%m%d_%H%M%S', time.localtime(v['at'] / 1000))}_{r['session']}_{rid}.npz"; np.savez_compressed(have[rid], **r); new += 1
    if gone.get(rid) == v["session"] and have[rid].parent == OUT: have[rid] = have[rid].rename(OUT / "discarded" / have[rid].name)
print(f"{new} new rounds, {bad} invalid skipped, {len(rounds)} on the server\n", flush=True)
subprocess.run([sys.executable, str(BASE / "scripts" / "score_friends.py"), str(OUT)])
