"""Public sample-collection site. Serves ONLY the files listed below and saves uploaded rounds (hand landmarks, no video) to data/friends/.
  .venv/bin/python scripts/host_server.py                          # http://localhost:8080
  cloudflared tunnel --url http://localhost:8080 --no-autoupdate   # public https link (works while both keep running)
data/friends/ is kept apart from data/live/ so it stays an unseen test set. Score it with scripts/score_friends.py."""
import gzip, json, re, secrets, sys, threading, time
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent.parent; WEB = BASE / "web"; OUT = BASE / "data" / "friends"; PORT = 8080
JS, HTML = "text/javascript", "text/html; charset=utf-8"
FILES = {"/": ("collect.html", HTML), "/play": ("index.html", HTML), "/collect.js": ("collect.js", JS), "/app.js": ("app.js", JS), "/core.js": ("core.js", JS), "/model.json": ("model.json", "application/json"),
         "/hand_landmarker.task": ("hand_landmarker.task", "application/octet-stream"), "/vendor/vision_bundle.mjs": ("vendor/vision_bundle.mjs", JS)}
for n in ("vision_wasm_internal", "vision_wasm_nosimd_internal"):
    FILES[f"/vendor/wasm/{n}.js"] = (f"vendor/wasm/{n}.js", JS); FILES[f"/vendor/wasm/{n}.wasm"] = (f"vendor/wasm/{n}.wasm", "application/wasm")
CACHE = {u: (lambda b: (b, gzip.compress(b, 6)))((WEB / f).read_bytes()) for u, (f, _) in FILES.items()}
LABELS = {"ROCK", "PAPER", "SCISSORS"}; MAX_BODY, MAX_FILES, PER_MIN = 1_500_000, 5000, 60
hits, lock = defaultdict(deque), threading.Lock()


def parse(d):
    """Validate one round; raises on anything unexpected."""
    n = len(d["t"]); assert 30 < n <= 1500 and len(d["lm"]) == n and d["label"] in LABELS and d["predicted"] in LABELS | {""} and re.fullmatch(r"[0-9a-f]{8}", d["session"])
    t = np.array(d["t"], np.float64); lm = np.stack([np.full((21, 3), np.nan, np.float32) if f is None else np.array(f, np.float32).reshape(21, 3) for f in d["lm"]])
    ti, ci = int(d["throw_idx"]), int(d["commit_idx"]); assert np.isfinite(t).all() and (np.diff(t) >= 0).all() and t[-1] - t[0] < 120 and 0 <= ti <= ci < n
    ok = np.isfinite(lm[:, 0, 0]); assert ok.mean() > 0.5 and np.isfinite(lm[ok]).all() and np.abs(lm[ok]).max() < 10
    return dict(lm=lm, t=t, fps=float(d["fps"]), label=d["label"], throw_idx=ti, commit_idx=ci, predicted=d["predicted"], conf=float(d["conf"]), ms=float(d["ms"]),
                session=d["session"], nickname=re.sub(r"[^\w .-]", "", str(d.get("nickname", "")))[:20], device="phone" if d.get("device") == "phone" else "computer")


class H(BaseHTTPRequestHandler):
    server_version = "rps"; sys_version = ""; timeout = 30
    def log_message(self, *a): pass

    def send(self, code, body, ctype="application/json", extra=()):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.send_header("X-Content-Type-Options", "nosniff"); self.send_header("Referrer-Policy", "no-referrer")
        for k, v in extra: self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD": self.wfile.write(body)

    def do_GET(self):
        u = self.path.split("?")[0]
        if u not in FILES: return self.send(404, b"Not found", "text/plain")
        raw, gz = CACHE[u]; z = "gzip" in self.headers.get("Accept-Encoding", ""); big = u.startswith("/vendor") or u.endswith(".task")
        self.send(200, gz if z else raw, FILES[u][1], [("Cache-Control", "public, max-age=86400" if big else "no-cache"), ("Vary", "Accept-Encoding")] + ([("Content-Encoding", "gzip")] if z else []))
    do_HEAD = do_GET

    def do_POST(self):
        self.close_connection = True; ip = self.headers.get("CF-Connecting-IP", self.client_address[0]); now = time.time()      # address: rate limit in memory only, never saved
        with lock:
            q = hits[ip]
            while q and now - q[0] > 60: q.popleft()
            if len(q) >= PER_MIN: return self.send(429, b"{}")
            q.append(now)
        try:
            size = int(self.headers.get("Content-Length", 0)); assert 0 < size <= MAX_BODY; d = json.loads(self.rfile.read(size))
            if self.path == "/api/round":
                r = parse(d)
                if len(list(OUT.glob("*.npz"))) >= MAX_FILES: return self.send(507, b"{}")
                rid = secrets.token_hex(6); f = OUT / f"{r['label']}_{time.strftime('%Y%m%d_%H%M%S')}_{r['session']}_{rid}.npz"; np.savez_compressed(f, **r)
                print(f"{time.strftime('%H:%M:%S')} {r['nickname'] or r['session']} ({r['device']}, {r['fps']:.0f} fps): asked {r['label']}, model said {r['predicted'] or 'nothing'}", flush=True)
                return self.send(200, json.dumps({"id": rid}).encode())
            if self.path == "/api/discard":
                assert re.fullmatch(r"[0-9a-f]{12}", d["id"]) and re.fullmatch(r"[0-9a-f]{8}", d["session"])
                for f in OUT.glob(f"*_{d['session']}_{d['id']}.npz"): f.rename(OUT / "discarded" / f.name); print("  that round was discarded by the player", flush=True)
                return self.send(200, b"{}")
            self.send(404, b"{}")
        except (AssertionError, KeyError, ValueError, TypeError): self.send(400, b"{}")


if __name__ == "__main__":
    if len(sys.argv) > 1: OUT = Path(sys.argv[1])                # other folder (used for testing)
    (OUT / "discarded").mkdir(parents=True, exist_ok=True)
    print(f"http://localhost:{PORT}  -> saving rounds to {OUT}", flush=True); ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
