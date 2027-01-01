"""Serve the phone demo over HTTPS on your Wi-Fi (phone cameras only work on https).
  .venv/bin/python scripts/serve_web.py          then open the printed https://<ip>:8443 on your phone (same Wi-Fi)
The first visit shows a certificate warning: it is your own self-signed certificate -> Advanced -> continue."""
import http.server, ssl, socket, subprocess, sys
from functools import partial
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"; CERT = WEB / ".certs"; PORT = 8443


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try: s.connect(("10.255.255.255", 1)); return s.getsockname()[0]
    except OSError: return "127.0.0.1"
    finally: s.close()


class H(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm", ".task": "application/octet-stream"}
    def end_headers(self): self.send_header("Cache-Control", "no-store"); super().end_headers()
    def log_message(self, *a): pass


ip = lan_ip(); CERT.mkdir(exist_ok=True); crt, key = CERT / f"{ip}.crt", CERT / f"{ip}.key"
if not crt.exists():
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "30", "-keyout", str(key), "-out", str(crt), "-subj", "/CN=rps-demo",
                    "-addext", f"subjectAltName=IP:{ip},DNS:localhost,IP:127.0.0.1"], check=True, capture_output=True)
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); ctx.load_cert_chain(crt, key)
srv = http.server.ThreadingHTTPServer(("0.0.0.0", PORT), partial(H, directory=str(WEB))); srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
print(f"\n  Phone demo:  https://{ip}:{PORT}\n  (same Wi-Fi as this Mac; accept the certificate warning once; Ctrl+C to stop)\n"); 
try: srv.serve_forever()
except KeyboardInterrupt: sys.exit(0)
