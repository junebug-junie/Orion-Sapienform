#!/usr/bin/env python3
"""Give agent sessions their own GitHub identity (a GitHub App), not Juniper's login.

  register   one-time: opens a browser page; Juniper clicks "Create GitHub App".
             Saves app id + private key under ~/.orion/github-app/ (mode 600).
  install    prints the page where the app is installed on this repo.
  token      prints a short-lived (1 h) installation token. Cached until 5 min before expiry.

Used by scripts/gh_shim.sh (installed by scripts/install_gh_shim.sh) so plain `gh` acts as the bot in Claude sessions.
The official Claude app cannot do this: its key stays with Anthropic.
"""
from __future__ import annotations

import argparse, http.server, json, os, subprocess, sys, threading, time, urllib.parse, urllib.request, webbrowser
from pathlib import Path

import jwt  # PyJWT

HOST = os.environ.get("ORION_GITHUB_APP_HOST", "127.0.0.1")  # set to the Tailscale IP when the host is headless
HOME = Path(os.environ.get("ORION_GITHUB_APP_DIR", Path.home() / ".orion" / "github-app"))
APP_JSON, KEY_PEM, CACHE = HOME / "app.json", HOME / "key.pem", HOME / "token.json"
PORT = int(os.environ.get("ORION_GITHUB_APP_PORT", "48765"))
API = "https://api.github.com"
APP_NAME = os.environ.get("ORION_GITHUB_APP_NAME", "orion-claude")
PERMISSIONS = {"contents": "write", "pull_requests": "write", "issues": "write",
               "actions": "read", "checks": "read", "statuses": "read", "metadata": "read"}


def _repo() -> str:
    out = subprocess.run(["gh", "repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner"],
                         capture_output=True, text=True, check=True).stdout.strip()
    return out


def _call(method: str, path: str, token: str | None = None, body: dict | None = None) -> dict:
    req = urllib.request.Request(API + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None)
    req.add_header("Accept", "application/vnd.github+json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read() or b"{}")


def _app_jwt() -> str:
    app = json.loads(APP_JSON.read_text())
    now = int(time.time())
    return jwt.encode({"iat": now - 60, "exp": now + 540, "iss": str(app["id"])},
                      KEY_PEM.read_text(), algorithm="RS256")


def register() -> None:
    manifest = {"name": APP_NAME, "url": "https://github.com/junebug-junie/Orion-Sapienform",
                "redirect_url": f"http://{HOST}:{PORT}/callback", "public": False,
                "default_permissions": PERMISSIONS, "hook_attributes": {"active": False, "url": "https://example.invalid"}}
    page = ("<html><body><form id=f method=post action='https://github.com/settings/apps/new'>"
            f"<input type=hidden name=manifest value='{json.dumps(manifest).replace(chr(39), '&#39;')}'>"
            "</form><p>Sending you to GitHub...</p><script>f.submit()</script></body></html>")
    done = threading.Event()

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            if u.path == "/callback":
                code = urllib.parse.parse_qs(u.query)["code"][0]
                data = _call("POST", f"/app-manifests/{code}/conversions")
                HOME.mkdir(parents=True, exist_ok=True)
                KEY_PEM.write_text(data["pem"]); KEY_PEM.chmod(0o600)
                APP_JSON.write_text(json.dumps({"id": data["id"], "slug": data["slug"]})); APP_JSON.chmod(0o600)
                self.send_response(200); self.end_headers()
                self.wfile.write(b"App created. Return to the terminal.")
                done.set()
            else:
                self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers()
                self.wfile.write(page.encode())

    srv = http.server.HTTPServer((HOST, PORT), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://{HOST}:{PORT}/"
    print(f"Open {url} and click 'Create GitHub App'.")
    webbrowser.open(url)
    done.wait(600); srv.shutdown()
    app = json.loads(APP_JSON.read_text())
    print(f"Created app '{app['slug']}' (id {app['id']}). Key saved to {KEY_PEM}.")
    install()


def install() -> None:
    app = json.loads(APP_JSON.read_text())
    print(f"Install it on the repo here: https://github.com/apps/{app['slug']}/installations/new")


def token() -> str:
    if CACHE.exists():
        c = json.loads(CACHE.read_text())
        if c["expires_at"] - time.time() > 300:
            return c["token"]
    inst = _call("GET", f"/repos/{_repo()}/installation", token=_app_jwt())
    t = _call("POST", f"/app/installations/{inst['id']}/access_tokens", token=_app_jwt())
    exp = time.mktime(time.strptime(t["expires_at"], "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
    CACHE.write_text(json.dumps({"token": t["token"], "expires_at": exp})); CACHE.chmod(0o600)
    return t["token"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["register", "install", "token"])
    a = p.parse_args()
    if a.cmd != "register" and not APP_JSON.exists():
        print("No app yet. Run: python3 scripts/github_app_bot.py register", file=sys.stderr); return 2
    {"register": register, "install": install, "token": lambda: print(token())}[a.cmd]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
