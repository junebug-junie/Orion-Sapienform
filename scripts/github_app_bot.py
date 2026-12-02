#!/usr/bin/env python3
"""Give agent sessions their own GitHub identity (a GitHub App), not Juniper's login.

  register   one-time: opens a browser page; Juniper clicks "Create GitHub App".
             Saves app id + private key under ~/.orion/github-app/ (mode 600).
  install    prints the page where the app is installed on this repo.
  token      prints a short-lived (1 h) installation token. Cached until 5 min before expiry.

Used by scripts/gh_shim.sh (installed by scripts/install_gh_shim.sh) so plain `gh` acts as the bot in Claude
sessions, unless the session already has GH_TOKEN or GITHUB_TOKEN (an injected token always wins).
The official Claude app cannot do this: its key stays with Anthropic.

Dependency: PyJWT with crypto (`pip install 'PyJWT[crypto]'`, declared in requirements-dev.txt). It is imported
only when a new token is minted; without it `token` exits 3 and names PyJWT and the interpreter.
Repo: ORION_GITHUB_APP_REPO (owner/name), else the GitHub `origin` remote of the current directory.
Only repos in ORION_GITHUB_APP_REPOS (comma list; default DEFAULT_REPOS below, on purpose) get a token.
These are host-only keys (set in the shell that runs gh), not service .env keys: no .env_example holds
them and the env-sync checks do not cover them. Full list: the header of scripts/gh_shim.sh.
"""
from __future__ import annotations

import argparse, calendar, http.server, json, os, re, subprocess, sys, threading, time, urllib.parse, urllib.request, webbrowser
from pathlib import Path

HOST = os.environ.get("ORION_GITHUB_APP_HOST", "127.0.0.1")  # set to the Tailscale IP when the host is headless
HOME = Path(os.environ.get("ORION_GITHUB_APP_DIR", Path.home() / ".orion" / "github-app"))
# Per-repo token cache. A new file name, not token.json: an older installed copy of this script reads
# token.json as one flat entry, and both must work side by side until scripts/install_gh_shim.sh runs.
APP_JSON, KEY_PEM, CACHE = HOME / "app.json", HOME / "key.pem", HOME / "tokens-by-repo.json"
PORT = int(os.environ.get("ORION_GITHUB_APP_PORT", "48765"))
API = "https://api.github.com"
APP_NAME = os.environ.get("ORION_GITHUB_APP_NAME", "orion-claude")
PERMISSIONS = {"contents": "write", "pull_requests": "write", "issues": "write",
               "actions": "read", "checks": "read", "statuses": "read", "metadata": "read"}


_REMOTE_RE = re.compile(r"github\.com[:/]([^/\s]+)/([^/\s]+?)(?:\.git)?/?$")


def _repo() -> str:
    """owner/name for the installation lookup. Never calls gh: gh is the shim, and the shim calls this."""
    env = os.environ.get("ORION_GITHUB_APP_REPO", "").strip()
    if env:
        return env
    url = subprocess.run(["git", "remote", "get-url", "origin"], capture_output=True, text=True).stdout.strip()
    m = _REMOTE_RE.search(url)
    if not m:
        print(f"github_app_bot: no GitHub origin remote here ({url or 'none'}); set ORION_GITHUB_APP_REPO=owner/name",
              file=sys.stderr)
        raise SystemExit(4)
    return f"{m.group(1)}/{m.group(2)}"


DEFAULT_REPOS = "junebug-junie/Orion-Sapienform"


def _allowed(repo: str) -> bool:
    """Only repos in ORION_GITHUB_APP_REPOS (comma list, default DEFAULT_REPOS) get a bot token."""
    allow = {r.strip().lower() for r in (os.environ.get("ORION_GITHUB_APP_REPOS") or DEFAULT_REPOS).split(",") if r.strip()}
    return repo.lower() in allow


def _jwt_module():
    try:
        import jwt  # PyJWT
    except ImportError:
        print(f"github_app_bot: PyJWT is not installed for {sys.executable}. "
              f"Fix: {sys.executable} -m pip install 'PyJWT[crypto]'", file=sys.stderr)
        raise SystemExit(3)
    return jwt


def _write_private(path: Path, text: str) -> None:
    """Create or replace `path` with mode 600 from the start (never briefly readable by others)."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)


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
    return _jwt_module().encode({"iat": now - 60, "exp": now + 540, "iss": str(app["id"])},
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
                _write_private(KEY_PEM, data["pem"])
                _write_private(APP_JSON, json.dumps({"id": data["id"], "slug": data["slug"]}))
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
    finished = done.wait(600); srv.shutdown()
    if not finished or not APP_JSON.exists():
        print("The browser step did not complete within 10 minutes. Run register again.", file=sys.stderr)
        raise SystemExit(1)
    app = json.loads(APP_JSON.read_text())
    print(f"Created app '{app['slug']}' (id {app['id']}). Key saved to {KEY_PEM}.")
    install()


def install() -> None:
    app = json.loads(APP_JSON.read_text())
    print(f"Install it on the repo here: https://github.com/apps/{app['slug']}/installations/new")


def _expiry_epoch(expires_at: str) -> float:
    """GitHub's UTC timestamp as epoch seconds. calendar.timegm reads it as UTC; mktime would shift it by DST."""
    return float(calendar.timegm(time.strptime(expires_at, "%Y-%m-%dT%H:%M:%SZ")))


def token() -> str:
    """An installation token for the repo (_repo()). The cache holds one entry per repo, so a token minted
    for one repo is never served for another (an installation token covers only its installation)."""
    repo = _repo()
    if not _allowed(repo):
        print(f"github_app_bot: {repo} is not in ORION_GITHUB_APP_REPOS; no bot token for it", file=sys.stderr)
        raise SystemExit(5)
    cache: dict = {}
    if CACHE.exists():
        try:
            cache = json.loads(CACHE.read_text())
        except ValueError:
            cache = {}
        if not isinstance(cache, dict):
            cache = {}
        c = cache.get(repo)
        if isinstance(c, dict) and c.get("token") and c.get("expires_at", 0) - time.time() > 300:
            return c["token"]
    inst = _call("GET", f"/repos/{repo}/installation", token=_app_jwt())
    t = _call("POST", f"/app/installations/{inst['id']}/access_tokens", token=_app_jwt())
    cache = {k: v for k, v in cache.items() if isinstance(v, dict) and v.get("expires_at", 0) > time.time()}
    cache[repo] = {"token": t["token"], "expires_at": _expiry_epoch(t["expires_at"])}
    _write_private(CACHE, json.dumps(cache))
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
