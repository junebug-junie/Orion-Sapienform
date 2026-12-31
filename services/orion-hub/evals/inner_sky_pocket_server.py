#!/usr/bin/env python3
"""Isolated Inner Sky pocket browser smoke server. No Hub workers, no database.

Serves the real Hub template and static files only. The browser eval mocks every /api/ call.
Bind loopback; never deploy this eval server.
"""
from pathlib import Path
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18099)
    args = parser.parse_args()
    hub = Path(__file__).resolve().parents[1]
    import uvicorn
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse
    from fastapi.staticfiles import StaticFiles
    from jinja2 import Environment, FileSystemLoader
    app = FastAPI()
    app.mount('/static', StaticFiles(directory=hub / 'static'))

    @app.get('/', response_class=HTMLResponse)
    def index():
        return Environment(loader=FileSystemLoader(hub / 'templates')).get_template('index.html').render(
            HUB_UI_ASSET_VERSION='sky-pocket-eval', NOTIFY_TOAST_SECONDS='8',
            HUB_CFG='{"apiBaseOverride":"","wsBaseOverride":""}',
            HUB_AUTONOMY_SUBJECT_DISPLAY='Orion', HUB_MEMORY_STORE_BANNER_CLASS='hidden',
            HUB_MEMORY_STORE_READY='false',
        )

    uvicorn.run(app, host='127.0.0.1', port=args.port, access_log=False)


if __name__ == '__main__':
    main()
