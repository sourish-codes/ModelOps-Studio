"""Local launcher: only open browser after this server owns its port."""

import argparse
from pathlib import Path
import os
import threading
import webbrowser
import time
import uvicorn
from .security import local_tokens
from .main import create_app, APP_ROOT


def open_when_started(server, url, token, timeout=40, opener=webbrowser.open):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not server.should_exit:
        if server.started:
            opener(f"{url}/#token={token}")
            return True
        time.sleep(0.1)
    return False


def main():
    p = argparse.ArgumentParser(description="Launch ModelOps Studio")
    p.add_argument("--host", default=os.getenv("MODELOPS_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.getenv("MODELOPS_PORT", "8009")))
    p.add_argument("--data-dir", default=os.getenv("MODELOPS_DATA_DIR", str(APP_ROOT / "data")))
    p.add_argument("--open-browser", action="store_true")
    args = p.parse_args()
    if not 1 <= args.port <= 65535:
        p.error("Invalid port")
    if args.open_browser and args.host not in ("127.0.0.1", "localhost", "::1"):
        p.error("--open-browser requires loopback host")
    root = Path(args.data_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    app = create_app(root)
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, access_log=False))
    if args.open_browser:
        token = local_tokens(root)["admin"]
        host = "[::1]" if args.host == "::1" else args.host
        threading.Thread(
            target=open_when_started, args=(server, f"http://{host}:{args.port}", token), daemon=True
        ).start()
    print("ModelOps Studio local access tokens are in the runtime data directory. Do not share them.")
    server.run()


if __name__ == "__main__":
    main()
