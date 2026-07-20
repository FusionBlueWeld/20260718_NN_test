"""Serve the local viewer and provide a localhost-only retraining API."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import threading
import time
from copy import deepcopy
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from train_models import CONFIG_PATH, DEFAULT_CONFIG, atomic_write_text, merge_config, validate_config


ROOT = Path(__file__).resolve().parent
PROGRESS_PATH = ROOT / "artifacts" / "retrain-status.json"
LOG_PATH = ROOT / "artifacts" / "retrain.log"
TOKEN = secrets.token_urlsafe(24)
STATE_LOCK = threading.Lock()
ACTIVITY_LOCK = threading.Lock()
LAST_ACTIVITY = time.monotonic()
STATE: dict[str, Any] = {
    "status": "idle",
    "stage": -1,
    "totalStages": 24,
    "message": "",
    "startedAt": None,
    "finishedAt": None,
}


def touch_activity() -> None:
    global LAST_ACTIVITY
    with ACTIVITY_LOCK:
        LAST_ACTIVITY = time.monotonic()


def idle_seconds() -> float:
    with ACTIVITY_LOCK:
        return max(0.0, time.monotonic() - LAST_ACTIVITY)


def current_config() -> dict[str, Any]:
    if CONFIG_PATH.exists():
        return validate_config(merge_config(DEFAULT_CONFIG, json.loads(CONFIG_PATH.read_text(encoding="utf-8"))))
    return deepcopy(DEFAULT_CONFIG)


def read_progress() -> dict[str, Any]:
    with STATE_LOCK:
        status = dict(STATE)
    if status["status"] == "running" and PROGRESS_PATH.exists():
        try:
            progress = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
            status.update({key: progress[key] for key in ("status", "stage", "totalStages") if key in progress})
        except (OSError, json.JSONDecodeError):
            pass
    return status


def run_training() -> None:
    command = [
        sys.executable,
        str(ROOT / "train_models.py"),
        "--config",
        str(CONFIG_PATH),
        "--progress",
        str(PROGRESS_PATH),
    ]
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("w", encoding="utf-8") as log:
            process = subprocess.run(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        with STATE_LOCK:
            if process.returncode == 0:
                STATE.update(status="complete", stage=23, message="", finishedAt=datetime.now(timezone.utc).isoformat())
            else:
                STATE.update(
                    status="failed",
                    message=f"training process exited with code {process.returncode}",
                    finishedAt=datetime.now(timezone.utc).isoformat(),
                )
    except Exception as error:  # surfaced through the status endpoint
        with STATE_LOCK:
            STATE.update(status="failed", message=str(error), finishedAt=datetime.now(timezone.utc).isoformat())
    finally:
        touch_activity()


def idle_watchdog(server: ThreadingHTTPServer, idle_timeout: int) -> None:
    if idle_timeout <= 0:
        return
    interval = min(10.0, max(1.0, idle_timeout / 10))
    while True:
        time.sleep(interval)
        with STATE_LOCK:
            training = STATE["status"] == "running"
        if not training and idle_seconds() >= idle_timeout:
            print(f"Idle timeout reached ({idle_timeout} seconds). Shutting down.", flush=True)
            server.shutdown()
            return


class AppHandler(SimpleHTTPRequestHandler):
    server_version = "WeldResponseLocal/1.0"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store" if self.path.startswith("/api/") else "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        super().end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[{self.log_date_time_string()}] {format % args}")

    def send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        touch_activity()
        if self.path == "/api/health":
            server = self.server
            self.send_json({
                "status": "ok",
                "pid": os.getpid(),
                "parentPid": os.getppid(),
                "training": read_progress()["status"],
                "idleTimeoutSeconds": getattr(server, "idle_timeout", 0),
                "idleSeconds": round(idle_seconds(), 3),
            })
            return
        if self.path == "/api/config":
            self.send_json({"config": current_config(), "training": read_progress(), "token": TOKEN})
            return
        if self.path == "/api/retrain/status":
            self.send_json(read_progress())
            return
        if self.path == "/":
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/app/index.html")
            self.end_headers()
            return
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        touch_activity()
        if self.path != "/api/retrain":
            self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        if self.headers.get("X-Retrain-Token") != TOKEN:
            self.send_json({"error": "invalid retraining token"}, HTTPStatus.FORBIDDEN)
            return
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip()
        if content_type != "application/json":
            self.send_json({"error": "Content-Type must be application/json"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        with STATE_LOCK:
            if STATE["status"] == "running":
                self.send_json({"error": "training is already running"}, HTTPStatus.CONFLICT)
                return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 64_000:
                raise ValueError("invalid request size")
            requested = json.loads(self.rfile.read(length).decode("utf-8"))
            config = validate_config(merge_config(DEFAULT_CONFIG, requested))
            atomic_write_text(CONFIG_PATH, json.dumps(config, ensure_ascii=False, indent=2) + "\n")
            if PROGRESS_PATH.exists():
                PROGRESS_PATH.unlink()
            with STATE_LOCK:
                STATE.update(
                    status="running",
                    stage=-1,
                    totalStages=24,
                    message="",
                    startedAt=datetime.now(timezone.utc).isoformat(),
                    finishedAt=None,
                )
            threading.Thread(target=run_training, name="model-retraining", daemon=True).start()
            self.send_json({"status": "started"}, HTTPStatus.ACCEPTED)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)


def resolve_pid_file(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def remove_own_pid_file(path: Path) -> None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if int(payload.get("pid", -1)) == os.getpid():
            path.unlink(missing_ok=True)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8799)
    parser.add_argument("--idle-timeout", type=int, default=7200, help="idle shutdown seconds; 0 disables")
    parser.add_argument("--pid-file", type=Path, default=Path(".run/server.pid.json"))
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost"}:
        raise ValueError("serve_app.py only permits a loopback host")
    if not 0 <= args.idle_timeout <= 7 * 24 * 60 * 60:
        raise ValueError("idle-timeout must be between 0 and 604800 seconds")

    pid_file = resolve_pid_file(args.pid_file)
    server = ThreadingHTTPServer((args.host, args.port), AppHandler)
    server.idle_timeout = args.idle_timeout  # type: ignore[attr-defined]
    started_at = datetime.now(timezone.utc).isoformat()
    atomic_write_text(pid_file, json.dumps({
        "pid": os.getpid(),
        "parentPid": os.getppid(),
        "startedAt": started_at,
        "repoRoot": str(ROOT),
        "host": args.host,
        "port": args.port,
        "idleTimeoutSeconds": args.idle_timeout,
    }, ensure_ascii=False, indent=2) + "\n")
    touch_activity()
    threading.Thread(
        target=idle_watchdog,
        args=(server, args.idle_timeout),
        name="idle-shutdown-watchdog",
        daemon=True,
    ).start()
    print(f"Weld Response Space: http://{args.host}:{args.port}/app/index.html", flush=True)
    if args.idle_timeout:
        print(f"Automatic shutdown after {args.idle_timeout} idle seconds.", flush=True)
    print("Use script\\stop.bat to stop explicitly.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        remove_own_pid_file(pid_file)


if __name__ == "__main__":
    main()
