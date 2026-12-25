"""Start a ClauseGuard runner on a free port and talk to it. Standard library only."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PLAYBOOK = REPO / "playbooks" / "indic_legal.yaml"


class HttpError(Exception):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:500]}")
        self.status, self.body = status, body


class Client:
    def __init__(self, base: str):
        self.base = base

    def call(self, method: str, path: str, body: bytes | None = None, content_type: str | None = None):
        request = urllib.request.Request(self.base + path, data=body, method=method)
        if content_type:
            request.add_header("content-type", content_type)
        try:
            with urllib.request.urlopen(request, timeout=3600) as response:
                return json.loads(response.read() or b"null")
        except urllib.error.HTTPError as error:
            raise HttpError(error.code, error.read().decode("utf-8", "replace")) from error

    def get(self, path: str):
        return self.call("GET", path)

    def post_json(self, path: str, value):
        return self.call("POST", path, json.dumps(value).encode(), "application/json")

    def upload(self, path: str, docx: bytes):
        boundary = uuid.uuid4().hex
        body = b"".join([
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="contract40.docx"\r\n\r\n'.encode(),
            docx,
            f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="language"\r\n\r\nen\r\n--{boundary}--\r\n'.encode(),
        ])
        return self.call("POST", path, body, f"multipart/form-data; boundary={boundary}")


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@contextmanager
def runner(binary: Path, model_dir: Path, playbook: Path, device: str, threads: int | None):
    """A ready runner, stopped on the way out whatever happened in between."""
    port = free_port()
    env = os.environ | {
        "BIND_ADDR": f"127.0.0.1:{port}",
        "MODEL_BACKEND": "laya",
        "MODEL_DIR": str(model_dir.resolve()),
        "MODEL_LABEL": "benchmark",
        "MODEL_CHECKPOINT": "multilingual",
        "MODEL_REQUIRED": "true",
        "PLAYBOOK_PATH": str(playbook.resolve()),
        "DEVICE": device,
    }
    env.pop("ENGINE_THREADS", None)
    if threads:
        env["ENGINE_THREADS"] = str(threads)
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen([str(binary.resolve())], env=env, stdout=log, stderr=log)
        try:
            client = Client(f"http://127.0.0.1:{port}")
            deadline = time.monotonic() + 300
            while True:
                if process.poll() is not None or time.monotonic() > deadline:
                    log.seek(0)
                    raise SystemExit(f"{binary} did not start:\n{log.read().decode('utf-8', 'replace')[-3000:]}")
                try:
                    client.get("/ready")
                    break
                except (HttpError, OSError):
                    time.sleep(0.2)
            yield client
        finally:
            process.terminate()
            process.wait(timeout=30)
