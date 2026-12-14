#!/usr/bin/env python3
"""Lightweight read-only HPC Resource Monitor sidecar (127.0.0.1:11435).

Exposes GET /health with live HPC RAM & CPU load so both HPC and remote Laptops
(over SSH tunnel -L 11435:127.0.0.1:11435) can fail-fast when shared Nextflow pipelines are heavy.
"""

from __future__ import annotations

import json
import os
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from llm_client import check_local_proc_resources

HOST = os.environ.get("HPC_MONITOR_HOST", "127.0.0.1")
PORT = int(os.environ.get("HPC_MONITOR_PORT", "11435"))


class MonitorHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path not in ("/health", "/"):
            self.send_response(404)
            self.end_headers()
            return
        payload = check_local_proc_resources()
        payload["hostname"] = socket.gethostname()
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), MonitorHandler)
    print(f"HPC Resource Monitor listening on http://{HOST}:{PORT}/health", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
