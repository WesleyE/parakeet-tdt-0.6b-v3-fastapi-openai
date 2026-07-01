#!/usr/bin/env python3
"""Entry point for the optimized Parakeet v3 server.

Run with::

    python server.py                 # uvicorn defaults
    PARAKEET_USE_GPU=true python server.py
    PARAKEET_PORT=5093 python server.py

Or directly with uvicorn::

    uvicorn parakeet_service.main:app --host 0.0.0.0 --port 5092
"""
from __future__ import annotations
import os

import uvicorn


def main() -> None:
    host = os.getenv("PARAKEET_HOST", "0.0.0.0")
    port = int(os.getenv("PARAKEET_PORT", "5092"))
    workers = int(os.getenv("PARAKEET_UVICORN_WORKERS", "1"))
    log_level = os.getenv("LOG_LEVEL", "info").lower()
    uvicorn.run(
        "parakeet_service.main:app",
        host=host,
        port=port,
        workers=workers,
        log_level=log_level,
        access_log=False,
        # uvicorn's own websocket keepalive ping (independent of any client-side
        # ping) was force-closing the /ws connection whenever the server took
        # >20s to reply during a busy inference/GPU-contended stretch. Streaming
        # mic frames already prove liveness, so disable it.
        ws_ping_interval=None,
        ws_ping_timeout=None,
    )


if __name__ == "__main__":
    main()
