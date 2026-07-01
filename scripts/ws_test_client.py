#!/usr/bin/env python3
"""Manual end-to-end test client for the streaming /ws endpoint.

Loads a 16 kHz mono WAV, streams it as ~32 ms int16 PCM frames in real-time,
and prints every JSON message the server sends back (queued acks + final
transcripts).

Usage:
    python scripts/ws_test_client.py --wav sample_16k_mono.wav
    python scripts/ws_test_client.py --wav x.wav --url ws://localhost:8000/ws

Requires: websockets, numpy  (pip install websockets numpy)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import wave

import numpy as np

try:
    import websockets
except ImportError:  # pragma: no cover
    raise SystemExit("Install the client dep: pip install websockets")

SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 512           # 32 ms @ 16 kHz
FRAME_INTERVAL = WINDOW_SAMPLES / SAMPLE_RATE  # seconds


def load_wav_int16(path: str) -> np.ndarray:
    """Read a 16 kHz mono PCM16 WAV into an int16 ndarray."""
    with wave.open(path, "rb") as wf:
        ch, width, sr, n = (
            wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        )
        raw = wf.readframes(n)
    if width != 2:
        raise SystemExit(f"Expected 16-bit PCM WAV, got sampwidth={width}")
    data = np.frombuffer(raw, dtype=np.int16)
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1).astype(np.int16)
    if sr != SAMPLE_RATE:
        raise SystemExit(f"Expected {SAMPLE_RATE} Hz WAV, got {sr} Hz (resample first)")
    return data


async def run(url: str, wav_path: str, realtime: bool, grace: float) -> None:
    samples = load_wav_int16(wav_path)
    print(f"loaded {samples.size} samples ({samples.size / SAMPLE_RATE:.2f}s)")

    async with websockets.connect(url, max_size=None) as ws:
        async def sender() -> None:
            for start in range(0, samples.size, WINDOW_SAMPLES):
                frame = samples[start:start + WINDOW_SAMPLES]
                await ws.send(frame.tobytes())
                if realtime:
                    await asyncio.sleep(FRAME_INTERVAL)
            # Give the server time to flush + transcribe the final utterance.
            await asyncio.sleep(grace)
            await ws.close()

        async def receiver() -> None:
            try:
                async for msg in ws:
                    obj = json.loads(msg)
                    if obj.get("type") == "final":
                        print(
                            f"[final #{obj['index']}] "
                            f"({obj['duration_ms']}ms) {obj['text']!r}"
                        )
                    else:
                        print(obj)
            except websockets.ConnectionClosed:
                pass

        await asyncio.gather(sender(), receiver())
    print("done.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wav", required=True, help="16 kHz mono PCM16 WAV file")
    ap.add_argument("--url", default="ws://localhost:8000/ws")
    ap.add_argument(
        "--no-realtime", action="store_true",
        help="send frames as fast as possible instead of pacing at 32 ms",
    )
    ap.add_argument(
        "--grace", type=float, default=5.0,
        help="seconds to wait after the last frame for trailing transcripts",
    )
    args = ap.parse_args()
    asyncio.run(run(args.url, args.wav, realtime=not args.no_realtime, grace=args.grace))


if __name__ == "__main__":
    main()
