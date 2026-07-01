"""Streaming ASR websocket for the v3 service.

Ported from the v2 NeMo service's `/ws`, but rebuilt on v3's per-connection,
in-memory path: no global queue/condition/results, no temp files. Each flushed
utterance goes straight to `app.state.worker.submit(np.ndarray, model)`.

Protocol
--------
Client -> server: raw binary frames, int16 PCM, mono, 16 kHz.
Server -> client (JSON):
  {"type": "queued", "index": <int>}                       # utterance segmented
  {"type": "final",  "index": <int>, "text": <str>,
                     "duration_ms": <int>, "timestamps": [...]}  # transcript
  {"type": "error",  "message": <str>}                     # fatal (e.g. no VAD)
"""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from .config import DEFAULT_MODEL, logger
from .routes import _extract
from .streaming_vad import StreamingVAD

router = APIRouter()

_STOP = object()  # sentinel: producer -> consumer "no more utterances"


@router.websocket("/ws")
async def ws_asr(ws: WebSocket) -> None:
    await ws.accept()

    try:
        vad = StreamingVAD()
    except RuntimeError as exc:
        await ws.send_json({"type": "error", "message": str(exc)})
        await ws.close()
        return

    worker = ws.app.state.worker
    model = DEFAULT_MODEL
    queue: asyncio.Queue = asyncio.Queue()
    # producer() and consumer() both send on this socket concurrently; Starlette's
    # WebSocket.send isn't safe for concurrent callers, so serialize with a lock.
    send_lock = asyncio.Lock()

    async def producer() -> None:
        """Receive frames, segment via VAD, enqueue completed utterances."""
        try:
            while True:
                frame = await ws.receive_bytes()
                for utt in vad.feed(frame):
                    await queue.put(utt)
                    async with send_lock:
                        await ws.send_json({"type": "queued", "index": utt.index})
        except WebSocketDisconnect:
            pass
        finally:
            tail = vad.flush_final()  # drain any trailing buffered speech
            if tail is not None:
                await queue.put(tail)
            await queue.put(_STOP)

    async def consumer() -> None:
        """Transcribe utterances in order and stream results back."""
        while True:
            utt = await queue.get()
            if utt is _STOP:
                return
            try:
                result = await worker.submit(utt.wav, model)
            except Exception:
                logger.exception(
                    "streaming transcription failed (index=%d)", utt.index
                )
                continue
            payload = _extract(result)
            try:
                async with send_lock:
                    await ws.send_json(
                        {
                            "type": "final",
                            "index": utt.index,
                            "text": payload["text"],
                            "duration_ms": utt.duration_ms,
                            "timestamps": payload["timestamps"],
                        }
                    )
            except (WebSocketDisconnect, RuntimeError):
                # Client gone; stop trying to send.
                return

    await asyncio.gather(producer(), consumer())
