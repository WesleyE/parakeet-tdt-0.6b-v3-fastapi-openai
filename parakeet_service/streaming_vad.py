"""Real-time VAD segmentation for the streaming websocket.

Ported from the v2 NeMo service's `StreamingVAD`, but adapted to the v3 ONNX
stack: it keeps audio in-memory as float32 (no temp WAV files, no torch) and
emits `np.ndarray` utterances that go straight into `InferencePool.submit`.

Feed successive PCM frames (16 kHz, int16, mono) via `feed()`; it returns a
list of completed `Utterance`s whenever Silero VAD detects end-of-speech
(trailing silence >= VAD_MIN_SILENCE_MS) or the VAD_MAX_SPEECH_MS cap trips.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .chunker import _get_vad
from .config import (
    TARGET_SR,
    VAD_THRESHOLD,
    VAD_MIN_SILENCE_MS,
    VAD_SPEECH_PAD_MS,
    VAD_MAX_SPEECH_MS,
    logger,
)

# Silero v6 requires exactly 512-sample windows at 16 kHz (= 32 ms).
WINDOW_SAMPLES = 512
WINDOW_MS = int(WINDOW_SAMPLES / TARGET_SR * 1000)  # 32

# How many idle (pre-speech) windows to retain as lead-in once speech starts.
# Keeps a short pre-roll without letting the buffer grow unbounded while idle.
PRE_ROLL_WINDOWS = max(1, VAD_SPEECH_PAD_MS // WINDOW_MS)


@dataclass
class Utterance:
    """A completed speech segment ready for transcription."""
    wav: np.ndarray       # float32 mono @ TARGET_SR, range [-1, 1]
    index: int            # 1-based, monotonically increasing per connection
    duration_ms: int      # buffered length when flushed


class StreamingVAD:
    """Stateful per-connection VAD segmenter."""

    def __init__(self) -> None:
        model = _get_vad()
        if isinstance(model, str):  # "energy" fallback => silero unavailable
            raise RuntimeError(
                "Streaming requires Silero VAD (ONNX); it failed to load. "
                "Ensure `silero-vad` is installed."
            )
        from silero_vad import VADIterator  # local import keeps module light

        self.vad = VADIterator(
            model,
            sampling_rate=TARGET_SR,
            threshold=VAD_THRESHOLD,
            min_silence_duration_ms=VAD_MIN_SILENCE_MS,
            speech_pad_ms=VAD_SPEECH_PAD_MS,
        )
        self._buffer: List[np.ndarray] = []          # float32 windows
        self._residual = np.empty(0, dtype=np.float32)  # carry-over < 1 window
        self.speech_ms = 0
        self.index = 0
        logger.debug("StreamingVAD initialised")

    def feed(self, frame_bytes: bytes) -> List[Utterance]:
        """Process an int16 PCM frame; return any completed utterances."""
        out: List[Utterance] = []
        pcm = np.frombuffer(frame_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if self._residual.size:
            pcm = np.concatenate((self._residual, pcm))

        n_windows = pcm.size // WINDOW_SAMPLES
        for i in range(n_windows):
            window = pcm[i * WINDOW_SAMPLES:(i + 1) * WINDOW_SAMPLES]
            event = self.vad(window, return_seconds=False)
            self._buffer.append(window)

            if self.vad.triggered:
                # Only count time toward the max-utterance cap once speech has
                # actually started -- otherwise idle silence alone trips it.
                self.speech_ms += WINDOW_MS
            elif len(self._buffer) > PRE_ROLL_WINDOWS:
                # No speech yet: cap the pre-roll instead of buffering forever.
                self._buffer.pop(0)

            if event and event.get("end"):
                utt = self._flush()
                if utt:
                    out.append(utt)
            elif self.speech_ms >= VAD_MAX_SPEECH_MS:
                utt = self._flush()
                if utt:
                    out.append(utt)

        # Keep leftover samples (< 1 window) for the next frame.
        self._residual = pcm[n_windows * WINDOW_SAMPLES:].copy()
        return out

    def flush_final(self) -> Optional[Utterance]:
        """Drain any buffered audio (e.g. on disconnect/end-of-stream)."""
        return self._flush()

    def _flush(self) -> Optional[Utterance]:
        if not self._buffer:
            return None
        wav = np.concatenate(self._buffer)
        self._buffer = []
        duration_ms = self.speech_ms
        self.speech_ms = 0
        self.vad.reset_states()
        self.index += 1
        return Utterance(wav=wav, index=self.index, duration_ms=duration_ms)
