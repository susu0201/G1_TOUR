"""Zero-PyTorch Silero-VAD v5 ONNX wrapper for Orin NX onboard speech verification and streaming endpointing.

Degrades gracefully when `onnxruntime` or the local `.onnx` file is unavailable so unit tests and
minimal environments never break.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
import struct
from typing import Any, Deque, Optional

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore


def _find_silero_onnx_path(explicit_path: Optional[str | Path] = None) -> Optional[Path]:
    cands: list[Path] = []
    if explicit_path:
        cands.append(Path(explicit_path))
    env_p = os.environ.get("SILERO_VAD_ONNX_PATH", "").strip()
    if env_p:
        cands.append(Path(env_p))
    here = Path(__file__).resolve()
    cands.append(here.parent / "assets" / "silero_vad.onnx")
    for parent in here.parents:
        cands.append(parent / "models" / "silero_vad" / "silero_vad.onnx")
    cands.append(Path.cwd() / "models" / "silero_vad" / "silero_vad.onnx")
    for p in cands:
        try:
            if p.is_file() and p.stat().st_size > 100_000:
                return p
        except OSError:
            continue
    return None


@dataclass
class SileroSpeechReport:
    max_prob: float
    mean_top_prob: float
    active_ms: float
    active_ratio: float
    is_speech: bool
    used_onnx: bool


class SileroVadOnnx:
    """Lightweight CPU ONNX Runtime wrapper supporting Silero-VAD v5 (state) and v4 (h/c) models."""

    SAMPLE_RATE = 16000
    WINDOW_SAMPLES = 512  # 32ms @ 16kHz
    CONTEXT_SAMPLES = 64  # v5 lookback context

    def __init__(self, model_path: Optional[str | Path] = None) -> None:
        self.model_path: Optional[Path] = _find_silero_onnx_path(model_path)
        self._session: Any = None
        self._is_v5: bool = True
        self._init_error: str = ""
        self._load_session()

    @property
    def available(self) -> bool:
        return self._session is not None and np is not None

    def _load_session(self) -> None:
        if self.model_path is None or np is None:
            return
        try:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            sess = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            in_names = {i.name for i in sess.get_inputs()}
            self._is_v5 = "state" in in_names
            self._session = sess
        except Exception as exc:  # pragma: no cover
            self._init_error = str(exc)
            self._session = None

    def new_state(self) -> dict[str, Any]:
        if np is None:
            return {"context": None, "state": None, "h": None, "c": None}
        if self._is_v5:
            return {
                "context": np.zeros((1, self.CONTEXT_SAMPLES), dtype=np.float32),
                "state": np.zeros((2, 1, 128), dtype=np.float32),
            }
        return {
            "h": np.zeros((2, 1, 64), dtype=np.float32),
            "c": np.zeros((2, 1, 64), dtype=np.float32),
        }

    def step_chunk_float(self, chunk_512: Any, state: dict[str, Any]) -> float:
        """Score a single 512-sample float32 frame in [-1, 1] and update `state` in place."""
        if not self.available or self._session is None or np is None:
            return 1.0
        x = np.asarray(chunk_512, dtype=np.float32).reshape(1, -1)
        if x.shape[1] < self.WINDOW_SAMPLES:
            pad = np.zeros((1, self.WINDOW_SAMPLES - x.shape[1]), dtype=np.float32)
            x = np.concatenate([x, pad], axis=1)
        elif x.shape[1] > self.WINDOW_SAMPLES:
            x = x[:, : self.WINDOW_SAMPLES]

        sr = np.array(self.SAMPLE_RATE, dtype=np.int64)
        if self._is_v5:
            ctx = state.get("context")
            if ctx is None:
                ctx = np.zeros((1, self.CONTEXT_SAMPLES), dtype=np.float32)
            st = state.get("state")
            if st is None:
                st = np.zeros((2, 1, 128), dtype=np.float32)
            x_in = np.concatenate([ctx, x], axis=1)
            out, st_next = self._session.run(None, {"input": x_in, "state": st, "sr": sr})
            state["context"] = x[:, -self.CONTEXT_SAMPLES :]
            state["state"] = st_next
            return float(np.asarray(out).reshape(-1)[0])

        h = state.get("h")
        c = state.get("c")
        sr_v4 = np.array([self.SAMPLE_RATE], dtype=np.int64)
        out, h_n, c_n = self._session.run(None, {"input": x, "h": h, "c": c, "sr": sr_v4})
        state["h"] = h_n
        state["c"] = c_n
        return float(np.asarray(out).reshape(-1)[0])

    def score_pcm16_16k(
        self,
        pcm_bytes: bytes,
        *,
        speech_thresh: float = 0.50,
        min_active_ms: float = 96.0,
    ) -> SileroSpeechReport:
        """Evaluate complete 16kHz mono PCM16 bytes using Silero-VAD ONNX."""
        n_samples = len(pcm_bytes) // 2
        dur_ms = (n_samples / float(self.SAMPLE_RATE)) * 1000.0
        if n_samples == 0:
            return SileroSpeechReport(0.0, 0.0, 0.0, 0.0, False, used_onnx=self.available)
        if not self.available or np is None:
            return SileroSpeechReport(
                max_prob=1.0,
                mean_top_prob=1.0,
                active_ms=dur_ms,
                active_ratio=1.0,
                is_speech=True,
                used_onnx=False,
            )

        arr = np.frombuffer(pcm_bytes[: n_samples * 2], dtype="<i2").astype(np.float32) / 32768.0
        # Lift quiet far-field speech into Silero's dynamic range while keeping ultra-quiet silence floor un-boosted
        peak = float(np.max(np.abs(arr)))
        if peak >= (40.0 / 32768.0) and peak < 0.5:
            arr = arr * (0.5 / peak)
        # Pad short edge only at the tail so every sample is scored
        rem = arr.shape[0] % self.WINDOW_SAMPLES
        if rem != 0:
            arr = np.concatenate([arr, np.zeros(self.WINDOW_SAMPLES - rem, dtype=np.float32)])

        state = self.new_state()
        probs: list[float] = []
        for idx in range(0, arr.shape[0], self.WINDOW_SAMPLES):
            probs.append(self.step_chunk_float(arr[idx : idx + self.WINDOW_SAMPLES], state))

        if not probs:
            return SileroSpeechReport(0.0, 0.0, 0.0, 0.0, False, used_onnx=True)

        p_arr = np.asarray(probs, dtype=np.float32)
        max_p = float(np.max(p_arr))
        top_k = max(1, int(np.ceil(p_arr.size * 0.25)))
        mean_top = float(np.mean(np.sort(p_arr)[-top_k:]))
        active_frames = int(np.sum(p_arr >= float(speech_thresh)))
        active_ms = active_frames * (self.WINDOW_SAMPLES / float(self.SAMPLE_RATE)) * 1000.0
        active_ratio = active_frames / float(p_arr.size)
        is_speech = (max_p >= float(speech_thresh)) and (active_ms >= float(min_active_ms))
        return SileroSpeechReport(
            max_prob=round(max_p, 4),
            mean_top_prob=round(mean_top, 4),
            active_ms=round(active_ms, 1),
            active_ratio=round(active_ratio, 3),
            is_speech=bool(is_speech),
            used_onnx=True,
        )
