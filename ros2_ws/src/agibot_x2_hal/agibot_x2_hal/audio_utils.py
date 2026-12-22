"""Audio WAV -> 16kHz mono S16_LE PCM conversion helper (NumPy primary, minimal stdlib fallback)."""

from __future__ import annotations

import io
import struct
import wave

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore


def wav_bytes_to_pcm16k(wav_bytes: bytes) -> bytes:
    """Decode WAV bytes and convert/resample to mono 16kHz 16-bit little-endian PCM."""
    if not wav_bytes:
        return b""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if not raw or n_frames <= 0:
        return b""

    if np is not None:
        if sampwidth == 2:
            pcm = np.frombuffer(raw, dtype="<i2").astype(np.float64)
        elif sampwidth == 1:
            pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) * 256.0
        elif sampwidth == 4:
            pcm = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 65536.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

        if n_channels > 1:
            usable = (len(pcm) // n_channels) * n_channels
            pcm = pcm[:usable].reshape(-1, n_channels).mean(axis=1)

        if sample_rate != 16000 and len(pcm) > 1:
            out_len = max(1, int(round(len(pcm) * 16000.0 / float(sample_rate))))
            x_old = np.arange(len(pcm), dtype=np.float64)
            x_new = np.linspace(0.0, float(len(pcm) - 1), out_len, dtype=np.float64)
            pcm = np.interp(x_new, x_old, pcm)

        return np.clip(np.rint(pcm), -32768, 32767).astype("<i2").tobytes()

    # Pure-Python fallback (no deprecated audioop dependency)
    if sampwidth == 2:
        samples = list(struct.unpack(f"<{len(raw) // 2}h", raw))
    elif sampwidth == 1:
        samples = [int((b - 128) * 256) for b in raw]
    elif sampwidth == 4:
        samples = [int(v / 65536.0) for v in struct.unpack(f"<{len(raw) // 4}i", raw)]
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        usable = (len(samples) // n_channels) * n_channels
        samples = [
            int(sum(samples[i : i + n_channels]) / n_channels)
            for i in range(0, usable, n_channels)
        ]

    if sample_rate != 16000 and len(samples) > 1:
        out_len = max(1, int(round(len(samples) * 16000.0 / float(sample_rate))))
        scale = float(len(samples) - 1) / float(max(1, out_len - 1))
        resampled = []
        for idx in range(out_len):
            pos = idx * scale
            lo = int(pos)
            hi = min(len(samples) - 1, lo + 1)
            frac = pos - lo
            val = samples[lo] * (1.0 - frac) + samples[hi] * frac
            resampled.append(max(-32768, min(32767, int(round(val)))))
        samples = resampled

    return struct.pack(f"<{len(samples)}h", *samples)
