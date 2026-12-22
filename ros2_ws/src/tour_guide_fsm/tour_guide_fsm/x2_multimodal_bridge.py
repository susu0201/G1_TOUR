"""Onboard Orin ROS 2 bridge forwarding LocalVQE VAD audio, camera frames, and local RGB-D locator."""

from __future__ import annotations
import os

import base64
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import queue
import re
import struct
import threading
import time
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse
import wave

from .speech_gate import RMS_PCM16, speech_gate

try:
    import audioop  # type: ignore
except ImportError:  # pragma: no cover - removed in Python 3.13+
    audioop = None  # type: ignore

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    import rclpy  # type: ignore
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup  # type: ignore
    from rclpy.executors import MultiThreadedExecutor  # type: ignore
    from rclpy.node import Node  # type: ignore
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # type: ignore
    import requests  # type: ignore
    from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState, PointCloud2  # type: ignore
    from std_msgs.msg import String  # type: ignore
except ImportError:  # pragma: no cover - allow pure-Python unit tests on host without ROS 2
    rclpy = None  # type: ignore
    MutuallyExclusiveCallbackGroup = None  # type: ignore
    MultiThreadedExecutor = None  # type: ignore
    Node = object  # type: ignore
    DurabilityPolicy = HistoryPolicy = QoSProfile = ReliabilityPolicy = None  # type: ignore
    requests = None  # type: ignore
    CameraInfo = CompressedImage = Image = JointState = PointCloud2 = String = Any  # type: ignore

from agibot_x2_hal.lidar_safety import (
    HEAD_CAMERA_X_OFFSET_M, extract_pointcloud2_xyz, transform_chest_lidar_to_base,
)

from .rgbd_locator import (
    CameraIntrinsics,
    RgbdObjectLocator,
    RgbdSyncCache,
    extract_head_yaw_from_joint_msg,
    extract_yaw_from_tf_quat,
    rotate_image_array,
    rotate_jpeg_bytes,
)
from .silero_vad_onnx import SileroVadOnnx


def _strip_exact_zero_edges_pcm16(pcm_bytes: bytes, min_zero_run_samples: int = 320) -> bytes:
    """Strip dead-zero sentinel frames (e.g. LocalVQE 1280-sample BEGIN/END zeros) from edges."""
    if not pcm_bytes or len(pcm_bytes) < 4:
        return pcm_bytes
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    n_samples = usable // 2
    if n_samples <= min_zero_run_samples:
        return pcm_bytes[:usable]
    try:
        import struct as _st

        # Fast scan without requiring NumPy on minimal environments
        samples = memoryview(pcm_bytes)[:usable].cast("h")
        start = 0
        while start < n_samples and samples[start] == 0:
            start += 1
        if start < min_zero_run_samples:
            start = 0
        end = n_samples
        while end > start and samples[end - 1] == 0:
            end -= 1
        if (n_samples - end) < min_zero_run_samples:
            end = n_samples
        if start == 0 and end == n_samples:
            return pcm_bytes[:usable]
        if end <= start:
            return pcm_bytes[:usable]
        return pcm_bytes[start * 2 : end * 2]
    except Exception:
        return pcm_bytes[:usable]


def _encode_wav_pcm16_16k(pcm_bytes: bytes) -> bytes:
    cleaned = _strip_exact_zero_edges_pcm16(pcm_bytes)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(cleaned)
    return buf.getvalue()


_PUNCT_ONLY_RE = re.compile(r"[\s。，、！？?!.,;:；：~～…—\-·\"'“”‘’()（）\[\]【】]+")


def _is_empty_or_punct_transcript(text: str) -> bool:
    """Return True when SenseVoice/ASR transcript contains only whitespace or punctuation (e.g. '。')."""
    stripped = _PUNCT_ONLY_RE.sub("", str(text or ""))
    return not bool(stripped)


def _parse_interact_response(rdata: Any) -> tuple[str, str, bool]:
    """Parse `/api/audio/interact` response, preferring nested `brain` fields, and flag empty/punct transcripts."""
    if not isinstance(rdata, dict):
        return "", "", True
    brain_obj = rdata.get("brain") if isinstance(rdata.get("brain"), dict) else {}
    tx = str(rdata.get("transcript") or brain_obj.get("transcript") or "").strip()
    rep = str(rdata.get("reply_text") or brain_obj.get("reply_text") or "").strip()[:60]
    meta = brain_obj.get("metadata") if isinstance(brain_obj.get("metadata"), dict) else {}
    is_empty = bool(meta.get("empty_transcript")) or _is_empty_or_punct_transcript(tx)
    return tx, rep, is_empty


def _pcm16_sq_sum_and_count(pcm: bytes) -> tuple[float, int]:
    """Return (sum_of_squares, sample_count) for 16-bit signed LE mono PCM without extra copies."""
    usable = (len(pcm) // 2) * 2
    if usable <= 0:
        return 0.0, 0
    count = usable // 2
    if np is not None:
        arr = np.frombuffer(pcm, dtype="<i2", count=count).astype(np.float64)
        return float(np.dot(arr, arr)), count
    samples = struct.unpack(f"<{count}h", pcm[:usable])
    return float(sum(s * s for s in samples)), count


def _pcm16_rms(pcm: bytes) -> float:
    """Compute RMS amplitude of 16-bit signed little-endian mono PCM audio."""
    usable = (len(pcm) // 2) * 2
    if usable <= 0:
        return 0.0
    if audioop is not None:
        return float(audioop.rms(pcm[:usable], 2))
    sq_sum, count = _pcm16_sq_sum_and_count(pcm)
    return math.sqrt(sq_sum / float(count)) if count > 0 else 0.0


def _resolve_capture_layout(info_channels: int, mic_channels: int, ref_channels: int) -> tuple[int, int, int]:
    """Resolve (total_ch, mic_ch, ref_ch) safely across 6-ch inner mic and 2-ch outer mic."""
    raw_total = max(0, int(info_channels or 0))
    raw_mic = max(0, int(mic_channels or 0))
    raw_ref = max(0, int(ref_channels or 0))
    if raw_total > 0 and raw_mic <= 0:
        eff_ref = raw_ref if 0 <= raw_ref < raw_total else 0
        eff_mic = raw_total - eff_ref
        return raw_total, eff_mic, eff_ref
    total_ch = raw_total or (raw_mic + raw_ref) or 1
    eff_mic = min(raw_mic or total_ch, total_ch)
    eff_ref = min(raw_ref, max(0, total_ch - eff_mic))
    return total_ch, eff_mic, eff_ref


def extract_capture_mic_and_ref(
    raw_bytes: bytes,
    mic_channels: int = 4,
    ref_channels: int = 2,
    total_channels: int = 6,
    mic_index: Optional[int] = 0,
) -> tuple[bytes, float, float]:
    """De-interleave AimDK AudioCapture PCM16 packet into a phase-coherent single mic channel, mic RMS, and ref RMS.

    Using a fixed/locked `mic_index` (default 0) avoids 50Hz per-packet channel switching clicks/phase jumps
    that degrade SenseVoice ASR recognition on X2 Ultra's 4-mic array.
    """
    ch, eff_mic, eff_ref = _resolve_capture_layout(total_channels, mic_channels, ref_channels)
    usable = (len(raw_bytes) // (2 * ch)) * (2 * ch)
    if usable <= 0:
        return b"", 0.0, 0.0

    if np is not None:
        arr = np.frombuffer(raw_bytes[:usable], dtype="<i2").reshape(-1, ch)
        mic_block = arr[:, :eff_mic].astype(np.float64)
        mic_centered = mic_block - np.mean(mic_block, axis=0, keepdims=True)
        per_mic_rms = np.sqrt(np.mean(mic_centered * mic_centered, axis=0))
        if mic_index is None:
            mic_idx = int(np.argmax(per_mic_rms))
        else:
            mic_idx = max(0, min(int(mic_index), eff_mic - 1))
        mic_col = arr[:, mic_idx]
        mic_rms = float(per_mic_rms[mic_idx])
        ref_rms = 0.0
        if eff_ref > 0 and ch > eff_mic:
            ref_end = min(ch, eff_mic + eff_ref)
            ref_cols = arr[:, eff_mic:ref_end].astype(np.float64)
            if ref_cols.size > 0:
                ref_centered = ref_cols - np.mean(ref_cols, axis=0, keepdims=True)
                per_ch = np.sqrt(np.mean(ref_centered * ref_centered, axis=0))
                ref_rms = float(np.max(per_ch))
        return np.ascontiguousarray(mic_col, dtype="<i2").tobytes(), mic_rms, ref_rms

    total_samples = usable // 2
    all_samples = struct.unpack(f"<{total_samples}h", raw_bytes[:usable])
    frames = total_samples // ch
    cand_indices = (
        list(range(eff_mic))
        if mic_index is None
        else [max(0, min(int(mic_index), eff_mic - 1))]
    )
    best_vals: list[int] = []
    best_rms = -1.0
    for idx in cand_indices:
        vals = [all_samples[i * ch + idx] for i in range(frames)]
        mean_val = sum(vals) / float(len(vals))
        rms_val = math.sqrt(sum((v - mean_val) ** 2 for v in vals) / float(len(vals)))
        if rms_val > best_rms:
            best_rms = rms_val
            best_vals = vals
    mic_rms = max(0.0, best_rms)
    ref_rms = 0.0
    if eff_ref > 0 and ch > eff_mic:
        ref_end = min(ch, eff_mic + eff_ref)
        for rch in range(eff_mic, ref_end):
            vals = [all_samples[i * ch + rch] for i in range(frames)]
            rm = sum(vals) / float(len(vals))
            rms_val = math.sqrt(sum((v - rm) ** 2 for v in vals) / float(len(vals)))
            if rms_val > ref_rms:
                ref_rms = rms_val
    return struct.pack(f"<{len(best_vals)}h", *best_vals), mic_rms, ref_rms


def extract_outer_2ch_channels(raw_bytes: bytes) -> tuple[bytes, float, bytes, float]:
    """De-interleave 2-channel outer wireless mic PCM16 packet into (ch0_pcm, ch0_rms, ch1_pcm, ch1_rms)."""
    usable = (len(raw_bytes) // 4) * 4
    if usable <= 0:
        return b"", 0.0, b"", 0.0

    if np is not None:
        arr = np.frombuffer(raw_bytes[:usable], dtype="<i2").reshape(-1, 2)
        centered = arr.astype(np.float64) - np.mean(arr.astype(np.float64), axis=0, keepdims=True)
        rms = np.sqrt(np.mean(centered * centered, axis=0))
        ch0_pcm = np.ascontiguousarray(arr[:, 0], dtype="<i2").tobytes()
        ch1_pcm = np.ascontiguousarray(arr[:, 1], dtype="<i2").tobytes()
        return ch0_pcm, float(rms[0]), ch1_pcm, float(rms[1])

    samples = struct.unpack(f"<{usable // 2}h", raw_bytes[:usable])
    ch0_vals = samples[0::2]
    ch1_vals = samples[1::2]
    m0 = sum(ch0_vals) / float(len(ch0_vals))
    m1 = sum(ch1_vals) / float(len(ch1_vals))
    r0 = math.sqrt(sum((v - m0) ** 2 for v in ch0_vals) / float(len(ch0_vals)))
    r1 = math.sqrt(sum((v - m1) ** 2 for v in ch1_vals) / float(len(ch1_vals)))
    return (
        struct.pack(f"<{len(ch0_vals)}h", *ch0_vals),
        float(r0),
        struct.pack(f"<{len(ch1_vals)}h", *ch1_vals),
        float(r1),
    )


def normalize_utterance_pcm16(
    pcm_bytes: bytes,
    target_peak: int = 16000,
    max_gain: float = 8.0,
    min_peak: float = 200.0,
) -> bytes:
    """Remove DC offset and softly amplify quiet far-field utterances for SenseVoice ASR."""
    usable = (len(pcm_bytes) // 2) * 2
    if usable <= 0:
        return b""
    if np is not None:
        arr = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float64)
        if arr.size == 0:
            return b""
        arr = arr - float(np.mean(arr))
        peak = float(np.max(np.abs(arr)))
        if float(min_peak) <= peak < float(target_peak):
            gain = min(float(max_gain), float(target_peak) / peak)
            arr = arr * gain
        clipped = np.clip(np.rint(arr), -32768.0, 32767.0).astype("<i2")
        return clipped.tobytes()

    samples = list(struct.unpack(f"<{usable // 2}h", pcm_bytes[:usable]))
    mean = sum(samples) / float(len(samples))
    centered = [s - mean for s in samples]
    peak = max(abs(x) for x in centered) if centered else 0.0
    gain = min(float(max_gain), float(target_peak) / peak) if float(min_peak) <= peak < float(target_peak) else 1.0
    out = [max(-32768, min(32767, int(round(x * gain)))) for x in centered]
    return struct.pack(f"<{len(out)}h", *out)


class PlayStateEchoGate:
    """Echo gate driven by /aima/hal/audio/play_state with auto-heal if STOPED packet is lost."""

    def __init__(
        self,
        *,
        stop_tail_sec: float = 0.45,
        stale_quiet_ref_sec: float = 1.5,
        ref_quiet_thresh: float = 15.0,
        min_play_grace_sec: float = 1.5,
        max_playing_sec: float = 120.0,
    ) -> None:
        self.stop_tail_sec = float(stop_tail_sec)
        self.stale_quiet_ref_sec = float(stale_quiet_ref_sec)
        self.ref_quiet_thresh = float(ref_quiet_thresh)
        self.min_play_grace_sec = float(min_play_grace_sec)
        self.max_playing_sec = float(max_playing_sec)
        self._playing: bool = False
        self._playing_since: float = 0.0
        self._stopped_until: float = 0.0
        self._quiet_ref_since: Optional[float] = None

    @property
    def is_playing(self) -> bool:
        return self._playing

    def is_active_cached(self, now: float) -> bool:
        return self._playing or (now < self._stopped_until)

    def on_play_state(self, state_val: int, now: float) -> None:
        st = int(state_val)
        if st == 1:  # PLAYER_STATE_PLAYING
            self._playing = True
            self._playing_since = now
            self._quiet_ref_since = None
        else:
            if self._playing or st in (0, 2):
                self._stopped_until = max(self._stopped_until, now + self.stop_tail_sec)
            self._playing = False
            self._quiet_ref_since = None

    def is_speaker_playing(self, now: float, ref_rms: float, *, use_ref_auto_heal: bool = True) -> tuple[bool, bool]:
        if self._playing:
            if use_ref_auto_heal and ref_rms >= self.ref_quiet_thresh:
                # Active speaker reference keeps echo gate alive across long (>25s) explanations
                self._playing_since = now
            if self.max_playing_sec > 0.0 and (now - self._playing_since) >= self.max_playing_sec:
                self._playing = False
                self._quiet_ref_since = None
                return False, True
            if use_ref_auto_heal:
                if ref_rms >= self.ref_quiet_thresh:
                    self._quiet_ref_since = None
                else:
                    if self._quiet_ref_since is None:
                        self._quiet_ref_since = now
                    if (
                        (now - self._quiet_ref_since) >= self.stale_quiet_ref_sec
                        and (now - self._playing_since) >= self.min_play_grace_sec
                    ):
                        self._playing = False
                        self._quiet_ref_since = None
                        return False, True
            else:
                self._quiet_ref_since = None
        return (self._playing or now < self._stopped_until), False


class CaptureAudioVad:
    """Adaptive-noise-floor VAD with speaker-reference echo gate over raw /aima/hal/audio/capture."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        pre_roll_frames: int = 10,
        onset_frames: int = 3,
        min_active_frames: int = 5,
        min_speech_sec: float = 0.34,
        max_speech_sec: float = 8.0,
        end_silence_sec: float = 0.48,
        min_onset_rms: float = 200.0,
        onset_snr_ratio: float = 2.6,
        keep_snr_ratio: float = 1.7,
        ref_active_rms: float = 35.0,
        ref_tail_sec: float = 0.42,
        min_noise_floor: float = 20.0,
        min_emit_peak_rms: float = 240.0,
        normalize_min_peak: float = 180.0,
        normalize_max_gain: float = 4.0,
        silero_vad: Optional[SileroVadOnnx] = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.silero_vad = silero_vad
        self.pre_roll_frames = max(1, int(pre_roll_frames))
        self.onset_frames = max(1, int(onset_frames))
        self.min_active_frames = max(1, int(min_active_frames))
        self.min_speech_bytes = int(self.sample_rate * 2 * float(min_speech_sec))
        self.max_speech_sec = float(max_speech_sec)
        self.end_silence_sec = float(end_silence_sec)
        self.min_onset_rms = float(min_onset_rms)
        self.onset_snr_ratio = float(onset_snr_ratio)
        self.keep_snr_ratio = float(keep_snr_ratio)
        self.ref_active_rms = float(ref_active_rms)
        self.ref_tail_sec = float(ref_tail_sec)
        self.min_noise_floor = float(min_noise_floor)
        self.min_emit_peak_rms = float(min_emit_peak_rms)
        self.normalize_min_peak = float(normalize_min_peak)
        self.normalize_max_gain = float(normalize_max_gain)

        self._noise_floor: float = max(self.min_noise_floor, 50.0)
        self._speaker_active_until: float = -1e9
        self._pre_roll: "deque[bytes]" = deque(maxlen=self.pre_roll_frames)
        self._onset_buf: list[tuple[bytes, float]] = []
        self._speaking: bool = False
        self._speech_buf = bytearray()
        self._speech_peak_rms: float = 0.0
        self._speech_active_frames: int = 0
        self._speech_rms_samples: list[float] = []
        self._last_utterance_peak_rms: float = 0.0
        self._speech_started_ts: Optional[float] = None
        self._silence_started_ts: Optional[float] = None

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    @property
    def noise_floor(self) -> float:
        return self._noise_floor

    @property
    def last_utterance_peak_rms(self) -> float:
        return self._last_utterance_peak_rms

    def reset(self, initial_noise_floor: float = 50.0) -> None:
        self._noise_floor = max(self.min_noise_floor, min(400.0, float(initial_noise_floor)))
        self._speaker_active_until = -1e9
        self._pre_roll.clear()
        self._reset_speech()

    def reset_speech(self) -> None:
        self._pre_roll.clear()
        self._reset_speech()

    def configure_profile(self, *, outer_mic: bool) -> None:
        if outer_mic:
            self.onset_frames = 3
            self.min_active_frames = 4
            self.min_noise_floor = 1.0
            self.min_onset_rms = 18.0
            self.onset_snr_ratio = 3.2
            self.keep_snr_ratio = 2.0
            self.min_emit_peak_rms = 22.0
            self.normalize_min_peak = 20.0
            self.normalize_max_gain = 40.0
            self.reset(initial_noise_floor=3.0)
        else:
            self.onset_frames = 4
            self.min_active_frames = 6
            self.min_noise_floor = 20.0
            self.min_onset_rms = 220.0
            self.onset_snr_ratio = 2.8
            self.keep_snr_ratio = 1.8
            self.min_emit_peak_rms = 260.0
            self.normalize_min_peak = 180.0
            self.normalize_max_gain = 4.0
            self.reset(initial_noise_floor=55.0)

    def _reset_speech(self) -> None:
        self._speaking = False
        self._onset_buf.clear()
        self._speech_buf = bytearray()
        self._speech_peak_rms = 0.0
        self._speech_active_frames = 0
        self._speech_rms_samples.clear()
        self._speech_started_ts = None
        self._silence_started_ts = None

    def feed(
        self,
        mic_pcm: bytes,
        mic_rms: float,
        ref_rms: float,
        now: float,
        *,
        busy: bool = False,
        speaker_playing: bool = False,
    ) -> Optional[bytes]:
        if not mic_pcm:
            return None

        if speaker_playing or (ref_rms >= self.ref_active_rms):
            self._speaker_active_until = max(self._speaker_active_until, now + self.ref_tail_sec)
        speaker_active = (
            speaker_playing
            or (ref_rms >= self.ref_active_rms)
            or (now < self._speaker_active_until)
        )

        if speaker_active or busy:
            self.reset_speech()
            return None

        onset_thresh = max(self.min_onset_rms, self._noise_floor * self.onset_snr_ratio)
        keep_thresh = max(self.min_onset_rms * 0.72, self._noise_floor * self.keep_snr_ratio)

        if not self._speaking:
            if mic_rms >= onset_thresh:
                self._onset_buf.append((mic_pcm, mic_rms))
                if len(self._onset_buf) >= self.onset_frames:
                    self._speaking = True
                    for pre_chunk in self._pre_roll:
                        self._speech_buf.extend(pre_chunk)
                    self._pre_roll.clear()
                    self._speech_peak_rms = 0.0
                    self._speech_active_frames = len(self._onset_buf)
                    for chunk, rms in self._onset_buf:
                        self._speech_buf.extend(chunk)
                        if rms > self._speech_peak_rms:
                            self._speech_peak_rms = rms
                    self._onset_buf.clear()
                    self._speech_started_ts = now
                    self._silence_started_ts = None
            else:
                self._onset_buf.clear()
                self._pre_roll.append(mic_pcm)
                updated = 0.95 * self._noise_floor + 0.05 * mic_rms
                self._noise_floor = max(self.min_noise_floor, min(400.0, updated))
            return None

        self._speech_buf.extend(mic_pcm)
        self._speech_rms_samples.append(mic_rms)
        if mic_rms > self._speech_peak_rms:
            self._speech_peak_rms = mic_rms

        if mic_rms >= keep_thresh:
            self._speech_active_frames += 1
            self._silence_started_ts = None
        elif self._silence_started_ts is None:
            self._silence_started_ts = now

        # Prevent sustained steady motor/fan hum from locking VAD for max_speech_sec
        elapsed_speech = (now - self._speech_started_ts) if self._speech_started_ts is not None else 0.0
        if elapsed_speech >= 3.2 and len(self._speech_rms_samples) >= 40:
            recent = self._speech_rms_samples[-40:]
            mean_r = sum(recent) / float(len(recent))
            if mean_r > 1.0:
                var_r = sum((x - mean_r) ** 2 for x in recent) / float(len(recent))
                cv = math.sqrt(var_r) / mean_r
                # Steady mechanical hum has very low envelope modulation (cv < 0.14)
                if cv < 0.14:
                    self._noise_floor = max(self.min_noise_floor, min(1200.0, 0.7 * self._noise_floor + 0.3 * mean_r))
                    self._reset_speech()
                    return None

        silence_elapsed = (
            (now - self._silence_started_ts) >= self.end_silence_sec
            if self._silence_started_ts is not None
            else False
        )
        max_len_reached = elapsed_speech >= self.max_speech_sec
        if silence_elapsed or max_len_reached:
            pcm = bytes(self._speech_buf)
            peak = self._speech_peak_rms
            active_frames = self._speech_active_frames
            self._reset_speech()
            self._pre_roll.clear()
            if (
                len(pcm) >= self.min_speech_bytes
                and active_frames >= self.min_active_frames
                and peak >= max(self.min_emit_peak_rms, self._noise_floor * 2.1)
            ):
                silero = getattr(self, "silero_vad", None)
                if silero is not None and silero.available:
                    rep = silero.score_pcm16_16k(pcm, speech_thresh=0.48, min_active_ms=96.0)
                    if not rep.is_speech:
                        return None
                self._last_utterance_peak_rms = peak
                return normalize_utterance_pcm16(
                    pcm,
                    max_gain=self.normalize_max_gain,
                    min_peak=self.normalize_min_peak,
                )
        return None


def _maybe_downscale_jpeg(raw_jpeg: bytes, max_width: int, quality: int = 75, rotate_deg: int = 0) -> bytes:
    rot = int(rotate_deg) % 360
    if max_width <= 0 and rot not in (90, 180, 270):
        return raw_jpeg
    try:
        import cv2  # type: ignore

        arr = np.frombuffer(raw_jpeg, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            if rot in (90, 180, 270):
                img = rotate_image_array(img, rot)
            h, w = img.shape[:2]
            if rot not in (90, 180, 270) and (max_width <= 0 or w <= max_width):
                return raw_jpeg
            if max_width > 0 and w > max_width:
                new_h = max(1, int(round(h * (max_width / float(w)))))
                img = cv2.resize(img, (max_width, new_h), interpolation=cv2.INTER_AREA)
            ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
            if ok:
                return enc.tobytes()
    except Exception:
        pass
    if rot in (90, 180, 270):
        try:
            return rotate_jpeg_bytes(raw_jpeg, rot, quality=quality)
        except Exception:
            pass
    return raw_jpeg


def _stamp_to_sec(stamp: Any) -> float:
    if stamp is None:
        return time.time()
    sec = float(getattr(stamp, "sec", 0))
    nsec = float(getattr(stamp, "nanosec", 0))
    val = sec + nsec * 1e-9
    return val if val >= 1e9 else time.time()


def _depth_msg_to_u16(msg: Any) -> Any:
    """Decode ROS sensor_msgs/Image depth (16UC1 / mono16 / 32FC1 meters) into HxW uint16 (mm)."""
    import numpy as np  # type: ignore

    h = int(getattr(msg, "height", 0))
    w = int(getattr(msg, "width", 0))
    step = int(getattr(msg, "step", 0))
    encoding = str(getattr(msg, "encoding", "16UC1") or "16UC1").lower()
    raw = bytes(getattr(msg, "data", b""))
    if h <= 0 or w <= 0 or not raw:
        return None

    if "32fc1" in encoding:
        row_elems = max(w, step // 4) if step else w
        arr = np.frombuffer(raw, dtype="<f4", count=h * row_elems).reshape(h, row_elems)[:, :w]
        mm = np.where(np.isfinite(arr) & (arr > 0.0), arr * 1000.0, 0.0)
        return np.clip(np.rint(mm), 0, 65535).astype(np.uint16)

    dtype = ">u2" if getattr(msg, "is_bigendian", 0) else "<u2"
    row_elems = max(w, step // 2) if step else w
    arr = np.frombuffer(raw, dtype=dtype, count=h * row_elems).reshape(h, row_elems)[:, :w]
    return np.ascontiguousarray(arr, dtype=np.uint16)


def _derive_detector_url(brain_server_url: str, detector_port: int = 8120) -> str:
    parsed = urlparse(brain_server_url)
    host = parsed.hostname or os.environ.get("WORKSTATION_IP", "192.168.1.105").strip() or "192.168.1.105"
    scheme = parsed.scheme or "http"
    return f"{scheme}://{host}:{detector_port}"


class X2MultimodalBridge(Node):
    """Bridges /agent/process_audio_output, RGB frames, and onboard RGB-D + head yaw object locator."""

    def __init__(self) -> None:
        super().__init__("x2_multimodal_bridge")
        ws_ip = os.environ.get("WORKSTATION_IP", "192.168.1.105").strip() or "192.168.1.105"
        default_brain = os.environ.get("BRAIN_SERVER_URL", f"http://{ws_ip}:8100").strip() or f"http://{ws_ip}:8100"
        default_console = os.environ.get("CONSOLE_URL", f"http://127.0.0.1:{os.environ.get('CONSOLE_PORT', '8090')}").strip()
        self.declare_parameter("brain_server_url", default_brain)
        self.declare_parameter("console_url", default_console)
        self.declare_parameter("detector_url", "")
        self.declare_parameter("enable_vision_bridge", True)
        self.declare_parameter("enable_audio_bridge", True)
        self.declare_parameter("enable_rgbd_locator", True)
        self.declare_parameter("baseline_fps", 0.65)
        self.declare_parameter("boost_fps", 2.5)
        self.declare_parameter("vision_topic", "/aima/hal/sensor/stereo_head_front_left/rgb_image/compressed")
        self.declare_parameter("front_rgb_topic", "/aima/hal/sensor/stereo_head_front_left/rgb_image/compressed")
        self.declare_parameter("rear_rgb_topic", "/aima/hal/sensor/rgb_head_rear/rgb_image/compressed")
        self.declare_parameter("rgbd_rgb_topic", "/aima/hal/sensor/rgbd_head_front/rgb_image/compressed")
        self.declare_parameter("rgbd_depth_topic", "/aima/hal/sensor/rgbd_head_front/depth_image")
        self.declare_parameter("rgbd_info_topic", "/aima/hal/sensor/rgbd_head_front/depth_camera_info")
        self.declare_parameter("head_joint_topic", "/aima/hal/joint/head/state")
        self.declare_parameter("rgbd_image_rotate_deg", 180)
        self.declare_parameter("head_yaw_sign", 1.0)
        self.declare_parameter("locator_http_port", 8095)
        self.declare_parameter("audio_topic", "/agent/process_audio_output")
        self.declare_parameter("capture_audio_topic", "/aima/hal/audio/capture")
        self.declare_parameter("play_state_topic", "/aima/hal/audio/play_state")
        self.declare_parameter("status_topic", "/tour_guide/status")
        self.declare_parameter("block_mic_when_paused", True)
        self.declare_parameter("enable_capture_fallback", True)
        self.declare_parameter("prefer_vqe_when_publisher_alive", True)
        self.declare_parameter("capture_vqe_idle_sec", 10.0)
        self.declare_parameter("allow_barge_in", True)
        self.declare_parameter("suppress_vqe_during_playback", False)
        self.declare_parameter("vqe_min_rms", float(os.environ.get("X2_VQE_MIN_RMS") or RMS_PCM16))
        self.declare_parameter("min_speech_sec", 0.30)
        self.declare_parameter("max_speech_sec", 12.0)
        self.declare_parameter("barge_in_min_speech_sec", 0.45)
        self.declare_parameter("barge_in_min_rms", 340.0)
        self.declare_parameter(
            "vqe_stitch_window_s", float(os.environ.get("X2_VQE_STITCH_WINDOW_S", "0.0") or "0.0")
        )
        self.declare_parameter("vqe_barge_in_silero_prob", 0.72)
        self.declare_parameter("vqe_stale_fallback_sec", 12.0)
        self.declare_parameter("capture_fallback_only_if_vqe_never_seen", True)

        self.brain_server_url = self.get_parameter("brain_server_url").get_parameter_value().string_value.rstrip("/")
        self.console_url = self.get_parameter("console_url").get_parameter_value().string_value.rstrip("/")
        explicit_det = self.get_parameter("detector_url").get_parameter_value().string_value.strip().rstrip("/")
        self.detector_url = explicit_det or _derive_detector_url(self.brain_server_url, 8120)
        self.enable_vision = self.get_parameter("enable_vision_bridge").get_parameter_value().bool_value
        self.enable_audio = self.get_parameter("enable_audio_bridge").get_parameter_value().bool_value
        self.enable_rgbd_locator = self.get_parameter("enable_rgbd_locator").get_parameter_value().bool_value
        self.baseline_fps = max(0.1, float(self.get_parameter("baseline_fps").get_parameter_value().double_value))
        self.boost_fps = min(4.0, float(self.get_parameter("boost_fps").get_parameter_value().double_value))
        vision_topic = self.get_parameter("vision_topic").get_parameter_value().string_value
        front_rgb_topic = self.get_parameter("front_rgb_topic").get_parameter_value().string_value
        rear_rgb_topic = self.get_parameter("rear_rgb_topic").get_parameter_value().string_value
        rgbd_rgb_topic = self.get_parameter("rgbd_rgb_topic").get_parameter_value().string_value
        rgbd_depth_topic = self.get_parameter("rgbd_depth_topic").get_parameter_value().string_value
        rgbd_info_topic = self.get_parameter("rgbd_info_topic").get_parameter_value().string_value
        head_joint_topic = self.get_parameter("head_joint_topic").get_parameter_value().string_value
        rgbd_rotate_deg = int(self.get_parameter("rgbd_image_rotate_deg").get_parameter_value().integer_value)
        self.vision_topic = vision_topic
        self.front_rgb_topic = front_rgb_topic
        self.rear_rgb_topic = rear_rgb_topic
        self.rgbd_rgb_topic = rgbd_rgb_topic
        self.rgbd_rotate_deg = rgbd_rotate_deg
        self.head_yaw_sign = float(self.get_parameter("head_yaw_sign").get_parameter_value().double_value)
        locator_port = int(self.get_parameter("locator_http_port").get_parameter_value().integer_value)
        audio_topic = self.get_parameter("audio_topic").get_parameter_value().string_value
        capture_audio_topic = self.get_parameter("capture_audio_topic").get_parameter_value().string_value
        play_state_topic = self.get_parameter("play_state_topic").get_parameter_value().string_value
        status_topic = self.get_parameter("status_topic").get_parameter_value().string_value
        self.block_mic_when_paused = bool(self.get_parameter("block_mic_when_paused").get_parameter_value().bool_value)
        self.enable_capture_fallback = (
            self.get_parameter("enable_capture_fallback").get_parameter_value().bool_value
        )
        self.prefer_vqe_when_publisher_alive = (
            self.get_parameter("prefer_vqe_when_publisher_alive").get_parameter_value().bool_value
        )
        self.capture_vqe_idle_sec = max(
            0.5, float(self.get_parameter("capture_vqe_idle_sec").get_parameter_value().double_value)
        )
        self.allow_barge_in = bool(self.get_parameter("allow_barge_in").get_parameter_value().bool_value)
        explicit_suppress = bool(self.get_parameter("suppress_vqe_during_playback").get_parameter_value().bool_value)
        self.suppress_vqe_during_playback = explicit_suppress or (not self.allow_barge_in)
        self.vqe_min_rms = float(self.get_parameter("vqe_min_rms").get_parameter_value().double_value)
        min_speech_sec = float(self.get_parameter("min_speech_sec").get_parameter_value().double_value)
        max_speech_sec = float(self.get_parameter("max_speech_sec").get_parameter_value().double_value)
        self.min_speech_bytes = int(16000 * 2 * min_speech_sec)
        self.max_speech_bytes = int(16000 * 2 * max_speech_sec)
        self.barge_in_min_bytes = int(
            16000 * 2 * float(self.get_parameter("barge_in_min_speech_sec").get_parameter_value().double_value)
        )
        barge_param = float(self.get_parameter("barge_in_min_rms").get_parameter_value().double_value)
        barge_env = os.environ.get("X2_BARGE_IN_MIN_RMS", "").strip()
        if barge_env:
            try:
                barge_param = float(barge_env)
            except ValueError:
                pass
        self.barge_in_min_rms = max(120.0, barge_param)
        self.vqe_stitch_window_s = max(
            0.0, float(self.get_parameter("vqe_stitch_window_s").get_parameter_value().double_value)
        )
        self.vqe_barge_in_silero_prob = max(
            0.0, min(0.99, float(self.get_parameter("vqe_barge_in_silero_prob").get_parameter_value().double_value))
        )
        self.vqe_stale_fallback_sec = max(
            2.0, float(self.get_parameter("vqe_stale_fallback_sec").get_parameter_value().double_value)
        )
        self.capture_fallback_only_if_vqe_never_seen = bool(
            self.get_parameter("capture_fallback_only_if_vqe_never_seen").get_parameter_value().bool_value
        )

        self._boost_until: float = 0.0
        self._last_vision_send_ts: float = 0.0
        self._vision_seq: int = 0
        self._vision_rx_count: int = 0
        self._vision_sent_ok: int = 0
        self._vision_sent_fail: int = 0
        self._vision_last_err: str = ""
        self._vision_last_rtt_ms: float = 0.0
        self._vision_diag_ts: float = 0.0
        self._cam_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._cam_cache: dict[str, tuple[float, bytes]] = {}
        self._front_intrinsics: Optional[CameraIntrinsics] = None
        self._locator_lidar: Optional[tuple[float, Any]] = None
        self._last_locator_lidar_mono = -1e9
        self._locator_lidar_sub: Any = None
        self._rgbd_depth_sub: Any = None
        self._locator_burst_until: float = 0.0
        self._locator_sensor_cfg: Optional[tuple[Any, Any, Any, str]] = None
        self._locator_sub_lock = threading.Lock()
        self._cam_rx_counts: dict[str, int] = {"rgb_front": 0, "rgbd_head": 0, "rgb_rear": 0}
        self._cam_subs: dict[str, tuple[str, Any, str]] = {}
        self._cam_qos_timer: Any = None
        self._audio_qos_timer: Any = None
        self._vqe_sub: Any = None
        self._vqe_topic: str = audio_topic
        self._vqe_qos_mode: str = "best_effort"
        self._vqe_rx_count: int = 0
        self._robot_muted: bool = False
        self._robot_paused: bool = False
        self._last_depth_proc_ts: float = 0.0
        self._last_head_joint_proc_ts: float = 0.0

        self._pcm_buf = bytearray()
        self._pcm_sq_sum: float = 0.0
        self._pcm_sample_count: int = 0
        self._in_speech = False
        self._barge_in_sent = False
        self._vqe_streams: dict[int, dict[str, Any]] = {}
        self._last_vqe_stream_id: int = 0
        self._last_vqe_rx_ts: float = -1e9
        self._last_vqe_hb_ts: float = 0.0
        self._vqe_pub_count_cached: int = 0
        self._vqe_pub_check_ts: float = -1e9
        self._force_capture_vad: bool = False
        self._builtin_voice_active: bool = False
        self._robot_moving: bool = False
        self._robot_moving_until: float = -1e9
        self._capture_first_rx_ts: Optional[float] = None
        self._vqe_stale_warned: bool = False
        self._capture_fallback_last_active_ts: float = 0.0
        self._silero_vad = SileroVadOnnx()
        self._vqe_stitch_lock = threading.Lock()
        self._vqe_stitch_buf = bytearray()
        self._vqe_stitch_timer: Optional[threading.Timer] = None
        self._vqe_stitch_stream_id: int = 0
        self._vqe_stitch_rms: float = 0.0
        self._last_vqe_dispatch_ts: float = -1e9
        self._last_vqe_dispatch_stream_id: int = 0
        self._audio_worker_busy: bool = False
        self._audio_worker_cooldown_until: float = -1e9
        self._play_state_gate = PlayStateEchoGate()
        self._last_ref_active_ts: float = -1e9
        self._vqe_started_during_playback: bool = False
        self._vision_thread: Optional[threading.Thread] = None
        self._audio_thread: Optional[threading.Thread] = None
        self._diag_max_mic_rms: float = 0.0
        self._diag_max_ref_rms: float = 0.0
        self._diag_max_ch0_rms: float = 0.0
        self._diag_max_ch1_rms: float = 0.0
        self._layout_changed_ts: float = 0.0
        self._layout_early_diag_logged: int = 0
        self._capture_pkts_rx: int = 0
        self._capture_locked_mic_idx: int = 0
        self._last_diag_pkts: int = 0
        self._last_capture_layout: Optional[tuple[int, int, int]] = None
        self._last_capture_diag_ts: float = 0.0
        self._capture_vad = CaptureAudioVad(
            min_speech_sec=min_speech_sec,
            max_speech_sec=min(max_speech_sec, 8.0),
            pre_roll_frames=12,
            silero_vad=self._silero_vad,
        )
        self._audio_q: "queue.Queue[bytes]" = queue.Queue(maxsize=2)
        self._audio_q_lock = threading.Lock()
        self._audio_drop_count: int = 0
        self._audio_enqueue_count: int = 0
        self._audio_last_drop_reason: str = ""
        self._vqe_stitch_lock = threading.RLock()
        self._stop_event = threading.Event()

        self._audio_cb_group = MutuallyExclusiveCallbackGroup() if MutuallyExclusiveCallbackGroup is not None else None
        self._vision_cb_group = MutuallyExclusiveCallbackGroup() if MutuallyExclusiveCallbackGroup is not None else None
        self._aux_cb_group = MutuallyExclusiveCallbackGroup() if MutuallyExclusiveCallbackGroup is not None else None

        self._rgbd_cache = RgbdSyncCache(maxlen=5, sync_tol_s=0.18, head_yaw_max_age_s=2.0)
        self._rgbd_locator = RgbdObjectLocator(
            cache=self._rgbd_cache,
            detector_url=self.detector_url,
            image_rotate_deg=rgbd_rotate_deg,
            head_offset_xy=(HEAD_CAMERA_X_OFFSET_M, 0.0),
            front_observation=self._locator_front_observation,
        )
        self._locator_srv: Optional[ThreadingHTTPServer] = None
        self._tf_buffer: Any = None
        self._tf_listener: Any = None

        self.vqe_hb_pub = self.create_publisher(String, "/tour_guide/local_vqe_heartbeat", 5)
        self.create_subscription(
            String,
            "/tour_guide/barge_in_config",
            self._on_barge_in_config,
            10,
            callback_group=self._aux_cb_group,
        )
        self.create_subscription(
            String,
            "/x2_hal/telemetry",
            self._on_hal_telemetry_motion,
            10,
            callback_group=self._aux_cb_group,
        )

        be_volatile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        be_latest = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        if self.enable_vision or self.enable_rgbd_locator:
            cam_topics = {
                "rgb_front": front_rgb_topic or vision_topic,
                "rgb_rear": rear_rgb_topic,
            }
            if not self.enable_rgbd_locator:
                cam_topics["rgbd_head"] = rgbd_rgb_topic
            for cam_id, cam_topic in cam_topics.items():
                if not cam_topic or (not self.enable_vision and cam_id != "rgb_front"):
                    continue
                sub = self.create_subscription(
                    CompressedImage,
                    cam_topic,
                    lambda m, cid=cam_id: self._on_camera_compressed(cid, m),
                    be_latest,
                    callback_group=self._vision_cb_group,
                )
                self._cam_subs[cam_id] = (cam_topic, sub, "best_effort")
            self._cam_qos_timer = self.create_timer(2.5, self._check_camera_qos_matches, callback_group=self._aux_cb_group)
            if self.enable_vision:
                self._vision_thread = threading.Thread(target=self._vision_worker, daemon=True)
                self._vision_thread.start()
            self.get_logger().info(
                f"Multi-view compressed vision bridge configured: front={front_rgb_topic}, "
                f"rgbd={rgbd_rgb_topic} (rot={rgbd_rotate_deg}deg), rear={rear_rgb_topic}, "
                f"baseline={self.baseline_fps} FPS"
            )

        if status_topic:
            try:
                from agibot_x2_interfaces.msg import TourStatus  # type: ignore

                self.create_subscription(
                    TourStatus,
                    status_topic,
                    self._on_tour_status,
                    10,
                    callback_group=self._aux_cb_group,
                )
            except Exception as exc:
                self.get_logger().warn(f"Failed subscribing TourStatus on {status_topic}: {exc}")

        if self.enable_rgbd_locator:
            front_topic = front_rgb_topic or vision_topic
            if front_topic.endswith("/rgb_image/compressed"):
                self.create_subscription(
                    CameraInfo, front_topic.removesuffix("/rgb_image/compressed") + "/rgb_camera_info",
                    self._on_locator_front_info, be_latest, callback_group=self._aux_cb_group,
                )
            self._locator_sensor_cfg = (PointCloud2, Image, be_latest, rgbd_depth_topic)
            self.create_subscription(
                CompressedImage,
                rgbd_rgb_topic,
                self._on_rgbd_rgb,
                be_latest,
                callback_group=self._vision_cb_group,
            )
            self.create_timer(3.0, self._maybe_teardown_locator_sensor_subs, callback_group=self._aux_cb_group)
            self.create_subscription(
                CameraInfo,
                rgbd_info_topic,
                self._on_rgbd_info,
                be_latest,
                callback_group=self._aux_cb_group,
            )
            self.create_subscription(
                JointState,
                "/joint_states",
                self._on_head_joint_state,
                be_latest,
                callback_group=self._aux_cb_group,
            )
            has_head_joint_sub = False
            try:
                from aimdk_msgs.msg import JointStateArray  # type: ignore

                self.create_subscription(
                    JointStateArray,
                    head_joint_topic,
                    self._on_head_joint_state,
                    be_latest,
                    callback_group=self._aux_cb_group,
                )
                has_head_joint_sub = True
            except Exception as exc:
                self.get_logger().warn(f"Head JointStateArray unavailable ({exc}); relying on /joint_states or TF")
            if not has_head_joint_sub:
                try:
                    import tf2_ros  # type: ignore

                    self._tf_buffer = tf2_ros.Buffer()
                    self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)
                    self.create_timer(0.1, self._poll_head_tf, callback_group=self._aux_cb_group)
                except Exception:
                    self._tf_buffer = None
            self._start_locator_http_server(locator_port)
            self.get_logger().info(
                f"RGB-D local sync cache subscribed ({rgbd_rgb_topic} + {rgbd_depth_topic}, rot={rgbd_rotate_deg}deg); "
                f"locator HTTP=0.0.0.0:{locator_port} -> detector={self.detector_url}"
            )

        if self.enable_audio:
            try:
                from aimdk_msgs.msg import AudioCapture, ProcessedAudioOutput  # type: ignore

                audio_qos = QoSProfile(
                    reliability=ReliabilityPolicy.BEST_EFFORT,
                    durability=DurabilityPolicy.VOLATILE,
                    history=HistoryPolicy.KEEP_LAST,
                    depth=50,
                )
                # Subscribe once (BEST_EFFORT matches both RELIABLE & BEST_EFFORT DDS publishers
                # in FastRTPS/CycloneDDS without delivering every audio frame twice!).
                self._vqe_sub = self.create_subscription(
                    ProcessedAudioOutput,
                    audio_topic,
                    self._on_processed_audio,
                    audio_qos,
                    callback_group=self._audio_cb_group,
                )
                self._audio_qos_timer = self.create_timer(
                    3.0, self._check_audio_qos_match, callback_group=self._aux_cb_group
                )
                self.get_logger().info(f"Audio LocalVQE bridge subscribed (BE): {audio_topic}")
                if self.enable_capture_fallback:
                    capture_qos = QoSProfile(
                        reliability=ReliabilityPolicy.RELIABLE,
                        durability=DurabilityPolicy.VOLATILE,
                        history=HistoryPolicy.KEEP_LAST,
                        depth=20,
                    )
                    self.create_subscription(
                        AudioCapture,
                        capture_audio_topic,
                        self._on_audio_capture,
                        capture_qos,
                        callback_group=self._audio_cb_group,
                    )
                    self.get_logger().info(f"Audio capture fallback subscribed: {capture_audio_topic}")
                try:
                    from aimdk_msgs.msg import PlayStateChange  # type: ignore

                    self.create_subscription(
                        PlayStateChange,
                        play_state_topic,
                        self._on_play_state,
                        audio_qos,
                        callback_group=self._audio_cb_group,
                    )
                    self.get_logger().info(f"Audio play_state echo gate subscribed: {play_state_topic}")
                except Exception as exc:
                    self.get_logger().warn(f"Audio play_state echo gate unavailable ({exc})")
                self._audio_thread = threading.Thread(target=self._audio_worker, daemon=True)
                self._audio_thread.start()
            except Exception as exc:
                self.get_logger().error(f"Audio bridge disabled (aimdk_msgs import error): {exc}")

    # --- Aligned RGB-D + Head Yaw Sync Callbacks (Phase 4A) ---

    def _on_rgbd_rgb(self, msg: CompressedImage) -> None:
        if msg.data:
            raw = bytes(msg.data)
            self._rgbd_cache.push_rgb(_stamp_to_sec(msg.header.stamp), raw)
            if self.enable_vision:
                self._on_camera_compressed("rgbd_head", msg, raw_bytes=raw)

    def _on_camera_compressed(
        self, camera_id: str, msg: CompressedImage, raw_bytes: Optional[bytes] = None
    ) -> None:
        raw = raw_bytes if raw_bytes is not None else bytes(getattr(msg, "data", b"") or b"")
        if not raw:
            return
        now = time.time()
        with self._cam_lock:
            self._cam_cache[camera_id] = (now, raw)
            self._cam_rx_counts[camera_id] = self._cam_rx_counts.get(camera_id, 0) + 1
        self._vision_rx_count += 1

    def _check_camera_qos_matches(self) -> None:
        """If cross-SoC publisher (e.g. soc2 rgb_front) uses RELIABLE and we have 0 rx frames, match RELIABLE QoS."""
        if ReliabilityPolicy is None or QoSProfile is None:
            return
        all_settled = True
        for cam_id, (topic, sub, mode) in list(self._cam_subs.items()):
            if mode == "reliable":
                continue
            with self._cam_lock:
                rx = self._cam_rx_counts.get(cam_id, 0)
            if rx > 0:
                continue
            all_settled = False
            try:
                pubs = self.get_publishers_info_by_topic(topic)
                if pubs and all(p.qos_profile.reliability == ReliabilityPolicy.RELIABLE for p in pubs):
                    try:
                        self.destroy_subscription(sub)
                    except Exception:
                        pass
                    rel_qos = QoSProfile(
                        reliability=ReliabilityPolicy.RELIABLE,
                        durability=DurabilityPolicy.VOLATILE,
                        history=HistoryPolicy.KEEP_LAST,
                        depth=1,
                    )
                    new_sub = self.create_subscription(
                        CompressedImage,
                        topic,
                        lambda m, cid=cam_id: self._on_camera_compressed(cid, m),
                        rel_qos,
                        callback_group=self._vision_cb_group,
                    )
                    self._cam_subs[cam_id] = (topic, new_sub, "reliable")
                    self.get_logger().info(f"Switched {cam_id} ({topic}) subscription to RELIABLE QoS")
            except Exception:
                pass
        if all_settled and self._cam_qos_timer is not None:
            try:
                self.destroy_timer(self._cam_qos_timer)
            except Exception:
                pass
            self._cam_qos_timer = None

    def _check_audio_qos_match(self) -> None:
        """Switch LocalVQE subscription to RELIABLE once if publisher is exclusively RELIABLE and 0 pkts arrived."""
        if ReliabilityPolicy is None or QoSProfile is None or self._vqe_sub is None:
            return
        if self._vqe_rx_count > 0 or self._vqe_qos_mode == "reliable":
            if self._audio_qos_timer is not None:
                try:
                    self.destroy_timer(self._audio_qos_timer)
                except Exception:
                    pass
                self._audio_qos_timer = None
            return
        try:
            from aimdk_msgs.msg import ProcessedAudioOutput  # type: ignore

            pubs = self.get_publishers_info_by_topic(self._vqe_topic)
            if pubs and all(p.qos_profile.reliability == ReliabilityPolicy.RELIABLE for p in pubs):
                try:
                    self.destroy_subscription(self._vqe_sub)
                except Exception:
                    pass
                rel_qos = QoSProfile(
                    reliability=ReliabilityPolicy.RELIABLE,
                    durability=DurabilityPolicy.VOLATILE,
                    history=HistoryPolicy.KEEP_LAST,
                    depth=50,
                )
                self._vqe_sub = self.create_subscription(
                    ProcessedAudioOutput,
                    self._vqe_topic,
                    self._on_processed_audio,
                    rel_qos,
                    callback_group=self._audio_cb_group,
                )
                self._vqe_qos_mode = "reliable"
                self.get_logger().info(f"Switched LocalVQE ({self._vqe_topic}) subscription to RELIABLE QoS")
        except Exception:
            pass

    def _on_tour_status(self, msg: Any) -> None:
        muted = bool(getattr(msg, "muted", False))
        st = str(getattr(msg, "state", "") or "").upper()
        with self._state_lock:
            self._robot_muted = muted
            self._robot_paused = st == "PAUSED"

    def _on_hal_telemetry_motion(self, msg: Any) -> None:
        try:
            payload = json.loads(str(getattr(msg, "data", "") or "{}"))
            if isinstance(payload, dict):
                moving = bool(
                    payload.get("motion_active")
                    or payload.get("teleop_active")
                    or payload.get("external_vel_active")
                    or str(payload.get("nav_state") or "").upper() in ("NAVIGATING", "RETURNING", "ALIGNING")
                )
                now = time.monotonic()
                self._robot_moving = moving
                if moving:
                    self._robot_moving_until = max(float(getattr(self, "_robot_moving_until", -1e9)), now + 2.5)
        except Exception:
            pass

    def _on_barge_in_config(self, msg: Any) -> None:
        try:
            payload = json.loads(str(getattr(msg, "data", "") or "{}"))
            if isinstance(payload, dict):
                lock = getattr(self, "_state_lock", None)

                def _apply() -> tuple[bool, float]:
                    if "allow_barge_in" in payload:
                        self.allow_barge_in = bool(payload["allow_barge_in"])
                        self.suppress_vqe_during_playback = not self.allow_barge_in
                    raw_rms = payload.get("barge_in_min_rms", payload.get("min_rms"))
                    if raw_rms is not None:
                        self.barge_in_min_rms = max(120.0, min(2000.0, float(raw_rms)))
                    if "vqe_stitch_window_s" in payload:
                        self.vqe_stitch_window_s = max(0.0, min(2.0, float(payload["vqe_stitch_window_s"])))
                    if "force_capture_vad" in payload:
                        self._force_capture_vad = bool(payload["force_capture_vad"])
                    if "builtin_voice_enabled" in payload:
                        self._builtin_voice_active = bool(payload["builtin_voice_enabled"])
                    return bool(getattr(self, "allow_barge_in", False)), float(getattr(self, "barge_in_min_rms", 340.0))

                if lock is not None:
                    with lock:
                        allow, min_rms = _apply()
                else:
                    allow, min_rms = _apply()
                self.get_logger().info(
                    f"Runtime LocalVQE barge-in updated: allow_barge_in={allow}, min_rms={min_rms:.1f}, "
                    f"stitch={float(getattr(self, 'vqe_stitch_window_s', 0.0)):.2f}s"
                )
        except Exception:
            pass

    def should_block_mic_pickup(self) -> tuple[bool, str]:
        lock = getattr(self, "_state_lock", None)
        if lock is not None:
            with lock:
                muted = bool(getattr(self, "_robot_muted", False))
                paused = bool(getattr(self, "_robot_paused", False))
                block_paused = bool(getattr(self, "block_mic_when_paused", True))
                builtin_active = bool(getattr(self, "_builtin_voice_active", False))
        else:
            muted = bool(getattr(self, "_robot_muted", False))
            paused = bool(getattr(self, "_robot_paused", False))
            block_paused = bool(getattr(self, "block_mic_when_paused", True))
            builtin_active = bool(getattr(self, "_builtin_voice_active", False))
        if muted:
            return True, "muted"
        if builtin_active:
            return True, "builtin_voice_active"
        if block_paused and paused:
            return True, "paused"
        return False, ""

    def _on_locator_front_info(self, msg: CameraInfo) -> None:
        from agibot_x2_hal.lidar_safety import parse_camera_info_intrinsics

        intr, _ = parse_camera_info_intrinsics(msg)
        if intr is not None:
            fx, fy, cx, cy, w, h = intr
            with self._cam_lock:
                self._front_intrinsics = CameraIntrinsics(w, h, fx, fy, cx, cy)

    def _activate_locator_sensor_subs(self, ttl_s: float = 15.0) -> None:
        """Bind on-demand RGB-D depth and chest lidar subs for a locate burst."""
        cfg = getattr(self, "_locator_sensor_cfg", None)
        if cfg is None:
            return
        pc2_cls, img_cls, qos, depth_topic = cfg
        lock = getattr(self, "_locator_sub_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._locator_sub_lock = lock
        with lock:
            self._locator_burst_until = max(
                float(getattr(self, "_locator_burst_until", 0.0)),
                time.monotonic() + max(1.0, float(ttl_s)),
            )
            if getattr(self, "_locator_lidar_sub", None) is None:
                try:
                    self._locator_lidar_sub = self.create_subscription(
                        pc2_cls,
                        "/aima/hal/sensor/lidar_chest_front/lidar_pointcloud",
                        self._on_locator_lidar,
                        qos,
                        callback_group=self._aux_cb_group,
                    )
                except Exception:
                    self._locator_lidar_sub = None
            if getattr(self, "_rgbd_depth_sub", None) is None:
                try:
                    self._rgbd_depth_sub = self.create_subscription(
                        img_cls,
                        depth_topic,
                        self._on_rgbd_depth,
                        qos,
                        callback_group=self._aux_cb_group,
                    )
                except Exception:
                    self._rgbd_depth_sub = None

    def _maybe_teardown_locator_sensor_subs(self) -> None:
        """Unsubscribe on-demand locator depth/lidar streams once the burst window expires."""
        lock = getattr(self, "_locator_sub_lock", None)
        if lock is None:
            return
        with lock:
            if time.monotonic() <= float(getattr(self, "_locator_burst_until", 0.0)):
                return
            if getattr(self, "_locator_lidar_sub", None) is not None:
                try:
                    self.destroy_subscription(self._locator_lidar_sub)
                except Exception:
                    pass
                self._locator_lidar_sub = None
            if getattr(self, "_rgbd_depth_sub", None) is not None:
                try:
                    self.destroy_subscription(self._rgbd_depth_sub)
                except Exception:
                    pass
                self._rgbd_depth_sub = None

    def _on_locator_lidar(self, msg: PointCloud2) -> None:
        now = time.monotonic()
        if now - self._last_locator_lidar_mono < 0.20:
            return
        self._last_locator_lidar_mono = now
        with self._cam_lock:
            self._locator_lidar = (time.time(), msg)

    def _locator_front_observation(self) -> Optional[Dict[str, Any]]:
        with self._cam_lock:
            front = self._cam_cache.get("rgb_front")
            lidar = self._locator_lidar
            intrinsics = self._front_intrinsics
        if not front or time.time() - front[0] > 1.5:
            return None
        yaw, _ = self._rgbd_cache.get_head_yaw()
        points = None
        if lidar and abs(front[0] - lidar[0]) <= 0.25:
            points = transform_chest_lidar_to_base(extract_pointcloud2_xyz(lidar[1]))
        return {"jpeg": front[1], "yaw_rad": yaw, "intrinsics": intrinsics, "lidar_base_xyz": points}

    def _on_rgbd_depth(self, msg: Image) -> None:
        now = time.monotonic()
        if (now - self._last_depth_proc_ts) < 0.25:
            return
        self._last_depth_proc_ts = now
        try:
            u16 = _depth_msg_to_u16(msg)
        except Exception:
            return
        if u16 is not None:
            self._rgbd_cache.push_depth(_stamp_to_sec(msg.header.stamp), u16)

    def _on_rgbd_info(self, msg: CameraInfo) -> None:
        from agibot_x2_hal.lidar_safety import parse_camera_info_intrinsics

        intr, _ = parse_camera_info_intrinsics(msg)
        if intr is not None:
            fx, fy, cx, cy, w, h = intr
            self._rgbd_cache.set_intrinsics(
                CameraIntrinsics(width=w, height=h, fx=fx, fy=fy, cx=cx, cy=cy),
                from_camera_info=True,
            )

    def _on_head_joint_state(self, msg: Any) -> None:
        now = time.monotonic()
        if (now - self._last_head_joint_proc_ts) < 0.1:
            return
        self._last_head_joint_proc_ts = now
        yaw = extract_head_yaw_from_joint_msg(msg, sign=self.head_yaw_sign)
        if yaw is not None:
            self._rgbd_cache.update_joint_head_yaw(yaw)

    def _poll_head_tf(self) -> None:
        if self._tf_buffer is None:
            return
        try:
            import rclpy.time  # type: ignore

            tf_msg = self._tf_buffer.lookup_transform("base_link", "rgbd_head_front", rclpy.time.Time())
            rot = tf_msg.transform.rotation
            yaw = extract_yaw_from_tf_quat(float(rot.x), float(rot.y), float(rot.z), float(rot.w), forward_axis="z")
            self._rgbd_cache.update_tf_head_yaw(yaw * self.head_yaw_sign)
        except Exception:
            pass

    def _start_locator_http_server(self, port: int) -> None:
        locator = self._rgbd_locator
        cache = self._rgbd_cache
        node_ref = self

        class _LocatorHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    self._send_json(200, {"healthy": True, "detector_url": locator.detector_url, "cache": cache.stats()})
                    return
                if self.path.startswith("/latest_frame"):
                    parsed = urlparse(self.path)
                    req_src = (parse_qs(parsed.query).get("source") or [""])[0].strip()
                    latest = None
                    rot_deg = locator.image_rotate_deg
                    if req_src in ("rgb_front", "rgb_rear", "rgbd_head"):
                        with node_ref._cam_lock:
                            cached = node_ref._cam_cache.get(req_src)
                        if cached is not None and (time.time() - cached[0]) <= 2.5:
                            latest = cached
                            rot_deg = locator.image_rotate_deg if req_src == "rgbd_head" else 0
                    if latest is None and not req_src:
                        latest = cache.get_latest_rgb()
                    if latest is None:
                        self._send_json(
                            200,
                            {
                                "available": False,
                                "image_b64": "",
                                "timestamp_s": None,
                                "age_s": None,
                                "camera_id": req_src or "rgbd_head",
                                "source": "none",
                            },
                        )
                        return
                    ts_s, raw_jpeg = latest
                    scaled = _maybe_downscale_jpeg(
                        raw_jpeg,
                        max_width=640,
                        quality=68,
                        rotate_deg=rot_deg,
                    )
                    eff_ts = float(ts_s) if float(ts_s) >= 1e9 else time.time()
                    cam_used = req_src or "rgbd_head"
                    self._send_json(
                        200,
                        {
                            "available": True,
                            "image_b64": base64.b64encode(scaled).decode("ascii"),
                            "timestamp_s": eff_ts,
                            "age_s": round(max(0.0, time.time() - eff_ts), 2),
                            "camera_id": cam_used,
                            "source": f"onboard_{cam_used}_cache",
                        },
                    )
                    return
                self._send_json(404, {"detail": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/locate":
                    self._send_json(404, {"detail": "not found"})
                    return
                try:
                    if hasattr(node_ref, "_activate_locator_sensor_subs"):
                        node_ref._activate_locator_sensor_subs(ttl_s=15.0)
                        deadline = time.monotonic() + 0.6
                        while time.monotonic() < deadline:
                            lidar_fresh = (
                                getattr(node_ref, "_locator_lidar", None) is not None
                                and (time.monotonic() - float(getattr(node_ref, "_last_locator_lidar_mono", -1e9))) < 1.5
                            )
                            depth_ok = False
                            if hasattr(cache, "get_latest_depth"):
                                dl = cache.get_latest_depth()
                                if dl is not None:
                                    depth_ok = True
                            if lidar_fresh and depth_ok:
                                break
                            time.sleep(0.03)
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    payload = json.loads(raw.decode("utf-8"))
                    obj_name = str(payload.get("object_name", "") or payload.get("query", "")).strip()
                    prompt_en = str(payload.get("prompt_en", "") or "").strip()
                    conf_thresh = float(payload.get("conf_thresh", 0.25))
                    res = locator.locate_object(obj_name, conf_thresh=conf_thresh, prompt_en=prompt_en)
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(400, {"found": False, "error": str(exc)})

        try:
            srv = ThreadingHTTPServer(("0.0.0.0", int(port)), _LocatorHandler)
            self._locator_srv = srv
            threading.Thread(target=srv.serve_forever, daemon=True).start()
        except Exception as exc:
            self.get_logger().warn(f"Failed starting onboard RGB-D locator HTTP server on :{port}: {exc}")

    # --- Existing RGB Stream + LocalVQE Bridges ---

    def _vision_worker(self) -> None:
        sess = requests.Session()
        consec_fail = 0
        while not self._stop_event.is_set():
            now_mono = time.monotonic()
            is_boost = now_mono < self._boost_until
            target_fps = self.boost_fps if is_boost else self.baseline_fps
            period_s = 1.0 / max(0.1, target_fps)
            elapsed = now_mono - self._last_vision_send_ts
            if elapsed < period_s:
                self._stop_event.wait(min(0.25, period_s - elapsed))
                continue

            now_wall = time.time()
            with self._cam_lock:
                snapshot = {
                    cid: cached
                    for cid, cached in self._cam_cache.items()
                    if (now_wall - cached[0]) <= 5.0 and cached[1]
                }
            if not snapshot:
                if self._vision_diag_ts > 0.0 and (now_mono - self._vision_diag_ts) >= 30.0:
                    self._vision_diag_ts = now_mono
                    self.get_logger().info(
                        f"Vision status: rx={self._cam_rx_counts} sent={self._vision_sent_ok} "
                        f"fail={self._vision_sent_fail} err={self._vision_last_err or 'waiting_frames'}"
                    )
                self._stop_event.wait(0.25)
                continue

            self._last_vision_send_ts = now_mono
            self._vision_seq += 1
            batch_id = f"sync_{self._vision_seq}"
            reason = "vad_boost" if is_boost else "baseline"
            for cid in ("rgb_front", "rgbd_head", "rgb_rear"):
                item = snapshot.get(cid)
                if item is None:
                    continue
                _ts_cam, raw_jpeg = item
                rot_deg = self.rgbd_rotate_deg if cid == "rgbd_head" else 0
                try:
                    scaled = _maybe_downscale_jpeg(
                        raw_jpeg,
                        max_width=640,
                        quality=72 if is_boost else 65,
                        rotate_deg=rot_deg,
                    )
                    b64 = base64.b64encode(scaled).decode("ascii")
                    t0 = time.monotonic()
                    resp = sess.post(
                        f"{self.brain_server_url}/v1/vision/frame",
                        json={
                            "timestamp_s": now_wall,
                            "frame_id": f"x2_{cid}_{self._vision_seq}",
                            "camera_id": cid,
                            "batch_id": batch_id,
                            "is_hd": is_boost,
                            "image_b64": b64,
                            "reason": reason,
                            "trigger_boost": False,
                        },
                        timeout=(2.0, 3.0),
                    )
                    resp.raise_for_status()
                    self._vision_sent_ok += 1
                    self._vision_last_rtt_ms = (time.monotonic() - t0) * 1000.0
                    self._vision_last_err = ""
                    consec_fail = 0
                except Exception as exc:
                    self._vision_sent_fail += 1
                    self._vision_last_err = f"{cid}:{exc}"
                    consec_fail += 1
                    if consec_fail >= 4:
                        consec_fail = 0
                        try:
                            sess.close()
                        except Exception:
                            pass
                        sess = requests.Session()
                    break

            now2 = time.monotonic()
            if self._vision_diag_ts == 0.0 or (now2 - self._vision_diag_ts) >= 30.0:
                self._vision_diag_ts = now2
                self.get_logger().info(
                    f"Vision status: rx={self._cam_rx_counts} sent={self._vision_sent_ok} "
                    f"fail={self._vision_sent_fail} last_rtt_ms={self._vision_last_rtt_ms:.1f} "
                    f"err={self._vision_last_err or 'none'}"
                )

    def _is_speaker_playing_now(self, now: float) -> bool:
        playing, _ = self._play_state_gate.is_speaker_playing(now, ref_rms=0.0, use_ref_auto_heal=False)
        return playing or ((now - self._last_ref_active_ts) < 0.75)

    def _get_vqe_stream(self, stream_id: int) -> dict[str, Any]:
        streams = getattr(self, "_vqe_streams", None)
        if streams is None:
            streams = {}
            self._vqe_streams = streams
        st = streams.get(stream_id)
        if st is None:
            init_buf = bytearray(getattr(self, "_pcm_buf", b"")) if (stream_id == 0 and not streams) else bytearray()
            st = {
                "pcm_buf": init_buf,
                "sq_sum": float(getattr(self, "_pcm_sq_sum", 0.0)) if (stream_id == 0 and not streams) else 0.0,
                "sample_count": int(getattr(self, "_pcm_sample_count", 0)) if (stream_id == 0 and not streams) else 0,
                "in_speech": bool(getattr(self, "_in_speech", False)) if (stream_id == 0 and not streams) else False,
                "barge_in_sent": bool(getattr(self, "_barge_in_sent", False)) if (stream_id == 0 and not streams) else False,
                "started_during_playback": bool(getattr(self, "_vqe_started_during_playback", False))
                if (stream_id == 0 and not streams)
                else False,
            }
            streams[stream_id] = st
            # Cap tracked stream IDs to avoid unbounded growth on corrupt headers
            if len(streams) > 8:
                for old_sid in list(streams.keys()):
                    if old_sid != stream_id and not streams[old_sid]["in_speech"]:
                        streams.pop(old_sid, None)
                        if len(streams) <= 8:
                            break
        return st

    def _reset_vqe_stream(self, st: dict[str, Any]) -> None:
        st["pcm_buf"] = bytearray()
        st["sq_sum"] = 0.0
        st["sample_count"] = 0

    def _append_vqe_stream_pcm(self, st: dict[str, Any], chunk: bytes) -> None:
        if not chunk:
            return
        buf: bytearray = st["pcm_buf"]
        remaining = self.max_speech_bytes - len(buf)
        if remaining <= 0:
            return
        slice_bytes = chunk[:remaining]
        buf.extend(slice_bytes)
        sq_sum, cnt = _pcm16_sq_sum_and_count(slice_bytes)
        st["sq_sum"] = float(st["sq_sum"]) + sq_sum
        st["sample_count"] = int(st["sample_count"]) + cnt

    @staticmethod
    def _stream_vqe_rms(st: dict[str, Any]) -> float:
        cnt = int(st.get("sample_count", 0))
        if cnt <= 0:
            return 0.0
        return math.sqrt(float(st.get("sq_sum", 0.0)) / float(cnt))

    def _sync_vqe_legacy_attrs(self, st: dict[str, Any]) -> None:
        streams = getattr(self, "_vqe_streams", None) or {}
        self._pcm_buf = st["pcm_buf"]
        self._pcm_sq_sum = float(st["sq_sum"])
        self._pcm_sample_count = int(st["sample_count"])
        self._in_speech = any(bool(s.get("in_speech")) for s in streams.values()) if streams else bool(st["in_speech"])
        self._barge_in_sent = bool(st["barge_in_sent"])
        self._vqe_started_during_playback = bool(st["started_during_playback"])

    def _reset_vqe_pcm(self) -> None:
        self._pcm_buf = bytearray()
        self._pcm_sq_sum = 0.0
        self._pcm_sample_count = 0
        streams = getattr(self, "_vqe_streams", None)
        if streams:
            for st in streams.values():
                self._reset_vqe_stream(st)

    def _publish_audio_heartbeat(self, source: str, *, stream_id: int = 0) -> None:
        layout = getattr(self, "_last_capture_layout", None)
        layout_str = f"{layout[0]}ch({layout[1]}m+{layout[2]}r)" if layout else ""
        vad = getattr(self, "_capture_vad", None)
        nf = round(float(getattr(vad, "noise_floor", 0.0)), 1) if vad is not None else 0.0
        payload = json.dumps(
            {
                "source": str(source),
                "stream_id": int(stream_id),
                "vqe_rx_count": int(getattr(self, "_vqe_rx_count", 0)),
                "capture_layout": layout_str,
                "noise_floor": nf,
            },
            ensure_ascii=False,
        )
        self.vqe_hb_pub.publish(String(data=payload))

    def _has_active_vqe_publisher(self, now: float) -> bool:
        """Check at ~0.5Hz whether an upstream LocalVQE publisher exists on /agent/process_audio_output."""
        last_chk = float(getattr(self, "_vqe_pub_check_ts", -1e9))
        if (now - last_chk) < 2.0:
            return int(getattr(self, "_vqe_pub_count_cached", 0)) > 0
        topic = str(getattr(self, "_vqe_topic", "/agent/process_audio_output") or "/agent/process_audio_output")
        cnt = 0
        try:
            cp_fn = getattr(self, "count_publishers", None)
            if callable(cp_fn):
                cnt = int(cp_fn(topic) or 0)
            else:
                gpi_fn = getattr(self, "get_publishers_info_by_topic", None)
                if callable(gpi_fn):
                    cnt = len(gpi_fn(topic) or ())
        except Exception:
            cnt = 0
        self._vqe_pub_check_ts = now
        self._vqe_pub_count_cached = cnt
        return cnt > 0

    def _ensure_stitch_lock(self) -> Any:
        lock = getattr(self, "_vqe_stitch_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._vqe_stitch_lock = lock
        return lock

    def _ensure_audio_q_lock(self) -> Any:
        lock = getattr(self, "_audio_q_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._audio_q_lock = lock
        return lock

    def _enqueue_audio_wav(self, wav_bytes: bytes, *, source: str = "vqe", stream_id: int = 0) -> bool:
        lock = X2MultimodalBridge._ensure_audio_q_lock(self)
        dropped = False
        with lock:
            try:
                self._audio_q.put_nowait(wav_bytes)
            except queue.Full:
                try:
                    self._audio_q.get_nowait()
                    dropped = True
                except queue.Empty:
                    pass
                try:
                    self._audio_q.put_nowait(wav_bytes)
                except queue.Full:
                    self._audio_drop_count = int(getattr(self, "_audio_drop_count", 0)) + 1
                    self._audio_last_drop_reason = "queue_full_drop_new"
                    self.get_logger().warn(
                        f"Audio queue full, dropped new utterance (source={source}, stream={stream_id}, total_drops={self._audio_drop_count})"
                    )
                    return False
            if dropped:
                self._audio_drop_count = int(getattr(self, "_audio_drop_count", 0)) + 1
                self._audio_last_drop_reason = "queue_full_replaced_oldest"
                self.get_logger().warn(
                    f"Audio queue full, replaced oldest utterance (source={source}, stream={stream_id}, total_drops={self._audio_drop_count})"
                )
            self._audio_enqueue_count = int(getattr(self, "_audio_enqueue_count", 0)) + 1
        return True

    def get_audio_queue_stats(self) -> Dict[str, Any]:
        lock = X2MultimodalBridge._ensure_audio_q_lock(self)
        with lock:
            return {
                "queue_size": int(self._audio_q.qsize()),
                "queue_maxsize": int(self._audio_q.maxsize),
                "enqueue_count": int(getattr(self, "_audio_enqueue_count", 0)),
                "drop_count": int(getattr(self, "_audio_drop_count", 0)),
                "last_drop_reason": str(getattr(self, "_audio_last_drop_reason", "")),
            }

    def _cancel_vqe_stitch_timer(self, *, clear_buf: bool = False) -> None:
        with X2MultimodalBridge._ensure_stitch_lock(self):
            tmr = getattr(self, "_vqe_stitch_timer", None)
            self._vqe_stitch_timer = None
            if clear_buf and hasattr(self, "_vqe_stitch_buf"):
                self._vqe_stitch_buf.clear()
        if tmr is not None:
            try:
                tmr.cancel()
            except Exception:
                pass

    def _restart_vqe_stitch_timer_if_pending(self) -> None:
        stitch_s = float(getattr(self, "vqe_stitch_window_s", 0.0) or 0.0)
        if stitch_s <= 0.0:
            return
        with X2MultimodalBridge._ensure_stitch_lock(self):
            buf = getattr(self, "_vqe_stitch_buf", None)
            if not buf or getattr(self, "_vqe_stitch_timer", None) is not None:
                return
            tmr = threading.Timer(stitch_s, self._flush_stitched_vqe_utterance)
            tmr.daemon = True
            self._vqe_stitch_timer = tmr
            tmr.start()

    def _flush_stitched_vqe_utterance(self) -> None:
        with X2MultimodalBridge._ensure_stitch_lock(self):
            self._vqe_stitch_timer = None
            buf = getattr(self, "_vqe_stitch_buf", None)
            pcm = bytes(buf) if buf else b""
            if buf is not None:
                buf.clear()
            sid = int(getattr(self, "_vqe_stitch_stream_id", 0))
            rms = float(getattr(self, "_vqe_stitch_rms", 0.0))
            self._vqe_stitch_rms = 0.0
        if not pcm:
            return
        # Check if blocked during stitch window
        if self.should_block_mic_pickup()[0]:
            return
        wav_bytes = _encode_wav_pcm16_16k(pcm)
        self.get_logger().info(
            f"Dispatching LocalVQE utterance (stream={sid}, {len(pcm)}B PCM, rms={rms:.1f}) -> {self.console_url}"
        )
        X2MultimodalBridge._enqueue_audio_wav(self, wav_bytes, source="vqe_stitched", stream_id=sid)

    def _enqueue_or_stitch_vqe_pcm(self, pcm: bytes, *, stream_id: int, vqe_rms: float) -> None:
        stitch_s = float(getattr(self, "vqe_stitch_window_s", 0.0) or 0.0)
        if stitch_s <= 0.0:
            self.get_logger().info(
                f"Dispatching LocalVQE utterance (stream={stream_id}, {len(pcm)}B PCM, rms={vqe_rms:.1f}) -> {self.console_url}"
            )
            wav_bytes = _encode_wav_pcm16_16k(pcm)
            X2MultimodalBridge._enqueue_audio_wav(self, wav_bytes, source="vqe", stream_id=stream_id)
            return

        gap_silence = b"\x00" * (16000 * 2 * 120 // 1000)
        max_stitch_bytes = int(getattr(self, "max_speech_bytes", 16000 * 2 * 12))
        flush_now = False
        with X2MultimodalBridge._ensure_stitch_lock(self):
            X2MultimodalBridge._cancel_vqe_stitch_timer(self, clear_buf=False)
            if not hasattr(self, "_vqe_stitch_buf"):
                self._vqe_stitch_buf = bytearray()
            if self._vqe_stitch_buf:
                self._vqe_stitch_buf.extend(gap_silence)
            self._vqe_stitch_buf.extend(pcm[: max(0, max_stitch_bytes - len(self._vqe_stitch_buf))])
            self._vqe_stitch_stream_id = int(stream_id)
            self._vqe_stitch_rms = max(float(getattr(self, "_vqe_stitch_rms", 0.0)), float(vqe_rms))
            if len(self._vqe_stitch_buf) >= max_stitch_bytes:
                flush_now = True
            else:
                tmr = threading.Timer(stitch_s, self._flush_stitched_vqe_utterance)
                tmr.daemon = True
                self._vqe_stitch_timer = tmr
                tmr.start()
        if flush_now:
            self._flush_stitched_vqe_utterance()

    def _on_processed_audio(self, msg: Any) -> None:
        now = time.monotonic()
        if getattr(self, '_force_capture_vad', False):
            return
        vad_val = getattr(getattr(msg, 'audio_vad_state', None), 'value', None)
        chunk = bytes(getattr(msg, 'audio_data', None) or b'')
        if vad_val not in (0, 1, 2, 3) or len(chunk) % 2 or (not chunk and vad_val != 3):
            return
        stream_id = int(getattr(msg, "stream_id", 0) or 0)
        st = self._get_vqe_stream(stream_id)
        if not chunk and not st['in_speech']:
            return
        if getattr(self, '_vqe_stale_warned', False):
            self.get_logger().info('LocalVQE valid stream recovered')
            self._vqe_stale_warned = False
        self._last_vqe_stream_id = stream_id
        self._last_vqe_rx_ts = now
        self._vqe_rx_count = getattr(self, "_vqe_rx_count", 0) + 1
        self._capture_vad.reset_speech()
        if (now - self._last_vqe_hb_ts) >= 3.0:
            self._last_vqe_hb_ts = now
            self._publish_audio_heartbeat("vqe_primary", stream_id=stream_id)

        blocked, _why = self.should_block_mic_pickup()
        if blocked:
            self._cancel_vqe_stitch_timer(clear_buf=True)
            self._reset_vqe_pcm()
            for s in getattr(self, "_vqe_streams", {}).values():
                s["in_speech"] = False
                s["barge_in_sent"] = False
                s["started_during_playback"] = False
            self._sync_vqe_legacy_attrs(st)
            return

        if vad_val == 0:
            return

        speaker_now = self._is_speaker_playing_now(now)
        lock = getattr(self, "_state_lock", None)
        if lock is not None:
            with lock:
                allow_barge = bool(getattr(self, "allow_barge_in", False))
                suppress_vqe = bool(getattr(self, "suppress_vqe_during_playback", False))
                barge_min_rms = float(getattr(self, "barge_in_min_rms", 340.0))
                worker_busy = bool(self._audio_worker_busy)
        else:
            allow_barge = bool(getattr(self, "allow_barge_in", False))
            suppress_vqe = bool(getattr(self, "suppress_vqe_during_playback", False))
            barge_min_rms = float(getattr(self, "barge_in_min_rms", 340.0))
            worker_busy = bool(self._audio_worker_busy)
        barge_min_bytes = int(getattr(self, "barge_in_min_bytes", int(16000 * 2 * 0.45)))
        barge_in_active = bool(allow_barge and not suppress_vqe)
        if (not barge_in_active) and (speaker_now or worker_busy):
            self._reset_vqe_stream(st)
            st["in_speech"] = False
            st["barge_in_sent"] = False
            st["started_during_playback"] = True
            self._sync_vqe_legacy_attrs(st)
            return

        silero = getattr(self, "_silero_vad", None)
        barge_silero_prob = float(getattr(self, "vqe_barge_in_silero_prob", 0.72))

        if vad_val == 1:  # AUDIO_VAD_STATE_BEGIN
            # Cancel pending stitch flush so back-to-back SSPE fragments combine seamlessly
            self._cancel_vqe_stitch_timer(clear_buf=False)
            self._reset_vqe_stream(st)
            self._append_vqe_stream_pcm(st, chunk)
            st["in_speech"] = True
            st["barge_in_sent"] = False
            # Track acoustic speaker playback separately from worker HTTP round-trip busy state
            st["started_during_playback"] = bool(speaker_now)
            self._boost_until = now + 8.0
            self._sync_vqe_legacy_attrs(st)
        elif vad_val == 2:  # AUDIO_VAD_STATE_PROCESSING
            self._cancel_vqe_stitch_timer(clear_buf=False)
            if not st["in_speech"]:
                self._reset_vqe_stream(st)
                st["in_speech"] = True
                st["barge_in_sent"] = False
                st["started_during_playback"] = bool(speaker_now)
            self._append_vqe_stream_pcm(st, chunk)
            self._boost_until = max(self._boost_until, now + 8.0)
            if (
                barge_in_active
                and (self._play_state_gate.is_playing or speaker_now)
                and not st["barge_in_sent"]
                and len(st["pcm_buf"]) >= barge_min_bytes
            ):
                cur_rms = self._stream_vqe_rms(st)
                if cur_rms >= barge_min_rms:
                    barge_ok = True
                    if silero is not None and silero.available:
                        rep_bi = silero.score_pcm16_16k(
                            bytes(st["pcm_buf"]),
                            speech_thresh=barge_silero_prob,
                            min_active_ms=64.0,
                        )
                        barge_ok = rep_bi.is_speech
                    if barge_ok:
                        st["barge_in_sent"] = True
                        self.get_logger().info(
                            f"LocalVQE barge-in triggered (stream={stream_id}, {len(st['pcm_buf'])}B, rms={cur_rms:.1f})"
                        )
                        threading.Thread(target=self._send_stop_speaking, daemon=True).start()
            self._sync_vqe_legacy_attrs(st)
        elif vad_val == 3:  # AUDIO_VAD_STATE_END
            self._append_vqe_stream_pcm(st, chunk)
            pcm = bytes(st["pcm_buf"])
            vqe_rms = self._stream_vqe_rms(st)
            started_in_pb = bool(st["started_during_playback"])
            was_barge_in = bool(st["barge_in_sent"])
            self._reset_vqe_stream(st)
            st["in_speech"] = False
            st["barge_in_sent"] = False
            st["started_during_playback"] = False
            self._sync_vqe_legacy_attrs(st)
            if started_in_pb and not was_barge_in:
                self.get_logger().info(
                    f"Ignored LocalVQE playback echo residual (stream={stream_id}, rms={vqe_rms:.1f})"
                )
                self._restart_vqe_stitch_timer_if_pending()
                return
            if len(pcm) >= self.min_speech_bytes:
                if 0 <= now - getattr(self, '_last_capture_dispatch_ts', -1e9) < .60:
                    self._restart_vqe_stitch_timer_if_pending()
                    return
                if np is not None:
                    samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.
                    eff_min_rms = max(1.0, float(self.vqe_min_rms))
                    _, rms, peak, silent = speech_gate(samples, 16000, eff_min_rms)
                    if silent:
                        self.get_logger().info(f'Ignored LocalVQE silence stream={stream_id} rms={rms:.6f} peak={peak:.6f}')
                        self._restart_vqe_stitch_timer_if_pending()
                        return
                elif vqe_rms < self.vqe_min_rms:
                    self.get_logger().info(
                        f"Ignored low-RMS LocalVQE utterance (stream={stream_id}, rms={vqe_rms:.1f} < {self.vqe_min_rms:.1f})"
                    )
                    self._restart_vqe_stitch_timer_if_pending()
                    return
                last_disp_ts = float(getattr(self, "_last_vqe_dispatch_ts", -1e9))
                last_disp_sid = int(getattr(self, "_last_vqe_dispatch_stream_id", 0))
                if stream_id != last_disp_sid and (now - last_disp_ts) < 0.60:
                    self.get_logger().info(
                        f"Deduped parallel LocalVQE stream (stream={stream_id}, prev={last_disp_sid})"
                    )
                    self._restart_vqe_stitch_timer_if_pending()
                    return
                self._last_vqe_dispatch_ts = now
                self._last_vqe_dispatch_stream_id = stream_id
                self._enqueue_or_stitch_vqe_pcm(pcm, stream_id=stream_id, vqe_rms=vqe_rms)
            else:
                self._restart_vqe_stitch_timer_if_pending()

    def _on_play_state(self, msg: Any) -> None:
        st_val = int(getattr(getattr(msg, "state", None), "value", 0))
        self._play_state_gate.on_play_state(st_val, time.monotonic())

    def _on_audio_capture(self, msg: Any) -> None:
        now = time.monotonic()
        blocked, _why = self.should_block_mic_pickup()
        if blocked:
            self._capture_vad.reset_speech()
            return
        raw_bytes = bytes(getattr(getattr(msg, "data", None), "data", b""))
        if not raw_bytes:
            return
        if getattr(self, "_capture_first_rx_ts", None) is None:
            self._capture_first_rx_ts = now
        self._capture_pkts_rx += 1
        info = getattr(msg, "info", None)
        total_ch, mic_ch, ref_ch = _resolve_capture_layout(
            int(getattr(info, "channels", 0) or 0),
            int(getattr(msg, "mic_channels", 0) or 0),
            int(getattr(msg, "ref_channels", 0) or 0),
        )
        layout = (total_ch, mic_ch, ref_ch)
        if layout != self._last_capture_layout:
            self._last_capture_layout = layout
            self._layout_changed_ts = now
            self._layout_early_diag_logged = 0
            self._diag_max_mic_rms = 0.0
            self._diag_max_ref_rms = 0.0
            self._diag_max_ch0_rms = 0.0
            self._diag_max_ch1_rms = 0.0
            outer_mic = total_ch == 2
            self._capture_vad.configure_profile(outer_mic=outer_mic)
            rate = int(getattr(info, "sample_rate", 16000) or 16000)
            profile_name = "outer_2ch" if outer_mic else "inner_6ch"
            self.get_logger().info(
                f"AudioCapture layout active: total_ch={total_ch} mic_ch={mic_ch} ref_ch={ref_ch} "
                f"rate={rate} profile={profile_name}"
            )

        is_outer_2ch = total_ch == 2
        ch0_rms = 0.0
        ch1_rms = 0.0
        if is_outer_2ch:
            # Verified via soc2 agent.log (sspe_aec_1mic_1ref_outgain4): outer_2ch uses
            # ch0 = wireless outer mic (1mic), ch1 = speaker reference loopback (1ref).
            # Strictly separate them so speaker playback on ch1 never triggers self-reply.
            ch0_pcm, ch0_rms, _ch1_pcm, ch1_rms = extract_outer_2ch_channels(raw_bytes)
            mic_pcm = ch0_pcm
            mic_rms = ch0_rms
            ref_rms = ch1_rms
            if ch0_rms > self._diag_max_ch0_rms:
                self._diag_max_ch0_rms = ch0_rms
            if ch1_rms > self._diag_max_ch1_rms:
                self._diag_max_ch1_rms = ch1_rms
        else:
            # Keep a single phase-coherent mic channel locked across the entire utterance (prevents 50Hz switching clicks!)
            locked_idx = max(0, min(int(getattr(self, "_capture_locked_mic_idx", 0)), max(0, mic_ch - 1)))
            mic_pcm, mic_rms, ref_rms = extract_capture_mic_and_ref(
                raw_bytes,
                mic_channels=mic_ch,
                ref_channels=ref_ch,
                total_channels=total_ch,
                mic_index=locked_idx,
            )
        if not mic_pcm:
            return
        if ref_rms >= 35.0:
            self._last_ref_active_ts = now
        if mic_rms > self._diag_max_mic_rms:
            self._diag_max_mic_rms = mic_rms
        if ref_rms > self._diag_max_ref_rms:
            self._diag_max_ref_rms = ref_rms

        lock = getattr(self, "_state_lock", None)
        if lock is not None:
            with lock:
                busy = self._audio_worker_busy or (now < self._audio_worker_cooldown_until)
        else:
            busy = self._audio_worker_busy or (now < self._audio_worker_cooldown_until)
        speaker_playing, auto_healed = self._play_state_gate.is_speaker_playing(
            now,
            ref_rms,
            use_ref_auto_heal=True,
        )
        if auto_healed:
            self.get_logger().warn(
                "Audio play_state=PLAYING stale while ref_rms<15 for 1.5s; auto-cleared echo gate"
            )

        vqe_pub_alive = (
            bool(getattr(self, "prefer_vqe_when_publisher_alive", True))
            and not bool(getattr(self, "_force_capture_vad", False))
            and self._has_active_vqe_publisher(now)
        )
        first_cap_ts = getattr(self, "_capture_first_rx_ts", None)
        stale_sec = float(getattr(self, "vqe_stale_fallback_sec", 12.0))
        vqe_seen = int(getattr(self, "_vqe_rx_count", 0)) > 0
        allow_stale_shadow = not (vqe_seen and bool(getattr(self, "capture_fallback_only_if_vqe_never_seen", True)))
        last_valid = max(float(first_cap_ts), self._last_vqe_rx_ts)
        stale = (now - last_valid) >= stale_sec
        # LocalVQE publishes speech events only on voice activity, never on silence.
        # Once LocalVQE has emitted valid PCM (`vqe_seen=True`) while its publisher stays alive,
        # keep vqe_primary locked and never hijack into raw 6-ch capture_vad on quiet gaps.
        robot_moving = bool(getattr(self, "_robot_moving", False)) or (
            now <= float(getattr(self, "_robot_moving_until", -1e9))
        )
        utterance: Optional[bytes] = None
        shadow = (
            vqe_pub_alive
            and stale
            and allow_stale_shadow
            and (not robot_moving)
            and getattr(self, 'enable_capture_fallback', True)
        )
        if vqe_pub_alive and (robot_moving or not allow_stale_shadow):
            self._capture_vad.reset_speech()
            if vqe_seen:
                self._vqe_stale_warned = False
        if shadow:
            utterance = self._capture_vad.feed(mic_pcm, mic_rms, ref_rms, now,
                                               busy=busy, speaker_playing=speaker_playing)
            if utterance or self._capture_vad.is_speaking:
                self._capture_fallback_last_active_ts = now
        if shadow and (utterance or self._capture_vad.is_speaking or getattr(self, '_vqe_stale_warned', False)):
            if (
                vqe_seen
                and getattr(self, "_vqe_stale_warned", False)
                and (not utterance)
                and (not self._capture_vad.is_speaking)
                and (now - float(getattr(self, "_capture_fallback_last_active_ts", 0.0))) >= 5.0
            ):
                self._vqe_stale_warned = False
                self._capture_vad.reset_speech()
            else:
                vqe_pub_alive = False
                if not getattr(self, "_vqe_stale_warned", False):
                    self._vqe_stale_warned = True
                    self._capture_fallback_last_active_ts = now
                    for stream in getattr(self, '_vqe_streams', {}).values():
                        self._reset_vqe_stream(stream)
                        stream['in_speech'] = False
                    self.get_logger().warn(
                        f"Capture speech without LocalVQE PCM after {stale_sec:.0f}s; engaging capture_vad fallback"
                    )
        vqe_recent = not stale and (now - self._last_vqe_rx_ts) < self.capture_vqe_idle_sec
        vqe_primary = (not bool(getattr(self, "_force_capture_vad", False))) and (
            vqe_pub_alive or vqe_recent or (not bool(getattr(self, "enable_capture_fallback", True)))
        )
        if vqe_primary:
            if not shadow:
                self._capture_vad.reset_speech()
            if (now - self._last_vqe_hb_ts) >= 3.0:
                self._last_vqe_hb_ts = now
                self._publish_audio_heartbeat(
                    "vqe_primary",
                    stream_id=int(getattr(self, "_last_vqe_stream_id", 0)),
                )
        else:
            if (now - self._last_vqe_hb_ts) >= 3.0:
                self._last_vqe_hb_ts = now
                self._publish_audio_heartbeat("capture_vad", stream_id=0)
            if not shadow:
                utterance = self._capture_vad.feed(mic_pcm, mic_rms, ref_rms, now,
                                                   busy=busy, speaker_playing=speaker_playing)

        since_layout = now - self._layout_changed_ts
        diag_interval = 5.0 if is_outer_2ch else 30.0
        early_due = is_outer_2ch and (
            (self._layout_early_diag_logged == 0 and since_layout >= 2.0)
            or (self._layout_early_diag_logged == 1 and since_layout >= 5.0)
        )
        if early_due:
            self._layout_early_diag_logged += 1
        if early_due or self._last_capture_diag_ts == 0.0 or (now - self._last_capture_diag_ts) >= diag_interval:
            elapsed_diag = max(0.01, now - self._last_capture_diag_ts) if self._last_capture_diag_ts > 0.0 else 0.0
            rx_hz = (
                (self._capture_pkts_rx - self._last_diag_pkts) / elapsed_diag
                if self._last_capture_diag_ts > 0.0
                else 0.0
            )
            self._last_capture_diag_ts = now
            self._last_diag_pkts = self._capture_pkts_rx
            mode_str = "vqe_primary" if vqe_primary else "capture_vad"
            if is_outer_2ch:
                self.get_logger().info(
                    f"AudioCapture status: pkts={self._capture_pkts_rx} rx_hz={rx_hz:.1f} mode={mode_str} "
                    f"layout=(total={total_ch},mic={mic_ch},ref={ref_ch}) "
                    f"ch0_rms={ch0_rms:.1f} max_ch0={self._diag_max_ch0_rms:.1f} "
                    f"ch1_rms={ch1_rms:.1f} max_ch1={self._diag_max_ch1_rms:.1f} "
                    f"noise_floor={self._capture_vad.noise_floor:.1f} "
                    f"player_playing={speaker_playing} busy={busy}"
                )
                if (
                    since_layout >= 10.0
                    and not speaker_playing
                    and self._diag_max_ch0_rms < 5.0
                ):
                    self.get_logger().warn(
                        "Outer 2ch mic ch0 silent (max_ch0<5); check wireless mic transmitter power/mute/pairing or receiver connection"
                    )
            else:
                self.get_logger().info(
                    f"AudioCapture status: pkts={self._capture_pkts_rx} rx_hz={rx_hz:.1f} mode={mode_str} "
                    f"layout=(total={total_ch},mic={mic_ch},ref={ref_ch}) "
                    f"mic_rms={mic_rms:.1f} max_mic_rms={self._diag_max_mic_rms:.1f} "
                    f"ref_rms={ref_rms:.1f} max_ref_rms={self._diag_max_ref_rms:.1f} "
                    f"noise_floor={self._capture_vad.noise_floor:.1f} "
                    f"player_playing={speaker_playing} busy={busy}"
                )
            self._diag_max_mic_rms = 0.0
            self._diag_max_ref_rms = 0.0
            self._diag_max_ch0_rms = 0.0
            self._diag_max_ch1_rms = 0.0
        if self._capture_vad.is_speaking:
            self._boost_until = max(self._boost_until, now + 8.0)
        if utterance:
            if 0 <= now - getattr(self, '_last_vqe_dispatch_ts', -1e9) < .60:
                return
            self._last_capture_dispatch_ts = now
            self.get_logger().info(
                f"Dispatching AudioCapture utterance ({len(utterance)}B PCM, "
                f"peak_rms={self._capture_vad.last_utterance_peak_rms:.1f}, "
                f"noise_floor={self._capture_vad.noise_floor:.1f}, ch={total_ch}) -> {self.console_url}"
            )
            wav_bytes = _encode_wav_pcm16_16k(utterance)
            self._enqueue_audio_wav(wav_bytes, source="audio_capture")

    def _send_stop_speaking(self) -> None:
        try:
            requests.post(
                f"{self.console_url}/api/command",
                json={"command": "stop_speaking"},
                timeout=1.5,
            )
        except Exception:
            pass

    def _audio_worker(self) -> None:
        from urllib.parse import urlsplit
        if urlsplit(self.console_url).hostname not in ('127.0.0.1', 'localhost', '::1', '192.168.1.200'):
            self.get_logger().error('Onboard microphone requires a local console')
            return
        sess = requests.Session()
        sess.trust_env = False
        while not self._stop_event.is_set():
            try:
                wav_bytes = self._audio_q.get(timeout=0.5)
            except queue.Empty:
                continue
            with self._state_lock:
                self._audio_worker_busy = True
            is_empty_tx = False
            try:
                if self.should_block_mic_pickup()[0]:
                    is_empty_tx = True
                    continue
                self.get_logger().info(f"Dispatching voice utterance ({len(wav_bytes)} bytes WAV) -> {self.console_url}")
                resp = sess.post(
                    f"{self.console_url}/api/audio/interact",
                    files={"audio": ("x2_mic.wav", wav_bytes, "audio/wav")},
                    data={"attach_recent_frames": "auto", "enable_tts": "true", "audio_source": "onboard_mic"},
                    timeout=(3.5, 28.0),
                    allow_redirects=False,
                )
                resp.raise_for_status()
                try:
                    rdata = resp.json()
                    tx, rep, is_empty_tx = _parse_interact_response(rdata)
                    if is_empty_tx:
                        self.get_logger().info(
                            f"Voice interact skipped empty/punct transcript={tx!r} (no cooldown)"
                        )
                    else:
                        self.get_logger().info(
                            f"Voice interact ok: transcript={tx!r}, reply={rep!r}"
                        )
                except Exception:
                    pass
            except Exception as exc:
                self.get_logger().warn(f"Voice audio interact failed: {exc}")
            finally:
                with self._state_lock:
                    self._audio_worker_cooldown_until = 0.0 if is_empty_tx else (time.monotonic() + 0.4)
                    self._audio_worker_busy = False

    def destroy_node(self) -> bool:
        self._stop_event.set()
        self._cancel_vqe_stitch_timer(clear_buf=True)
        if self._locator_srv is not None:
            try:
                self._locator_srv.shutdown()
                self._locator_srv.server_close()
            except Exception:
                pass
            self._locator_srv = None
        for thr in (self._vision_thread, self._audio_thread):
            if thr is not None and thr.is_alive():
                thr.join(timeout=1.5)
        return super().destroy_node()


def main(args: Optional[list[str]] = None) -> None:
    rclpy.init(args=args)
    node = X2MultimodalBridge()
    executor = MultiThreadedExecutor(num_threads=4) if MultiThreadedExecutor is not None else None
    if executor is not None:
        executor.add_node(node)
    try:
        if executor is not None:
            executor.spin()
        else:
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if executor is not None:
            try:
                executor.shutdown()
            except Exception:
                pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
