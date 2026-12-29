#!/usr/bin/env python3
"""Unitree G1 PC2 Media Bridge (Head D435i Camera + Onboard Mic + Onboard Speaker).

Reuses PC2's compiled ~/lab_guide/audio_bridge and ~/lab_guide/camera_bridge to connect
the real Unitree G1 hardware cleanly to the 5090 Tour Guide Web Console (:8090):
  1. D435i Camera -> POST http://<5090>:8090/api/vision/frame (~2 FPS live view + VLM)
  2. G1 Mic Multicast (239.168.123.161:5555) -> adaptive RMS VAD (echo-gated)
     -> POST http://<5090>:8090/api/audio/interact (audio_source=onboard_mic)
  3. Local HTTP Server (:19522) for 5090 g1_tour_bridge:
     - GET  /health
     - POST /speak  {"wav_b64": "...", "turn_id": "...", "chunk_index": 0, "replace": true}
     - POST /stop
     - POST /volume {"volume": 70}
"""
from __future__ import annotations

import audioop
import base64
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import queue
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple
import urllib.error
import urllib.request
import uuid
import wave

import numpy as np


def _is_isolated_filler(text: str) -> bool:
    """Reject isolated filler/noise recognitions when hands-free."""
    import re, unicodedata
    compact = re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", str(text or "")).casefold())
    if not compact:
        return True
    if compact in {"啊", "嗯", "哦", "噢", "呃", "额", "唔", "哎", "诶", "呀", "把", "有", "可", "是", "好", "对", "行", "yeah", "ok", "okay", "いや"}:
        return True
    return False


class _SileroVadHelper:
    """Optional lightweight Silero VAD ONNX neural speech gate (gracefully falls back to RMS if unavailable)."""

    def __init__(self, onnx_path: Path) -> None:
        self._sess = None
        self._state = None
        if not onnx_path.is_file():
            return
        try:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self._sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self.reset()
            print(f"[g1_pc2_media_bridge] Silero VAD ONNX enabled ({onnx_path.name})", flush=True)
        except Exception as exc:
            print(f"[g1_pc2_media_bridge] Silero VAD ONNX unavailable, using enhanced RMS VAD ({exc})", flush=True)
            self._sess = None

    @property
    def enabled(self) -> bool:
        return self._sess is not None

    def reset(self) -> None:
        if self._sess is not None:
            self._state = np.zeros((2, 1, 128), dtype=np.float32)

    def speech_prob(self, pcm_16k: bytes) -> float:
        if self._sess is None or not pcm_16k:
            return 1.0
        samples = np.frombuffer(pcm_16k, dtype="<i2").astype(np.float32) / 32768.0
        if len(samples) < 512:
            return 1.0
        self.reset()
        max_p = 0.0
        sr = np.array(16000, dtype=np.int64)
        for off in range(0, len(samples) - 511, 512):
            chunk = samples[off : off + 512].reshape(1, 512)
            out, self._state = self._sess.run(None, {"input": chunk, "state": self._state, "sr": sr})
            p = float(out[0, 0])
            if p > max_p:
                max_p = p
        return max_p


def _soft_limit_pcm16(pcm: bytes) -> bytes:
    """Adaptive RMS loudness boost + smooth tanh soft-limiter for crisp G1 speaker output."""
    if not pcm:
        return pcm
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if len(samples) == 0:
        return pcm
    target_rms = float(os.environ.get("G1_AUDIO_TARGET_RMS", "0.24"))
    max_gain = float(os.environ.get("G1_AUDIO_MAX_GAIN", "4.5"))
    min_gain = float(os.environ.get("G1_AUDIO_MIN_GAIN", "1.45"))
    # Measure active (non-silence) speech RMS so quiet pauses don't bias the gain
    active = samples[np.abs(samples) > 0.012]
    if len(active) >= 64:
        rms = float(np.sqrt(np.mean(active * active)))
        gain = max(min_gain, min(max_gain, target_rms / max(rms, 1e-4)))
    else:
        gain = min_gain
    boosted = samples * gain
    # Smooth soft limiter preserves punch without harsh clipping
    limited = 0.95 * np.tanh(boosted / 0.95)
    return np.clip(limited * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()


def _decode_wav_to_pcm16_16k(wav_bytes: bytes) -> bytes:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return b""
    if sw != 2:
        raw = audioop.lin2lin(raw, sw, 2)
    if ch == 2:
        raw = audioop.tomono(raw, 2, 0.5, 0.5)
    elif ch > 2:
        arr = np.frombuffer(raw, dtype="<i2").reshape(-1, ch)[:, 0]
        raw = arr.tobytes()
    if rate != 16000:
        raw, _ = audioop.ratecv(raw, 2, 1, rate, 16000, None)
    return _soft_limit_pcm16(raw)


def _post_json(url: str, payload: Dict[str, Any], timeout_s: float = 4.0) -> Tuple[int, str]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.status, resp.read().decode("utf-8", errors="ignore")


def _post_audio_multipart(
    url: str,
    wav_bytes: bytes,
    fields: Dict[str, str],
    timeout_s: float = 60.0,
) -> Tuple[int, str]:
    boundary = f"----G1MicBoundary{uuid.uuid4().hex}"
    parts = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="audio"; filename="g1_mic.wav"\r\n'
        f"Content-Type: audio/wav\r\n\r\n".encode("utf-8")
        + wav_bytes
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )
    body = b"".join(parts)
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.status, resp.read().decode("utf-8", errors="ignore")


class AudioBridgeClient:
    """Wraps ~/lab_guide/audio_bridge eth0 with native voice takeover + clean restore."""

    def __init__(self, lab_guide_dir: Path, iface: str = "eth0") -> None:
        self.folder = lab_guide_dir
        self.iface = iface
        self.lock = threading.Lock()
        self.native: Optional[Dict[str, Any]] = None
        self.taken: bool = False
        self.volume: int = 75
        self.process: Optional[subprocess.Popen] = None
        self._start_proc()

    def _start_proc(self) -> None:
        bin_path = self.folder / "audio_bridge"
        if not bin_path.is_file():
            raise FileNotFoundError(f"Missing {bin_path}")
        self.process = subprocess.Popen(
            [str(bin_path), self.iface],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )
        saved = self.folder / "native_restore.json"
        if saved.exists():
            try:
                self.native = json.loads(saved.read_text())
            except Exception:
                self.native = None

    def command(self, line: str, pcm: bytes = b"") -> str:
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                self._start_proc()
            assert self.process is not None and self.process.stdin is not None and self.process.stdout is not None
            self.process.stdin.write(line.encode("ascii") + b"\n" + pcm)
            self.process.stdin.flush()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                ready = select.select([self.process.stdout], [], [], max(0.0, deadline - time.monotonic()))[0]
                if not ready:
                    break
                reply = self.process.stdout.readline().decode("utf-8", errors="ignore").strip()
                if reply.startswith("RESULT "):
                    parts = reply.split(" ", 2)
                    code = int(parts[1])
                    if code != 0:
                        raise RuntimeError(f"audio_bridge returned {code} for {line.split()[0]}")
                    return parts[2] if len(parts) > 2 else ""
            raise RuntimeError(f"audio_bridge timeout on {line.split()[0]}")

    def raw(self, api: int, **values: Any) -> Dict[str, Any]:
        res = self.command(f"RAW voice {api} {json.dumps(values)}")
        return json.loads(res) if res else {}

    def _wait_mode(self, mode: int, asr: Optional[int]) -> None:
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            cur_mode = self.raw(1007).get("mode")
            cur_asr = self.raw(1013).get("enable") if asr is not None else None
            if cur_mode == mode and (asr is None or cur_asr == asr):
                return
            time.sleep(0.15)
        raise RuntimeError("native audio mode transition timeout")

    def take_native_ownership(self) -> None:
        if self.taken:
            return
        try:
            if self.native is None:
                self.native = {"mode": self.raw(1007).get("mode", 0), "asr": self.raw(1013).get("enable", 1)}
                (self.folder / "native_restore.json").write_text(json.dumps(self.native))
            if self.raw(1007).get("mode") != 1:
                self.raw(1008, mode=1)
            self._wait_mode(1, None)
            self.raw(1014, enable=0)
            self._wait_mode(1, 0)
            self.taken = True
            print("[g1_pc2_media_bridge] Native G1 voice assistant paused (audio ownership taken)", flush=True)
        except Exception as exc:
            print(f"[g1_pc2_media_bridge] Native takeover warning (continuing): {exc}", flush=True)

    def release_native_ownership(self) -> None:
        try:
            self.stop()
        except Exception:
            pass
        if self.native is not None:
            try:
                if self.raw(1007).get("mode") != self.native.get("mode"):
                    self.raw(1008, mode=self.native["mode"])
                self._wait_mode(int(self.native["mode"]), None)
                self.raw(1014, enable=int(self.native["asr"]))
                self._wait_mode(int(self.native["mode"]), int(self.native["asr"]))
                (self.folder / "native_restore.json").unlink(missing_ok=True)
                print("[g1_pc2_media_bridge] Native G1 voice assistant restored", flush=True)
            except Exception as exc:
                print(f"[g1_pc2_media_bridge] Native restore warn: {exc}", flush=True)
            self.native = None
            self.taken = False

    def set_volume(self, vol: int) -> None:
        v = max(0, min(100, int(vol)))
        self.command(f"VOLUME {v}")
        self.volume = v

    def stop(self) -> None:
        self.command("STOP")

    def close(self) -> None:
        self.release_native_ownership()
        with self.lock:
            if self.process is not None:
                try:
                    if self.process.stdin is not None:
                        self.process.stdin.write(b"QUIT\n")
                        self.process.stdin.flush()
                    self.process.wait(timeout=2.0)
                except Exception:
                    try:
                        self.process.kill()
                    except Exception:
                        pass
                self.process = None


class G1MediaBridge:
    def __init__(
        self,
        console_url: str,
        lab_guide_dir: Path,
        iface: str = "eth0",
        mic_iface_ip: str = "192.168.123.164",
        http_port: int = 19522,
    ) -> None:
        self.console_url = console_url.rstrip("/")
        self.lab_guide_dir = lab_guide_dir
        self.mic_iface_ip = mic_iface_ip
        self.http_port = http_port
        self.running = threading.Event()
        self.running.set()

        self.audio = AudioBridgeClient(lab_guide_dir, iface=iface)
        self.audio.take_native_ownership()
        try:
            cur_v = self.audio.command("PROBE")
            if cur_v.isdigit():
                self.audio.volume = int(cur_v)
        except Exception:
            pass

        # Playback state (continuous stream_id across streaming chunks to eliminate 1s stutter)
        self._play_q: "queue.Queue[Tuple[int, str, bytes]]" = queue.Queue(maxsize=128)
        self._play_gen: int = 0
        self._play_lock = threading.Lock()
        self._speaking: bool = False
        self._ignore_mic_until: float = 0.0

        # Mic state (far-field friendly 0.5-3m pickup; anti-chatter is handled by wake-word mode "小宇")
        self._mic_rms: int = 0
        self._mic_enabled: bool = os.environ.get("G1_MIC_ENABLED", "1").strip().lower() in ("1", "true", "on", "yes")
        self._mic_min_onset_rms: float = float(os.environ.get("G1_MIC_MIN_ONSET_RMS", "280"))
        self._mic_min_avg_rms: float = float(os.environ.get("G1_MIC_MIN_AVG_RMS", "200"))
        self._mic_min_peak_sample: int = int(os.environ.get("G1_MIC_MIN_PEAK_SAMPLE", "1200"))
        self._silero_vad = _SileroVadHelper(Path(__file__).resolve().parent / "silero_vad.onnx")
        self._busy_question = threading.Event()
        self._last_mic_pkt: float = 0.0
        self._utterances_sent: int = 0
        self._utterances_filtered: int = 0

        # Camera state
        self._camera_ok: bool = False
        self._camera_error: str = ""
        self._camera_frames_sent: int = 0
        self._last_camera_ts: float = 0.0

        self._threads = [
            threading.Thread(target=self._playback_loop, name="g1_playback", daemon=True),
            threading.Thread(target=self._mic_loop, name="g1_mic", daemon=True),
            threading.Thread(target=self._camera_loop, name="g1_camera", daemon=True),
        ]
        for t in self._threads:
            t.start()

    def enqueue_wav(self, wav_bytes: bytes, replace: bool = False, turn_id: str = "") -> Dict[str, Any]:
        pcm = _decode_wav_to_pcm16_16k(wav_bytes)
        if not pcm:
            return {"ok": True, "bytes": 0}
        with self._play_lock:
            if replace:
                self._play_gen += 1
                while not self._play_q.empty():
                    try:
                        self._play_q.get_nowait()
                    except queue.Empty:
                        break
                try:
                    self.audio.stop()
                except Exception:
                    pass
            gen = self._play_gen
        try:
            self._play_q.put((gen, str(turn_id or ""), pcm), timeout=1.0)
        except queue.Full:
            return {"ok": False, "error": "play_queue_full"}
        return {"ok": True, "bytes": len(pcm), "duration_s": round(len(pcm) / 32000.0, 2)}

    def stop_speaking(self) -> None:
        with self._play_lock:
            self._play_gen += 1
            while not self._play_q.empty():
                try:
                    self._play_q.get_nowait()
                except queue.Empty:
                    break
        try:
            self.audio.stop()
        except Exception:
            pass
        self._speaking = False
        self._ignore_mic_until = max(self._ignore_mic_until, time.monotonic() + 0.5)

    def _playback_loop(self) -> None:
        chunk_bytes = 8000  # 0.25s of 16kHz 16-bit mono PCM
        active_stream_id: Optional[str] = None
        active_gen: int = -1
        active_turn: str = ""
        stream_t0: float = 0.0
        stream_sent_bytes: int = 0

        while self.running.is_set():
            # When mid-utterance, poll briefly so consecutive streaming TTS chunks glue together with 0ms gap
            timeout_s = 0.12 if active_stream_id is not None else 0.35
            try:
                gen, turn_id, pcm = self._play_q.get(timeout=timeout_s)
            except queue.Empty:
                if active_stream_id is not None:
                    now = time.monotonic()
                    finish_t = stream_t0 + (stream_sent_bytes / 32000.0) + 0.18
                    if now >= finish_t:
                        active_stream_id = None
                        stream_sent_bytes = 0
                        self._speaking = False
                        self._ignore_mic_until = now + 0.70
                continue

            with self._play_lock:
                if gen != self._play_gen:
                    active_stream_id = None
                    stream_sent_bytes = 0
                    continue

            now = time.monotonic()
            need_new_stream = (
                active_stream_id is None
                or gen != active_gen
                or (turn_id and active_turn and turn_id != active_turn)
                or now > (stream_t0 + (stream_sent_bytes / 32000.0) + 0.40)
            )
            if need_new_stream:
                active_stream_id = f"g1_{int(time.time() * 1000)}"
                active_gen = gen
                active_turn = turn_id
                stream_t0 = now
                stream_sent_bytes = 0

            self._speaking = True
            try:
                for off in range(0, len(pcm), chunk_bytes):
                    with self._play_lock:
                        if gen != self._play_gen or not self.running.is_set():
                            active_stream_id = None
                            stream_sent_bytes = 0
                            break
                    part = pcm[off : off + chunk_bytes]
                    self.audio.command(f"PLAY {active_stream_id} {len(part)}", part)
                    stream_sent_bytes += len(part)
                    # Keep ~0.45s buffered ahead inside Unitree AudioClient for zero underruns
                    expected_t = stream_t0 + max(0.0, (stream_sent_bytes / 32000.0) - 0.45)
                    wait_s = expected_t - time.monotonic()
                    if wait_s > 0.0:
                        time.sleep(min(wait_s, 0.20))
            except Exception as exc:
                print(f"[g1_pc2_media_bridge] playback warn: {exc}", flush=True)
                active_stream_id = None
                stream_sent_bytes = 0
                self._speaking = False
                self._ignore_mic_until = time.monotonic() + 0.70

    def _ask_console(self, pcm: bytes) -> None:
        try:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm)
            wav_bytes = buf.getvalue()
            t0 = time.monotonic()
            code, body = _post_audio_multipart(
                f"{self.console_url}/api/audio/interact",
                wav_bytes,
                {
                    "audio_source": "onboard_mic",
                    "attach_recent_frames": "auto",
                    "enable_tts": "true",
                },
                timeout_s=25.0,
            )
            dt = time.monotonic() - t0
            self._utterances_sent += 1
            try:
                resp = json.loads(body)
                tr = str(resp.get("transcript") or "")
                rep = str((resp.get("brain") or {}).get("reply_text") or resp.get("reply_text") or "")
                ign = resp.get("ignored")
                print(
                    f"[g1_pc2_media_bridge] mic HTTP {code} ({dt:.2f}s) ignored={ign} "
                    f"user='{tr[:40]}' reply='{rep[:40]}'",
                    flush=True,
                )
            except Exception:
                print(f"[g1_pc2_media_bridge] mic HTTP {code} ({dt:.2f}s)", flush=True)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="ignore")[:200]
            except Exception:
                pass
            print(f"[g1_pc2_media_bridge] mic ask failed: {exc} {detail}", flush=True)
        except Exception as exc:
            print(f"[g1_pc2_media_bridge] mic ask failed: {exc}", flush=True)
        finally:
            self._busy_question.clear()

    def _mic_loop(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("", 5555))
            sock.setsockopt(
                socket.IPPROTO_IP,
                socket.IP_ADD_MEMBERSHIP,
                socket.inet_aton("239.168.123.161") + socket.inet_aton(self.mic_iface_ip),
            )
            sock.settimeout(0.5)
            print(f"[g1_pc2_media_bridge] Listening to G1 mic multicast 239.168.123.161:5555 on {self.mic_iface_ip}", flush=True)
        except Exception as exc:
            print(f"[g1_pc2_media_bridge] mic multicast bind failed: {exc}", flush=True)
            sock.close()
            return

        pending = b""
        # 30 frames * 20ms = 600ms pre-roll preserves soft initial consonants ("小宇...") even at 2-3m
        pre: deque[bytes] = deque(maxlen=30)
        utterance = []
        voice_frames = 0
        quiet_frames = 0
        onset = 0
        noise = 90.0

        try:
            while self.running.is_set():
                try:
                    packet = sock.recv(65536)
                except socket.timeout:
                    continue
                except Exception as exc:
                    print(f"[g1_pc2_media_bridge] mic recv warn: {exc}", flush=True)
                    time.sleep(0.2)
                    continue

                now = time.monotonic()
                self._last_mic_pkt = now
                pending += packet
                while len(pending) >= 640:
                    frame, pending = pending[:640], pending[640:]
                    rms = audioop.rms(frame, 2)
                    self._mic_rms = rms

                    listening = (
                        self._mic_enabled
                        and not self._speaking
                        and now > self._ignore_mic_until
                        and not self._busy_question.is_set()
                    )
                    if not listening:
                        pre.clear()
                        utterance.clear()
                        voice_frames = quiet_frames = onset = 0
                        continue

                    voiced = rms > max(self._mic_min_onset_rms, min(noise * 2.6, 1100.0))
                    if not voiced and not utterance:
                        noise = noise * 0.98 + rms * 0.02
                    if not utterance:
                        pre.append(frame)
                        onset = onset + 1 if voiced else 0
                        if onset >= 3:
                            utterance = list(pre)
                            voice_frames = 3
                        continue

                    utterance.append(frame)
                    voice_frames += int(voiced)
                    quiet_frames = 0 if voiced else quiet_frames + 1
                    if quiet_frames >= 28 or len(utterance) >= 350:
                        if voice_frames >= 12:
                            pcm_copy = b"".join(utterance)
                            avg_rms = audioop.rms(pcm_copy, 2)
                            peak_sample = audioop.max(pcm_copy, 2)
                            vad_p = self._silero_vad.speech_prob(pcm_copy) if self._silero_vad.enabled else 1.0
                            if (
                                avg_rms >= self._mic_min_avg_rms
                                and peak_sample >= self._mic_min_peak_sample
                                and vad_p >= 0.42
                            ):
                                self._busy_question.set()
                                threading.Thread(target=self._ask_console, args=(pcm_copy,), daemon=True).start()
                            else:
                                self._utterances_filtered += 1
                        pre.clear()
                        utterance.clear()
                        voice_frames = quiet_frames = onset = 0
        finally:
            sock.close()

    @staticmethod
    def _discover_rgb_device(preferred: str = "") -> str:
        """Auto-discover the D435i V4L2 YUYV RGB capture node (survives USB re-enumeration shifts)."""
        import fcntl
        import glob
        import struct

        vidioc_enum_fmt = 0xC0405602
        candidates = []
        if preferred and os.path.exists(preferred):
            candidates.append(preferred)
        video_nodes = sorted(
            glob.glob("/dev/video*"),
            key=lambda p: int("".join(ch for ch in os.path.basename(p) if ch.isdigit()) or "999"),
        )
        for p in video_nodes:
            if p not in candidates:
                candidates.append(p)

        def _supports_yuyv(path: str) -> bool:
            fd = None
            try:
                fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
                for idx in range(16):
                    buf = bytearray(64)
                    struct.pack_into("II", buf, 0, idx, 1)  # V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
                    try:
                        fcntl.ioctl(fd, vidioc_enum_fmt, buf)
                    except OSError:
                        break
                    if bytes(buf[44:48]) == b"YUYV":
                        return True
            except OSError:
                return False
            finally:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            return False

        for p in candidates:
            if _supports_yuyv(p):
                return p
        return preferred or "/dev/video4"

    def _camera_loop(self) -> None:
        import cv2

        pref_dev = os.environ.get("G1_RGB_VIDEO_DEV", "").strip()
        cam_dev = self._discover_rgb_device(pref_dev)
        print(f"[g1_pc2_media_bridge] D435i RGB pusher ({cam_dev}) -> {self.console_url}/api/vision/frame", flush=True)
        cap = None
        fallback_cam = None
        try:
            while self.running.is_set():
                t0 = time.monotonic()
                jpeg_bytes: Optional[bytes] = None
                try:
                    if cap is None or not cap.isOpened():
                        if cap is not None:
                            cap.release()
                        new_dev = self._discover_rgb_device(pref_dev)
                        if new_dev != cam_dev:
                            print(f"[g1_pc2_media_bridge] D435i RGB device switched {cam_dev} -> {new_dev}", flush=True)
                            cam_dev = new_dev
                        cap = cv2.VideoCapture(cam_dev, cv2.CAP_V4L2)
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        cap.set(cv2.CAP_PROP_FPS, 15)
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        # Warm up auto-exposure
                        for _ in range(3):
                            cap.read()
                    # Flush stale buffered frame so VLM sees real-time view
                    cap.grab()
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        ok, enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        if ok:
                            jpeg_bytes = enc.tobytes()
                    else:
                        # Cleanly reopen V4L2 /dev/video5 instead of invoking Unitree camera_bridge SDK
                        # (camera_bridge tries to claim the whole D435i and conflicts with /dev/video0 depth stream)
                        if cap is not None:
                            cap.release()
                            cap = None
                        time.sleep(0.5)
                        continue

                    if jpeg_bytes:
                        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
                        _post_json(
                            f"{self.console_url}/api/vision/frame",
                            {"image_b64": b64, "is_hd": True, "trigger_boost": False, "reason": "g1_d435i"},
                            timeout_s=4.0,
                        )
                        self._camera_ok = True
                        self._camera_error = ""
                        self._camera_frames_sent += 1
                        self._last_camera_ts = time.time()
                except Exception as exc:
                    msg = str(exc)
                    if msg != self._camera_error:
                        print(f"[g1_pc2_media_bridge] camera warn: {msg}", flush=True)
                    self._camera_ok = False
                    self._camera_error = msg
                    if cap is not None:
                        cap.release()
                        cap = None
                    if fallback_cam is not None:
                        fallback_cam.close()
                        fallback_cam = None
                    time.sleep(1.5)
                    continue
                elapsed = time.monotonic() - t0
                time.sleep(max(0.05, 0.40 - elapsed))  # ~2.5 FPS live preview + VLM
        finally:
            if cap is not None:
                cap.release()
            if fallback_cam is not None:
                fallback_cam.close()

    def health(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "speaking": self._speaking,
            "mic_rms": self._mic_rms,
            "mic_enabled": self._mic_enabled,
            "mic_active": (time.monotonic() - self._last_mic_pkt) < 3.0,
            "utterances_sent": self._utterances_sent,
            "utterances_filtered": self._utterances_filtered,
            "silero_vad_enabled": self._silero_vad.enabled,
            "mic_min_onset_rms": self._mic_min_onset_rms,
            "mic_min_avg_rms": self._mic_min_avg_rms,
            "mic_min_peak_sample": self._mic_min_peak_sample,
            "camera_ok": self._camera_ok,
            "camera_frames_sent": self._camera_frames_sent,
            "camera_error": self._camera_error,
            "volume": self.audio.volume,
            "native_taken": self.audio.taken,
        }

    def close(self) -> None:
        self.running.clear()
        self.stop_speaking()
        self.audio.close()


def _make_handler(bridge: G1MediaBridge):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.startswith("/health"):
                self._send_json(200, bridge.health())
            else:
                self._send_json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(clen) if clen > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8", errors="ignore") or "{}")
            except Exception:
                data = {}
            if self.path == "/speak":
                wav_b64 = str(data.get("wav_b64") or "")
                if not wav_b64:
                    self._send_json(400, {"ok": False, "error": "missing wav_b64"})
                    return
                try:
                    wav_bytes = base64.b64decode(wav_b64)
                    res = bridge.enqueue_wav(
                        wav_bytes,
                        replace=bool(data.get("replace", False)),
                        turn_id=str(data.get("turn_id") or ""),
                    )
                    self._send_json(200, res)
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
            elif self.path == "/stop":
                bridge.stop_speaking()
                self._send_json(200, {"ok": True})
            elif self.path == "/volume":
                try:
                    bridge.audio.set_volume(int(data.get("volume", 75)))
                    self._send_json(200, {"ok": True, "volume": bridge.audio.volume})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
            elif self.path == "/mic":
                bridge._mic_enabled = bool(data.get("enabled", True))
                self._send_json(200, {"ok": True, "mic_enabled": bridge._mic_enabled})
            else:
                self._send_json(404, {"ok": False, "error": "not_found"})

    return Handler


def main() -> None:
    console_url = sys.argv[1] if len(sys.argv) >= 2 else os.environ.get("CONSOLE_URL", "http://192.168.1.107:8090")
    http_port = int(sys.argv[2]) if len(sys.argv) >= 3 else int(os.environ.get("MEDIA_PORT", "19522"))
    lab_guide_dir = Path(os.environ.get("LAB_GUIDE_DIR", str(Path.home() / "lab_guide")))
    bridge = G1MediaBridge(console_url=console_url, lab_guide_dir=lab_guide_dir, http_port=http_port)

    srv = ThreadingHTTPServer(("0.0.0.0", http_port), _make_handler(bridge))

    def _shutdown(_sig: int, _frame: Any) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    print(f"[g1_pc2_media_bridge] HTTP control server listening on 0.0.0.0:{http_port}", flush=True)
    try:
        srv.serve_forever()
    finally:
        bridge.close()
        srv.server_close()
        print("[g1_pc2_media_bridge] Shutdown clean.", flush=True)


if __name__ == "__main__":
    main()
