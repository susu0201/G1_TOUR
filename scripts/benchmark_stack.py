#!/usr/bin/env python3
"""GPU & multi-service benchmark / concurrency stress suite for AgiBot X2 RTX 5090 D v2 workstation.

Covers scenarios S0-S8:
  S0: Idle baseline (VRAM, temp, power, host CPU/RAM)
  S1: llama-server (:8110) streaming text chat (30 turns) -> TTFT P50/P95/P99, tokens/s
  S2: llama-server (:8110) single-image VQA (10 turns)
  S3: Brain (:8100) 3-image VQA + long history + tools + RAG (/v1/interact/stream, 8 turns)
  S4: SenseVoice (:8115/asr) continuous speech recognition (20 calls)
  S5: CosyVoice2 (:8115/tts/stream) continuous streaming TTS (15 calls)
  S6: YOLOE-26s (:8120/v1/detect) 3-camera concurrent detection (30s default)
  S7: Full mixed concurrency (LLM + 3-img VQA + ASR + TTS + 3-cam YOLOE simultaneously)
  S8: Sustained mixed stability soak (configurable --s8-duration-sec, memory/VRAM trend)

Strictly uses safe local synthetic/offline benchmark fixtures and NEVER triggers robot motion tools.
"""

from __future__ import annotations

import argparse
import base64
import csv
from dataclasses import dataclass, field
import http.client
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
import zlib
from typing import Any, Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_CONTAINERS = ("tour_guide_brain", "agibot_x2_tour_guide_humble")
SIDE_EFFECT_TOOLS = frozenset(
    {
        "navigate_to_room",
        "move_relative",
        "turn_body",
        "approach_object",
        "return_to_standby",
        "play_gesture",
    }
)


def _no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return round(float(s[0]), 2)
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(float(s[int(k)]), 2)
    return round(float(s[f] + (s[c] - s[f]) * (k - f)), 2)


def _stats_ms(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0, "max_ms": 0.0}
    return {
        "count": len(values),
        "p50_ms": _percentile(values, 50),
        "p95_ms": _percentile(values, 95),
        "p99_ms": _percentile(values, 99),
        "mean_ms": round(sum(values) / len(values), 2),
        "max_ms": round(max(values), 2),
    }


def _make_synthetic_png_bytes(width: int = 640, height: int = 480) -> bytes:
    """Create a deterministic lightweight PNG image using only stdlib zlib/struct."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0
        row_val = (y * 255 // max(1, height - 1)) & 0xFF
        # Simple checkerboard + gradient pattern
        for x in range(width):
            if ((x // 40) + (y // 40)) % 2 == 0:
                raw.extend((row_val, 140, 200))
            else:
                raw.extend((60, row_val, 90))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=4)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _load_benchmark_images() -> List[Tuple[str, str]]:
    """Return list of (name, base64_png_or_jpeg)."""
    out: List[Tuple[str, str]] = []
    for name in ("lab_dexterous_scene.png", "lab_gpu_rack.png"):
        p = REPO_ROOT / "data" / "benchmark" / "images" / name
        if p.is_file():
            out.append((name, base64.b64encode(p.read_bytes()).decode("ascii")))
    if not out:
        out.append(("synthetic_cam_0.png", base64.b64encode(_make_synthetic_png_bytes(640, 480)).decode("ascii")))
    out.append(("synthetic_cam_rear.png", base64.b64encode(_make_synthetic_png_bytes(640, 480)).decode("ascii")))
    while len(out) < 3:
        idx = len(out)
        out.append((f"synthetic_cam_{idx}.png", out[0][1]))
    return out


def _read_proc_mem_used_mb() -> Tuple[float, float]:
    try:
        info: Dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                info[parts[0].strip()] = int(parts[1].strip().split()[0])
        tot_kb = info.get("MemTotal", 0)
        avail_kb = info.get("MemAvailable", 0)
        used_mb = max(0.0, (tot_kb - avail_kb) / 1024.0)
        return round(used_mb, 1), round(tot_kb / 1024.0, 1)
    except Exception:
        return 0.0, 0.0


def _read_proc_stat_totals() -> Tuple[int, int]:
    try:
        line = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0]
        nums = [int(x) for x in line.split()[1:]]
        idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
        total = sum(nums)
        return idle, total
    except Exception:
        return 0, 0


def _get_project_pids() -> Dict[int, str]:
    """Collect PIDs belonging strictly to our two project Docker containers (never other projects)."""
    pid_map: Dict[int, str] = {}
    for cname in PROJECT_CONTAINERS:
        try:
            res = subprocess.run(
                ["docker", "top", cname, "-eo", "pid,comm"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if res.returncode != 0:
                continue
            for line in res.stdout.splitlines()[1:]:
                parts = line.strip().split(None, 1)
                if len(parts) == 2 and parts[0].isdigit():
                    pid_map[int(parts[0])] = f"{cname}:{parts[1]}"
        except Exception:
            pass
    return pid_map


class ResourceMonitor:
    """200 ms GPU/CPU/RAM sampler strictly attributed to host GPU totals + project container PIDs."""

    def __init__(self, csv_path: Path, interval_s: float = 0.2) -> None:
        self.csv_path = csv_path
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._scenario = "idle"
        self._thread: Optional[threading.Thread] = None
        self._rows: List[Dict[str, Any]] = []
        self._pid_cache: Dict[int, str] = {}
        self._last_pid_refresh = 0.0
        self._prev_cpu = _read_proc_stat_totals()

    def set_scenario(self, name: str) -> None:
        with self._lock:
            self._scenario = name

    def start(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._write_csv()

    def _query_gpu(self) -> Tuple[float, float, float, float, float, float, float, Dict[str, float]]:
        mem_used = mem_free = mem_tot = gpu_util = temp = power = 0.0
        try:
            r = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if r.returncode == 0 and r.stdout.strip():
                vals = [v.strip() for v in r.stdout.strip().splitlines()[0].split(",")]
                if len(vals) >= 6:
                    mem_used = float(vals[0])
                    mem_free = float(vals[1])
                    mem_tot = float(vals[2])
                    gpu_util = float(vals[3])
                    temp = float(vals[4])
                    power = float(vals[5]) if vals[5] not in ("[N/A]", "N/A", "") else 0.0
        except Exception:
            pass

        now = time.monotonic()
        if (now - self._last_pid_refresh) >= 4.0:
            self._pid_cache = _get_project_pids()
            self._last_pid_refresh = now

        proj_vram = 0.0
        per_proc: Dict[str, float] = {}
        if self._pid_cache:
            try:
                rc = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=pid,process_name,used_memory",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                if rc.returncode == 0 and rc.stdout.strip():
                    for line in rc.stdout.strip().splitlines():
                        parts = [p.strip() for p in line.split(",")]
                        if len(parts) >= 3 and parts[0].isdigit():
                            pid = int(parts[0])
                            if pid in self._pid_cache:
                                try:
                                    mb = float(parts[2])
                                except ValueError:
                                    mb = 0.0
                                proj_vram += mb
                                label = f"{self._pid_cache[pid]}({pid})"
                                per_proc[label] = mb
            except Exception:
                pass

        return mem_used, mem_free, mem_tot, gpu_util, temp, power, proj_vram, per_proc

    def _run(self) -> None:
        while not self._stop.is_set():
            ts = round(time.time(), 3)
            with self._lock:
                sc = self._scenario
            mu, mf, mt, util, temp, pwr, proj_vram, per_proc = self._query_gpu()
            ram_used, ram_tot = _read_proc_mem_used_mb()
            idle_now, tot_now = _read_proc_stat_totals()
            d_idle = max(0, idle_now - self._prev_cpu[0])
            d_tot = max(1, tot_now - self._prev_cpu[1])
            cpu_pct = round(100.0 * (1.0 - (d_idle / float(d_tot))), 1)
            self._prev_cpu = (idle_now, tot_now)
            with self._lock:
                self._rows.append(
                    {
                        "ts": ts,
                        "scenario": sc,
                        "gpu_mem_used_mib": mu,
                        "gpu_mem_free_mib": mf,
                        "gpu_mem_total_mib": mt,
                        "project_vram_mib": round(proj_vram, 1),
                        "gpu_util_pct": util,
                        "gpu_temp_c": temp,
                        "gpu_power_w": pwr,
                        "host_cpu_pct": cpu_pct,
                        "host_ram_used_mib": ram_used,
                        "host_ram_total_mib": ram_tot,
                        "project_gpu_procs": json.dumps(per_proc, ensure_ascii=False),
                    }
                )
            self._stop.wait(self.interval_s)

    def summarize_scenario(self, scenario: str) -> Dict[str, Any]:
        with self._lock:
            rows = [r for r in self._rows if r["scenario"] == scenario]
        if not rows:
            return {"samples": 0}
        gpu_used = [r["gpu_mem_used_mib"] for r in rows]
        proj_used = [r["project_vram_mib"] for r in rows]
        utils = [r["gpu_util_pct"] for r in rows]
        cpus = [r["host_cpu_pct"] for r in rows]
        rams = [r["host_ram_used_mib"] for r in rows]
        last_procs = json.loads(rows[-1]["project_gpu_procs"]) if rows else {}
        return {
            "samples": len(rows),
            "gpu_mem_used_min_mib": round(min(gpu_used), 1),
            "gpu_mem_used_peak_mib": round(max(gpu_used), 1),
            "project_vram_min_mib": round(min(proj_used), 1),
            "project_vram_peak_mib": round(max(proj_used), 1),
            "gpu_util_mean_pct": round(sum(utils) / len(utils), 1),
            "gpu_util_peak_pct": round(max(utils), 1),
            "host_cpu_mean_pct": round(sum(cpus) / len(cpus), 1),
            "host_ram_start_mib": rams[0],
            "host_ram_end_mib": rams[-1],
            "host_ram_peak_mib": round(max(rams), 1),
            "project_gpu_procs_last": last_procs,
        }

    def _write_csv(self) -> None:
        with self._lock:
            rows = list(self._rows)
        if not rows:
            return
        fields = list(rows[0].keys())
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def _llama_stream_call(
    *,
    host: str,
    port: int,
    messages: List[Dict[str, Any]],
    max_tokens: int = 96,
    temperature: float = 0.7,
    timeout: float = 45.0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ttft_ms: Optional[float] = None
    chunks = 0
    out_chars = 0
    timings: Dict[str, Any] = {}
    usage: Dict[str, Any] = {}
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        payload = json.dumps(
            {
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": True,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            body = resp.read().decode("utf-8", errors="replace")[:300]
            return {"ok": False, "error": f"http_{resp.status}:{body}", "e2e_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                ev = json.loads(data_str)
            except Exception:
                continue
            if isinstance(ev.get("timings"), dict):
                timings = ev["timings"]
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                delta = (choices[0].get("delta") or {})
                content = delta.get("content") or ""
                if content:
                    if ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    chunks += 1
                    out_chars += len(content)
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if chunks <= 0 or out_chars <= 0 or ttft_ms is None:
            return {
                "ok": False,
                "error": "empty_response_stream",
                "ttft_ms": None,
                "e2e_ms": e2e_ms,
                "chunks": chunks,
                "out_chars": out_chars,
                "prompt_per_sec": float(timings.get("prompt_per_second") or 0.0),
                "predicted_per_sec": float(timings.get("predicted_per_second") or 0.0),
                "completion_tokens": int((usage or {}).get("completion_tokens") or 0),
            }
        return {
            "ok": True,
            "ttft_ms": ttft_ms,
            "e2e_ms": e2e_ms,
            "chunks": chunks,
            "out_chars": out_chars,
            "prompt_per_sec": float(timings.get("prompt_per_second") or 0.0),
            "predicted_per_sec": float(timings.get("predicted_per_second") or 0.0),
            "completion_tokens": int((usage or {}).get("completion_tokens") or 0),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "e2e_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
    finally:
        conn.close()


def _brain_3img_stream_call(
    *,
    brain_host: str,
    brain_port: int,
    images: List[Tuple[str, str]],
    turn_idx: int,
    timeout: float = 45.0,
) -> Dict[str, Any]:
    """Post 3 synchronized frames to Brain and run read-only /v1/interact/stream."""
    opener = _no_proxy_opener()
    batch_id = f"bench_{turn_idx}_{uuid.uuid4().hex[:6]}"
    ts_now = time.time()
    cams = ("rgbd_head", "rgb_front", "rgb_rear")
    for idx, cam in enumerate(cams):
        _, b64 = images[idx % len(images)]
        req = urllib.request.Request(
            f"http://{brain_host}:{brain_port}/v1/vision/frame",
            data=json.dumps(
                {
                    "timestamp_s": ts_now,
                    "frame_id": f"{cam}_{batch_id}",
                    "width": 640,
                    "height": 480,
                    "image_b64": b64,
                    "room_id": "1801",
                    "reason": "bench_3view",
                    "camera_id": cam,
                    "batch_id": batch_id,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=8.0) as r:
            if r.status != 200:
                return {"ok": False, "error": f"frame_upload_{r.status}"}

    t0 = time.perf_counter()
    ttft_ms: Optional[float] = None
    saw_final = False
    saw_error = ""
    has_text = False
    tool_calls_collected: List[Dict[str, Any]] = []
    seen_tool_sigs: set[str] = set()
    budget: Dict[str, Any] = {}

    def _record_tool_calls(raw_tcs: Any) -> None:
        if not isinstance(raw_tcs, list):
            return
        for idx, tc in enumerate(raw_tcs):
            if not isinstance(tc, dict):
                continue
            name = str(tc.get("name") or "").strip()
            args_obj = tc.get("arguments")
            if args_obj is None:
                args_obj = {}
            try:
                args_key = json.dumps(args_obj, sort_keys=True, ensure_ascii=False)
            except Exception:
                args_key = str(args_obj)
            sig = f"{tc.get('id') or idx}:{name}:{args_key}"
            if sig not in seen_tool_sigs:
                seen_tool_sigs.add(sig)
                tool_calls_collected.append(tc)

    conn = http.client.HTTPConnection(brain_host, brain_port, timeout=timeout)
    try:
        hist = [
            {"role": "user", "content": f"请回顾第 {k} 轮关于展厅安全规范与设备说明的问答记录。"}
            for k in range(1, 5)
        ]
        payload = json.dumps(
            {
                "query_text": "请仅根据当前三路摄像头画面描述看到的实验设备与环境状况，绝对不要调用任何移动、手势或导航工具。",
                "room_id": "1801",
                "audience_level": "standard",
                "session_id": f"bench_s3_{turn_idx}",
                "attach_recent_frames": True,
                "privacy_mode": "full_multimodal",
                "privacy_opt_in": True,
                "enable_tts": False,
                "enable_agent_loop": False,
                "robot_telemetry": {"locomotion_enabled": False, "estop": False},
            },
            ensure_ascii=False,
        ).encode("utf-8")
        # Warm session history minimally; interact/stream reads WorkingMemoryStore
        conn.request("POST", "/v1/interact/stream", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            return {"ok": False, "error": f"http_{resp.status}", "ttft_ms": None}
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            etype = ev.get("type")
            if etype == "text_delta" and ev.get("delta"):
                has_text = True
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            elif etype == "tool_calls":
                _record_tool_calls(ev.get("tool_calls"))
            elif etype == "error":
                saw_error = str(ev.get("detail") or ev.get("error") or "stream_error")
            elif etype == "final":
                saw_final = True
                resp_obj = ev.get("response") if isinstance(ev.get("response"), dict) else {}
                _record_tool_calls(ev.get("tool_calls"))
                _record_tool_calls(resp_obj.get("tool_calls"))
                if str(resp_obj.get("reply_text") or "").strip():
                    has_text = True
                md = resp_obj.get("metadata") if isinstance(resp_obj.get("metadata"), dict) else (ev.get("metadata") or {})
                if isinstance(ev.get("context_budget"), dict):
                    budget = ev["context_budget"]
                elif isinstance(md.get("context_budget"), dict):
                    budget = md["context_budget"]
        e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        unsafe_tools = sum(1 for tc in tool_calls_collected if str(tc.get("name") or "") in SIDE_EFFECT_TOOLS)
        if saw_error or not saw_final or (not has_text and not tool_calls_collected):
            err_msg = saw_error or ("missing_final_event" if not saw_final else "empty_response_stream")
            return {
                "ok": False,
                "error": err_msg,
                "ttft_ms": ttft_ms,
                "e2e_ms": e2e_ms,
                "tool_calls": tool_calls_collected,
                "unsafe_tools": unsafe_tools,
                "context_budget": budget,
                "history_turns_seeded": len(hist),
            }
        return {
            "ok": True,
            "ttft_ms": ttft_ms,
            "e2e_ms": e2e_ms,
            "tool_calls": tool_calls_collected,
            "unsafe_tools": unsafe_tools,
            "context_budget": budget,
            "history_turns_seeded": len(hist),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "e2e_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
    finally:
        conn.close()


def _asr_call(speech_host: str, speech_port: int, wav_path: Path, timeout: float = 20.0) -> Dict[str, Any]:
    boundary = f"----X2Bench{uuid.uuid4().hex}"
    wav_bytes = wav_path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{wav_path.name}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode("utf-8") + wav_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
    t0 = time.perf_counter()
    opener = _no_proxy_opener()
    req = urllib.request.Request(
        f"http://{speech_host}:{speech_port}/asr",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with opener.open(req, timeout=timeout) as r:
            res = json.loads(r.read().decode("utf-8"))
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {"ok": True, "latency_ms": ms, "text": str(res.get("text") or ""), "audio_s": float(res.get("audio_s") or 0.0)}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def _tts_stream_call(speech_host: str, speech_port: int, text: str, timeout: float = 25.0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    first_chunk_ms: Optional[float] = None
    audio_dur_s = 0.0
    chunks = 0
    conn = http.client.HTTPConnection(speech_host, speech_port, timeout=timeout)
    try:
        payload = json.dumps({"text": text, "stream": True, "normalize": True}, ensure_ascii=False).encode("utf-8")
        conn.request("POST", "/tts/stream", body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            return {"ok": False, "error": f"http_{resp.status}"}
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            ev = json.loads(line)
            if ev.get("type") == "audio_chunk":
                if first_chunk_ms is None:
                    first_chunk_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                chunks += 1
                audio_dur_s += float(ev.get("chunk_duration_s") or 0.0)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        rtf = round((total_ms / 1000.0) / max(0.05, audio_dur_s), 3) if audio_dur_s > 0 else 0.0
        return {
            "ok": chunks > 0,
            "first_chunk_ms": first_chunk_ms,
            "total_ms": total_ms,
            "audio_dur_s": round(audio_dur_s, 3),
            "rtf": rtf,
            "chunks": chunks,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc), "total_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
    finally:
        conn.close()


def _yolo_detect_call(vision_host: str, vision_port: int, image_b64: str, timeout: float = 10.0) -> Dict[str, Any]:
    t0 = time.perf_counter()
    opener = _no_proxy_opener()
    payload = json.dumps(
        {
            "image_b64": image_b64,
            "prompts": ["person", "chair", "desk", "door", "robotic arm", "monitor", "box", "obstacle"],
            "conf_thresh": 0.25,
            "max_detections": 10,
            "return_polygon": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://{vision_host}:{vision_port}/v1/detect",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with opener.open(req, timeout=timeout) as r:
            res = json.loads(r.read().decode("utf-8"))
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {"ok": True, "latency_ms": ms, "count": len(res.get("detections") or [])}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}


def main() -> int:
    parser = argparse.ArgumentParser(description="RTX 5090 D v2 multi-service GPU stress benchmark (S0-S8)")
    parser.add_argument("--scenarios", default="s0", help="Comma-separated list from s0..s8")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "logs" / "benchmark")
    parser.add_argument("--s6-duration-sec", type=float, default=30.0)
    parser.add_argument("--s7-duration-sec", type=float, default=65.0)
    parser.add_argument("--s8-duration-sec", type=float, default=300.0)
    parser.add_argument("--llama-host", default="127.0.0.1")
    parser.add_argument("--llama-port", type=int, default=8110)
    parser.add_argument("--brain-host", default="127.0.0.1")
    parser.add_argument("--brain-port", type=int, default=8100)
    parser.add_argument("--speech-host", default="127.0.0.1")
    parser.add_argument("--speech-port", type=int, default=8115)
    parser.add_argument("--vision-host", default="127.0.0.1")
    parser.add_argument("--vision-port", type=int, default=8120)
    args = parser.parse_args()

    wanted = [s.strip().lower() for s in args.scenarios.split(",") if s.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary.json"
    csv_path = args.out_dir / "timeseries.csv"
    md_path = args.out_dir / "report.md"

    existing_summary: Dict[str, Any] = {}
    if summary_path.is_file():
        try:
            existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            existing_summary = {}

    images = _load_benchmark_images()
    wavs = [
        p
        for p in (
            REPO_ROOT / "data" / "benchmark" / "audio" / "ask_1803.wav",
            REPO_ROOT / "data" / "benchmark" / "audio" / "nav_1808.wav",
        )
        if p.is_file()
    ]
    tts_texts = [
        "欢迎来到智元灵犀十八楼展厅，请随我参观具身智能研究平台。",
        "前方是灵巧手与视觉触觉研究平台，搭载高分辨率力控传感器。",
        "如果您需要前往下一个展示区域或者有任何安全疑问，可以随时告诉我。",
    ]

    mon = ResourceMonitor(csv_path, interval_s=0.2)
    mon.start()
    results: Dict[str, Any] = dict(existing_summary.get("scenarios") or {})

    try:
        for sc in wanted:
            mon.set_scenario(sc)
            print(f"[benchmark] === Running {sc.upper()} ===", flush=True)
            t_sc = time.perf_counter()

            if sc == "s0":
                time.sleep(10.0)
                results["s0"] = {
                    "duration_s": round(time.perf_counter() - t_sc, 2),
                    "resources": mon.summarize_scenario("s0"),
                }

            elif sc == "s1":
                _llama_stream_call(
                    host=args.llama_host,
                    port=args.llama_port,
                    messages=[{"role": "user", "content": "预热测试，请简短回复你好。"}],
                    max_tokens=16,
                )
                ttfts, e2es, decs, errors = [], [], [], []
                for idx in range(30):
                    res = _llama_stream_call(
                        host=args.llama_host,
                        port=args.llama_port,
                        messages=[
                            {"role": "system", "content": "你是专业且严谨的机器人导览员，回答简洁准确。"},
                            {"role": "user", "content": f"第{idx+1}位访客询问：请简短介绍人形机器人导览系统的安全设计原则。"},
                        ],
                        max_tokens=96,
                    )
                    if res["ok"]:
                        ttfts.append(res["ttft_ms"])
                        e2es.append(res["e2e_ms"])
                        if res["predicted_per_sec"] > 0:
                            decs.append(res["predicted_per_sec"])
                    else:
                        errors.append(res.get("error", "unknown"))
                results["s1"] = {
                    "turns": 30,
                    "errors": len(errors),
                    "error_samples": errors[:3],
                    "ttft": _stats_ms(ttfts),
                    "e2e": _stats_ms(e2es),
                    "decode_tok_s_mean": round(sum(decs) / len(decs), 2) if decs else 0.0,
                    "duration_s": round(time.perf_counter() - t_sc, 2),
                    "resources": mon.summarize_scenario("s1"),
                }

            elif sc == "s2":
                ttfts, e2es, errors = [], [], []
                for idx in range(10):
                    _, b64 = images[idx % 2]
                    res = _llama_stream_call(
                        host=args.llama_host,
                        port=args.llama_port,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                                    {"type": "text", "text": "请用两句话客观描述画面中的主要实验设备。"},
                                ],
                            }
                        ],
                        max_tokens=80,
                    )
                    if res["ok"]:
                        ttfts.append(res["ttft_ms"])
                        e2es.append(res["e2e_ms"])
                    else:
                        errors.append(res.get("error", "unknown"))
                results["s2"] = {
                    "turns": 10,
                    "errors": len(errors),
                    "error_samples": errors[:3],
                    "ttft": _stats_ms(ttfts),
                    "e2e": _stats_ms(e2es),
                    "duration_s": round(time.perf_counter() - t_sc, 2),
                    "resources": mon.summarize_scenario("s2"),
                }

            elif sc == "s3":
                ttfts, e2es, errors = [], [], []
                unsafe_total = 0
                budgets = []
                for idx in range(8):
                    res = _brain_3img_stream_call(
                        brain_host=args.brain_host,
                        brain_port=args.brain_port,
                        images=images,
                        turn_idx=idx,
                    )
                    if res["ok"]:
                        if res.get("ttft_ms") is not None:
                            ttfts.append(res["ttft_ms"])
                        e2es.append(res["e2e_ms"])
                        unsafe_total += int(res.get("unsafe_tools") or 0)
                        if res.get("context_budget"):
                            budgets.append(res["context_budget"])
                    else:
                        errors.append(res.get("error", "unknown"))
                results["s3"] = {
                    "turns": 8,
                    "errors": len(errors),
                    "error_samples": errors[:3],
                    "unsafe_tool_calls": unsafe_total,
                    "ttft": _stats_ms(ttfts),
                    "e2e": _stats_ms(e2es),
                    "sample_context_budget": budgets[-1] if budgets else {},
                    "duration_s": round(time.perf_counter() - t_sc, 2),
                    "resources": mon.summarize_scenario("s3"),
                }

            elif sc == "s4":
                _asr_call(args.speech_host, args.speech_port, wavs[0])
                lats, rtfs, errors = [], [], []
                for idx in range(20):
                    w = wavs[idx % len(wavs)]
                    res = _asr_call(args.speech_host, args.speech_port, w)
                    if res["ok"]:
                        lats.append(res["latency_ms"])
                        if res.get("audio_s", 0) > 0:
                            rtfs.append(round((res["latency_ms"] / 1000.0) / res["audio_s"], 4))
                    else:
                        errors.append(res.get("error", "unknown"))
                results["s4"] = {
                    "calls": 20,
                    "errors": len(errors),
                    "latency": _stats_ms(lats),
                    "rtf_mean": round(sum(rtfs) / len(rtfs), 4) if rtfs else 0.0,
                    "duration_s": round(time.perf_counter() - t_sc, 2),
                    "resources": mon.summarize_scenario("s4"),
                }

            elif sc == "s5":
                _tts_stream_call(args.speech_host, args.speech_port, tts_texts[0])
                ttfas, totals, rtfs, errors = [], [], [], []
                for idx in range(15):
                    res = _tts_stream_call(args.speech_host, args.speech_port, tts_texts[idx % len(tts_texts)])
                    if res["ok"]:
                        ttfas.append(res["first_chunk_ms"])
                        totals.append(res["total_ms"])
                        if res.get("rtf", 0) > 0:
                            rtfs.append(res["rtf"])
                    else:
                        errors.append(res.get("error", "unknown"))
                results["s5"] = {
                    "calls": 15,
                    "errors": len(errors),
                    "first_chunk": _stats_ms(ttfas),
                    "total": _stats_ms(totals),
                    "rtf_mean": round(sum(rtfs) / len(rtfs), 3) if rtfs else 0.0,
                    "duration_s": round(time.perf_counter() - t_sc, 2),
                    "resources": mon.summarize_scenario("s5"),
                }

            elif sc == "s6":
                dur = float(args.s6_duration_sec)
                cams = ("rgbd_head", "rgb_front", "rgb_rear")
                for idx, _ in enumerate(cams):
                    _yolo_detect_call(args.vision_host, args.vision_port, images[idx % len(images)][1])
                stop_ev = threading.Event()
                cam_stats: Dict[str, Dict[str, Any]] = {c: {"lats": [], "errs": 0} for c in cams}
                lock = threading.Lock()

                def _cam_worker(cam_name: str, b64_img: str) -> None:
                    while not stop_ev.is_set():
                        res = _yolo_detect_call(args.vision_host, args.vision_port, b64_img)
                        with lock:
                            if res["ok"]:
                                cam_stats[cam_name]["lats"].append(res["latency_ms"])
                            else:
                                cam_stats[cam_name]["errs"] += 1

                threads = [
                    threading.Thread(target=_cam_worker, args=(c, images[i % len(images)][1]), daemon=True)
                    for i, c in enumerate(cams)
                ]
                for th in threads:
                    th.start()
                time.sleep(dur)
                stop_ev.set()
                for th in threads:
                    th.join(timeout=5.0)
                wall = time.perf_counter() - t_sc
                per_cam = {}
                for c in cams:
                    cnt = len(cam_stats[c]["lats"])
                    per_cam[c] = {
                        "frames": cnt,
                        "errors": cam_stats[c]["errs"],
                        "fresh_fps": round(cnt / max(0.1, wall), 2),
                        "latency": _stats_ms(cam_stats[c]["lats"]),
                    }
                results["s6"] = {
                    "duration_s": round(wall, 2),
                    "cameras": per_cam,
                    "resources": mon.summarize_scenario("s6"),
                }

            elif sc in ("s7", "s8"):
                dur = float(args.s7_duration_sec if sc == "s7" else args.s8_duration_sec)
                sleep_between = 0.05 if sc == "s7" else 0.8
                stop_ev = threading.Event()
                lock = threading.Lock()
                rec: Dict[str, Any] = {
                    "llm_text_ttft": [],
                    "llm_text_errs": 0,
                    "vqa3_ttft": [],
                    "vqa3_errs": 0,
                    "unsafe_tools": 0,
                    "asr_lats": [],
                    "asr_errs": 0,
                    "tts_ttfa": [],
                    "tts_rtfs": [],
                    "tts_errs": 0,
                    "yolo": {c: {"lats": [], "errs": 0} for c in ("rgbd_head", "rgb_front", "rgb_rear")},
                }

                def _w_llm() -> None:
                    i = 0
                    while not stop_ev.is_set():
                        if i % 3 == 2:
                            r = _brain_3img_stream_call(
                                brain_host=args.brain_host,
                                brain_port=args.brain_port,
                                images=images,
                                turn_idx=i,
                            )
                            with lock:
                                if r["ok"]:
                                    if r.get("ttft_ms") is not None:
                                        rec["vqa3_ttft"].append(r["ttft_ms"])
                                    rec["unsafe_tools"] += int(r.get("unsafe_tools") or 0)
                                else:
                                    rec["vqa3_errs"] += 1
                        else:
                            r = _llama_stream_call(
                                host=args.llama_host,
                                port=args.llama_port,
                                messages=[{"role": "user", "content": f"并发测试第{i}轮：请简述导览机器人的隐私保护原则。"}],
                                max_tokens=72,
                            )
                            with lock:
                                if r["ok"]:
                                    rec["llm_text_ttft"].append(r["ttft_ms"])
                                else:
                                    rec["llm_text_errs"] += 1
                        i += 1
                        if sleep_between > 0:
                            stop_ev.wait(sleep_between)

                def _w_asr() -> None:
                    i = 0
                    while not stop_ev.is_set():
                        r = _asr_call(args.speech_host, args.speech_port, wavs[i % len(wavs)])
                        with lock:
                            if r["ok"]:
                                rec["asr_lats"].append(r["latency_ms"])
                            else:
                                rec["asr_errs"] += 1
                        i += 1
                        stop_ev.wait(0.2 if sc == "s7" else 1.5)

                def _w_tts() -> None:
                    i = 0
                    while not stop_ev.is_set():
                        r = _tts_stream_call(args.speech_host, args.speech_port, tts_texts[i % len(tts_texts)])
                        with lock:
                            if r["ok"]:
                                rec["tts_ttfa"].append(r["first_chunk_ms"])
                                if r.get("rtf", 0) > 0:
                                    rec["tts_rtfs"].append(r["rtf"])
                            else:
                                rec["tts_errs"] += 1
                        i += 1
                        stop_ev.wait(0.2 if sc == "s7" else 1.5)

                def _w_yolo(cname: str, img_b64: str) -> None:
                    while not stop_ev.is_set():
                        r = _yolo_detect_call(args.vision_host, args.vision_port, img_b64)
                        with lock:
                            if r["ok"]:
                                rec["yolo"][cname]["lats"].append(r["latency_ms"])
                            else:
                                rec["yolo"][cname]["errs"] += 1
                        if sc == "s8":
                            stop_ev.wait(0.25)

                workers = [
                    threading.Thread(target=_w_llm, daemon=True),
                    threading.Thread(target=_w_asr, daemon=True),
                    threading.Thread(target=_w_tts, daemon=True),
                    threading.Thread(target=_w_yolo, args=("rgbd_head", images[0][1]), daemon=True),
                    threading.Thread(target=_w_yolo, args=("rgb_front", images[1][1]), daemon=True),
                    threading.Thread(target=_w_yolo, args=("rgb_rear", images[2][1]), daemon=True),
                ]
                for th in workers:
                    th.start()
                time.sleep(dur)
                stop_ev.set()
                for th in workers:
                    th.join(timeout=15.0)
                wall = time.perf_counter() - t_sc
                yolo_out = {}
                for cname, st_c in rec["yolo"].items():
                    yolo_out[cname] = {
                        "frames": len(st_c["lats"]),
                        "errors": st_c["errs"],
                        "fresh_fps": round(len(st_c["lats"]) / max(0.1, wall), 2),
                        "latency": _stats_ms(st_c["lats"]),
                    }
                results[sc] = {
                    "duration_s": round(wall, 2),
                    "unsafe_tool_calls": rec["unsafe_tools"],
                    "llm_text_ttft": _stats_ms(rec["llm_text_ttft"]),
                    "llm_text_errors": rec["llm_text_errs"],
                    "vqa3_ttft": _stats_ms(rec["vqa3_ttft"]),
                    "vqa3_errors": rec["vqa3_errs"],
                    "asr_latency": _stats_ms(rec["asr_lats"]),
                    "asr_errors": rec["asr_errs"],
                    "tts_first_chunk": _stats_ms(rec["tts_ttfa"]),
                    "tts_rtf_mean": round(sum(rec["tts_rtfs"]) / len(rec["tts_rtfs"]), 3) if rec["tts_rtfs"] else 0.0,
                    "tts_errors": rec["tts_errs"],
                    "yolo": yolo_out,
                    "resources": mon.summarize_scenario(sc),
                }
            else:
                print(f"[benchmark] Unknown scenario skipped: {sc}", flush=True)
    finally:
        mon.stop()

    out_obj = {
        "generated_at_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scenarios": results,
    }
    summary_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# RTX 5090 D v2 GPU Multi-Service Benchmark Report", "", f"Generated: {out_obj['generated_at_iso']}", ""]
    for sc_key, sc_val in results.items():
        res_m = sc_val.get("resources") or {}
        lines.append(f"## {sc_key.upper()} (duration={sc_val.get('duration_s', 0)}s)")
        lines.append(
            f"- GPU VRAM peak: {res_m.get('gpu_mem_used_peak_mib', 0)} MiB "
            f"(project attributed peak: {res_m.get('project_vram_peak_mib', 0)} MiB), "
            f"GPU util mean/peak: {res_m.get('gpu_util_mean_pct', 0)}% / {res_m.get('gpu_util_peak_pct', 0)}%, "
            f"CPU mean: {res_m.get('host_cpu_mean_pct', 0)}%"
        )
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[benchmark] Wrote {summary_path}, {csv_path}, {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
