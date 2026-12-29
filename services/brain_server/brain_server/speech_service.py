"""Standalone Speech Microservice (contextual Paraformer ASR + CosyVoice2 streaming TTS).

Intended to run inside the /opt/venvs/modular environment inside tour_guide_brain (port 8115)
with model weights persisted under /home/zzh/workspace/agibot_x2_tour_guide/models.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
import hashlib
import io
import json
import math
import os
import queue
import random
import re
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - allow lightweight system python without numpy
    np = None  # type: ignore

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .action_catalog import resolve_project_root
from .asr_hotwords import SceneHotwords
from .tts_normalizer import load_tts_config, normalize_text_for_tts, split_sentences_for_tts

PROJECT_DIR = resolve_project_root()
MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(PROJECT_DIR / "models")))
SENSEVOICE_DIR = Path(os.environ.get("SENSEVOICE_MODEL_DIR", str(MODELS_DIR / "sensevoice")))
DEFAULT_ASR_ENGINE = "paraformer"
PARAFORMER_MODEL_ID = "iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404"
COSYVOICE_DIR = Path(os.environ.get("COSYVOICE_MODEL_DIR", str(MODELS_DIR / "cosyvoice2")))
COSYVOICE_REPO = Path(os.environ.get("COSYVOICE_REPO_DIR", "/opt/CosyVoice"))

if COSYVOICE_REPO.exists():
    for extra in (COSYVOICE_REPO, COSYVOICE_REPO / "third_party" / "Matcha-TTS"):
        if extra.exists() and str(extra) not in sys.path:
            sys.path.insert(0, str(extra))

app = FastAPI(title="AgiBot X2 Local Speech Service (Paraformer + CosyVoice2)", version="0.2.0")


_SPOKEN_DIGIT_MAP = {
    "零": "0",
    "〇": "0",
    "幺": "1",
    "一": "1",
    "二": "2",
    "两": "2",
    "三": "3",
    "四": "4",
    "五": "5",
    "六": "6",
    "七": "7",
    "八": "8",
    "九": "9",
}
_SPOKEN_18F_ROOM_RE = re.compile(r"([幺一]八[零〇幺一][零〇幺一二三四五六七八九])")


_ASR_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]+")


def _normalize_asr_domain_text(text: str) -> str:
    """Fix recurring domain homophones and spoken 18F room digits after Paraformer/SenseVoice decode."""
    out = _ASR_EMOJI_RE.sub("", str(text or "")).strip()
    out = _SPOKEN_18F_ROOM_RE.sub(
        lambda m: "".join(_SPOKEN_DIGIT_MAP.get(ch, ch) for ch in m.group(1)),
        out,
    )
    # Fix recurring homophones of G1 wake word "小宇" anywhere in noisy tour-hall utterances
    # (supports repeated calls like "小雨小雨小雨小雨" and mid-utterance wake after crowd chatter,
    # while protecting genuine weather phrases like "下小雨" / "有小雨" / "转小雨").
    out = re.sub(
        r"(?<![下有会暴中大阵毛飘转夹])小雨|(?:晓宇|小语|小玉|小羽|小禹|脚与|校与|小你)",
        "小宇",
        out,
    )
    for wrong, right in (
        ("你好零七六", "你好灵犀"),
        ("你好076", "你好灵犀"),
        ("你好07", "你好灵犀"),
        ("你好零七", "你好灵犀"),
        ("幺八幺室", "1814"),
        ("机械笔", "机械臂"),
        ("机械比", "机械臂"),
        ("机器必", "机械臂"),
        ("机器哥", "机器狗"),
        ("宇树鸡一", "宇树G1"),
        ("宇树机一", "宇树G1"),
        ("宇树人行", "宇树G1人形"),
        ("语素人行", "宇树G1人形"),
        ("吕树进", "宇树G1"),
        ("宇树进", "宇树G1"),
        ("空间智能实s", "空间智能实验室"),
        ("空间智能实S", "空间智能实验室"),
        ("空间智能CS", "空间智能实验室"),
        ("空间智能cs", "空间智能实验室"),
        ("具身智能实s", "具身智能实验室"),
        ("具身智能实S", "具身智能实验室"),
        ("共行中的一颗心", "比个心"),
        ("比一颗心", "比个心"),
        ("带机位", "待机位"),
        ("大机位", "待机位"),
        ("待机为", "待机位"),
        ("待机未", "待机位"),
        ("银宾位", "迎宾位"),
        ("后退一里", "后退一米"),
        ("前进一里", "前进一米"),
        ("向前走一里", "向前走一米"),
        ("往前走一里", "往前走一米"),
        ("后会应你", "后退一米"),
        ("后会一米", "后退一米"),
    ):
        if wrong in out:
            out = out.replace(wrong, right)
    return out


def preprocess_asr_audio(
    audio_bytes: bytes,
    suffix: str = ".wav",
    *,
    target_rms_dbfs: float = -18.0,
    max_gain_db: float = 24.0,
    peak_ceiling_dbfs: float = -1.0,
    trim_pad_ms: int = 180,
    passthrough_if_speech: bool = False,
    quiet_agc_threshold_dbfs: float = -44.0,
    min_rms: Optional[float] = None,
) -> Tuple[bytes, Dict[str, Any]]:
    """Pre-condition WAV PCM16 audio before SenseVoice ASR: DC removal, ~80Hz HPF, trim & AGC.

    Lifts quiet far-field (-35 dBFS) robot speech into SenseVoice's sweet spot (~-18 dBFS)
    while guarding silence/residual noise against noise explosion and avoiding clipping.
    Falls back to lossless passthrough for non-WAV or when NumPy is unavailable.
    """
    stats: Dict[str, Any] = {
        "applied": False,
        "is_silence": False,
        "gain_db": 0.0,
        "orig_rms_dbfs": None,
        "out_rms_dbfs": None,
        "trimmed_ms": 0,
    }
    if np is None or not audio_bytes:
        return audio_bytes, stats
    ext = (suffix or ".wav").lower()
    is_riff = len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE"
    if not is_riff and ext != ".wav":
        return audio_bytes, stats
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            n_ch = int(wf.getnchannels())
            sampwidth = int(wf.getsampwidth())
            sr = int(wf.getframerate())
            n_frames = int(wf.getnframes())
            raw = wf.readframes(n_frames)
    except Exception:
        return audio_bytes, stats
    if sampwidth != 2 or sr <= 0 or n_frames <= 0 or not raw:
        return audio_bytes, stats

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_ch > 1:
        usable = (samples.size // n_ch) * n_ch
        if usable <= 0:
            return audio_bytes, stats
        samples = samples[:usable].reshape(-1, n_ch).mean(axis=1)
    if samples.size < 32:
        return audio_bytes, stats

    # 2.5) Strip LocalVQE dead-zero edge frames (>= 20 ms exact 0x0000 blocks) before ASR
    min_zero_run = max(160, int(round(sr * 0.02)))
    if samples.size > min_zero_run:
        orig_n = int(samples.size)
        nz = np.flatnonzero(samples != 0.0)
        if nz.size > 0:
            z_start = int(nz[0]) if int(nz[0]) >= min_zero_run else 0
            z_end = (int(nz[-1]) + 1) if (orig_n - (int(nz[-1]) + 1)) >= min_zero_run else orig_n
            if (z_start > 0 or z_end < orig_n) and (z_end - z_start) >= 32:
                samples = samples[z_start:z_end]
                if n_ch == 1:
                    pcm_out = raw[z_start * 2 : z_end * 2]
                else:
                    pcm_out = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                z_buf = io.BytesIO()
                with wave.open(z_buf, "wb") as zwf:
                    zwf.setnchannels(1)
                    zwf.setsampwidth(2)
                    zwf.setframerate(sr)
                    zwf.writeframes(pcm_out)
                audio_bytes = z_buf.getvalue()
                stats["trimmed_zero_ms"] = int(round(((z_start + (orig_n - z_end)) / float(sr)) * 1000.0))

    from .speech_gate import RMS_PCM16, speech_gate
    eff_min_rms = float(min_rms) if min_rms is not None else float(RMS_PCM16)
    x, orig_rms, orig_peak, silent = speech_gate(samples, sr, min_rms=eff_min_rms)
    stats["orig_rms_dbfs"] = round(20.0 * math.log10(max(orig_rms, 1e-7)), 1)

    # 3) Silence / residual-noise gate: never amplify ultra-quiet echo/noise into hallucinations
    if silent:
        stats["is_silence"] = True
        stats["out_rms_dbfs"] = stats["orig_rms_dbfs"]
        return audio_bytes, stats
    skip_trim = False
    if passthrough_if_speech:
        if float(stats["orig_rms_dbfs"]) >= float(quiet_agc_threshold_dbfs):
            stats["out_rms_dbfs"] = stats["orig_rms_dbfs"]
            stats["passthrough"] = True
            return audio_bytes, stats
        # Far-field / quiet speech (< quiet_agc_threshold_dbfs): remove DC & gently lift to Paraformer sweet spot
        x = (samples - float(np.mean(samples))).astype(np.float32)
        target_rms_dbfs = min(float(target_rms_dbfs), -19.0)
        max_gain_db = min(float(max_gain_db), 18.0)
        skip_trim = True

    # 4) Leading / trailing silence trim (keep trim_pad_ms around detected speech; skipped on pre-VAD quiet audio)
    hop = max(1, int(round(sr * 0.02)))  # 20 ms frames
    n_hops = x.size // hop
    trimmed_ms = 0
    if not skip_trim and n_hops >= 25:  # only trim audio >= 500 ms
        frames = x[: n_hops * hop].reshape(n_hops, hop)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        thr = max(2.0e-4, min(orig_rms * 0.25, orig_peak * 0.08))
        active = np.flatnonzero(frame_rms >= thr)
        if active.size > 0:
            pad_samples = int(round(sr * (max(0, int(trim_pad_ms)) / 1000.0)))
            start_idx = max(0, int(active[0]) * hop - pad_samples)
            end_idx = min(x.size, (int(active[-1]) + 1) * hop + pad_samples)
            min_keep = int(round(sr * 0.25))
            if (end_idx - start_idx) >= min_keep and (start_idx > 0 or end_idx < x.size):
                trimmed_samples = x.size - (end_idx - start_idx)
                trimmed_ms = int(round((trimmed_samples / float(sr)) * 1000.0))
                x = x[start_idx:end_idx]

    # 5) Active-speech RMS + peak ceiling AGC
    n_h2 = x.size // hop
    if n_h2 >= 5:
        f2 = x[: n_h2 * hop].reshape(n_h2, hop)
        fr2 = np.sqrt(np.mean(f2 * f2, axis=1))
        top_k = max(1, int(math.ceil(n_h2 * 0.4)))
        active_rms = float(np.mean(np.sort(fr2)[-top_k:]))
    else:
        active_rms = float(np.sqrt(np.mean(x * x)))

    target_rms = 10.0 ** (float(target_rms_dbfs) / 20.0)
    max_gain_lin = 10.0 ** (float(max_gain_db) / 20.0)
    peak_ceil = 10.0 ** (float(peak_ceiling_dbfs) / 20.0)
    cur_peak = float(np.max(np.abs(x)))

    gain = target_rms / max(active_rms, 1e-5)
    gain = max(0.5, min(max_gain_lin, gain))
    if cur_peak * gain > peak_ceil:
        gain = peak_ceil / max(cur_peak, 1e-6)
    x = np.clip(x * float(gain), -0.999, 0.999)

    out_rms = float(np.sqrt(np.mean(x * x)))
    pcm_out = np.clip(np.rint(x * 32767.0), -32768.0, 32767.0).astype("<i2").tobytes()
    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as wf_out:
        wf_out.setnchannels(1)
        wf_out.setsampwidth(2)
        wf_out.setframerate(sr)
        wf_out.writeframes(pcm_out)

    stats["applied"] = True
    stats["gain_db"] = round(20.0 * math.log10(max(gain, 1e-5)), 1)
    stats["out_rms_dbfs"] = round(20.0 * math.log10(max(out_rms, 1e-7)), 1)
    stats["trimmed_ms"] = trimmed_ms
    return out_buf.getvalue(), stats


class TtsPayload(BaseModel):
    text: str
    speaker_prompt_text: str = ""
    mode: str = ""
    instruct_text: str = ""
    prompt_wav: str = ""
    speed: Optional[float] = None
    stream: bool = True
    normalize: bool = True


_DEBUG_SAVE_LOCK = threading.Lock()
_LAST_DEBUG_STAMP = ""
_DEBUG_SEQ = 0


def _is_asr_debug_enabled() -> bool:
    return os.environ.get("ASR_DEBUG_DUMP", "1").strip().lower() not in ("0", "false", "no", "off")


def _get_asr_debug_dir() -> Path:
    custom = os.environ.get("ASR_DEBUG_DIR", "").strip()
    if custom:
        return Path(custom)
    return resolve_project_root() / "logs" / "asr_debug"


def _wav_duration_ms(audio_bytes: bytes) -> int:
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            sr = int(wf.getframerate() or 16000)
            n_frames = int(wf.getnframes() or 0)
            return int(round((n_frames / max(1, sr)) * 1000.0))
    except Exception:
        return 0


def save_asr_debug_triple(
    *,
    raw_bytes: bytes,
    proc_bytes: bytes,
    suffix: str,
    engine: str,
    text: str,
    raw_text: str,
    asr_ms: float,
    prep_stats: Dict[str, Any],
) -> Optional[str]:
    """Persist pre/post-processed WAV and metadata JSON under logs/asr_debug for listening diagnostics."""
    if not _is_asr_debug_enabled():
        return None
    global _LAST_DEBUG_STAMP, _DEBUG_SEQ
    ext = (suffix or ".wav").lower()
    if not ext.startswith("."):
        ext = "." + ext
    with _DEBUG_SAVE_LOCK:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        if stamp == _LAST_DEBUG_STAMP:
            _DEBUG_SEQ += 1
        else:
            _LAST_DEBUG_STAMP = stamp
            _DEBUG_SEQ = 0
        clip_id = f"{stamp}_{int((time.time() % 1.0) * 1000):03d}_{_DEBUG_SEQ:02d}"

    out_dir = _get_asr_debug_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_name = f"{clip_id}_raw{ext}"
    proc_name = f"{clip_id}_proc{ext}"
    meta_name = f"{clip_id}.json"

    try:
        (out_dir / raw_name).write_bytes(raw_bytes)
        (out_dir / proc_name).write_bytes(proc_bytes if proc_bytes else raw_bytes)
        meta = {
            "id": clip_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "engine": engine,
            "raw_wav": raw_name,
            "proc_wav": proc_name,
            "raw_bytes": len(raw_bytes),
            "proc_bytes": len(proc_bytes),
            "duration_ms": _wav_duration_ms(raw_bytes),
            "asr_ms": asr_ms,
            "raw_text": raw_text,
            "text": text,
            "audio_prep": dict(prep_stats or {}),
        }
        (out_dir / meta_name).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        max_keep = max(5, int(os.environ.get("ASR_DEBUG_MAX_FILES", "80") or "80"))
        metas = sorted(out_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old_meta in metas[max_keep:]:
            stem = old_meta.stem
            for victim in out_dir.glob(f"{stem}*"):
                try:
                    victim.unlink()
                except Exception:
                    pass
        return clip_id
    except Exception:
        return None


def list_asr_debug_clips(limit: int = 30) -> Dict[str, Any]:
    out_dir = _get_asr_debug_dir()
    lim = max(1, min(200, int(limit or 30)))
    clips: List[Dict[str, Any]] = []
    if out_dir.is_dir():
        metas = sorted(out_dir.glob("*.json"), key=lambda p: p.name, reverse=True)
        for mpath in metas[:lim]:
            try:
                data = json.loads(mpath.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("id"):
                    clips.append(data)
            except Exception:
                continue
    return {
        "enabled": _is_asr_debug_enabled(),
        "dir": str(out_dir),
        "engine": os.environ.get("ASR_ENGINE", DEFAULT_ASR_ENGINE).strip().lower() or DEFAULT_ASR_ENGINE,
        "clips": clips,
    }


def resolve_asr_debug_file(filename: str) -> Optional[Path]:
    clean = Path(str(filename or "").strip()).name
    if not clean or clean in (".", ".."):
        return None
    if not (clean.endswith(".wav") or clean.endswith(".json")):
        return None
    out_dir = _get_asr_debug_dir().resolve()
    cand = (out_dir / clean).resolve()
    try:
        cand.relative_to(out_dir)
    except ValueError:
        return None
    return cand if cand.is_file() else None


class SpeechRuntime:
    def __init__(self) -> None:
        self.asr_engine: str = os.environ.get("ASR_ENGINE", DEFAULT_ASR_ENGINE).strip().lower() or DEFAULT_ASR_ENGINE
        self.requested_asr_engine = self.asr_engine
        self._scene_hotwords = SceneHotwords(PROJECT_DIR / "config")
        self.asr_fallback_reason = ""
        self.asr_model: Any = None
        self.asr_ready: bool = False
        self.asr_error: str = ""
        self.tts_model: Any = None
        self.tts_ready: bool = False
        self.tts_error: str = ""
        self.prompt_wav_path: Optional[Path] = None
        self._asr_lock = threading.Lock()
        self._tts_lock = threading.Lock()
        # Backwards-compatible alias kept for external introspection/tests
        self._gpu_lock = self._tts_lock
        self._prompt_wav_cache: Dict[str, Optional[Path]] = {}
        self._cached_spk_ids: "OrderedDict[str, str]" = OrderedDict()
        self._max_cached_spks: int = 24
        self._last_mode: str = "instruct2"
        self._last_instruct: str = ""
        self._last_speed: float = 1.05

    def load_models(self) -> None:
        self._load_asr()
        self._load_cosyvoice2()

    def _load_asr(self) -> None:
        eng = (os.environ.get("ASR_ENGINE", self.asr_engine) or DEFAULT_ASR_ENGINE).strip().lower()
        if eng not in ("sensevoice", "paraformer", "whisper"):
            eng = DEFAULT_ASR_ENGINE
        self.asr_model = None
        self.asr_ready = False
        self.asr_fallback_reason = ""
        self.asr_engine = eng
        self.requested_asr_engine = eng
        if eng == "paraformer":
            self._load_paraformer()
        elif eng == "whisper":
            self._load_whisper()
        else:
            self._load_sensevoice()

    def _find_model_dir(self, base: Path, marker: str) -> Optional[Path]:
        if not base.exists():
            return None
        if (base / marker).exists():
            return base
        for sub in base.rglob(marker):
            return sub.parent
        return None

    def _resolve_prompt_wav(self, explicit_path: str = "") -> Optional[Path]:
        env_p = os.environ.get("COSYVOICE_PROMPT_WAV", "").strip()
        cache_key = f"{explicit_path}|{env_p}"
        if cache_key in self._prompt_wav_cache:
            cached = self._prompt_wav_cache[cache_key]
            if cached is None or (cached.exists() and cached.is_file()):
                return cached
        candidates: List[Path] = []
        if explicit_path:
            p = Path(explicit_path)
            candidates.append(p if p.is_absolute() else PROJECT_DIR / p)
        if env_p:
            p = Path(env_p)
            candidates.append(p if p.is_absolute() else PROJECT_DIR / p)
        candidates.append(PROJECT_DIR / "data" / "audio_cache" / "custom_voice_prompt.wav")
        if COSYVOICE_REPO.exists():
            candidates.append(COSYVOICE_REPO / "asset" / "zero_shot_prompt.wav")
            candidates.extend(COSYVOICE_REPO.rglob("zero_shot_prompt.wav"))
        resolved: Optional[Path] = None
        for c in candidates:
            if c.exists() and c.is_file():
                resolved = c
                break
        self._prompt_wav_cache[cache_key] = resolved
        return resolved

    def _resolve_style(self, payload: Optional[TtsPayload] = None) -> Dict[str, Any]:
        cfg = load_tts_config()
        style_cfg = dict(cfg.get("tts_style") or {})
        mode = ((payload.mode if payload else "") or str(style_cfg.get("mode", "instruct2"))).strip().lower()
        if mode not in ("instruct2", "zero_shot"):
            mode = "instruct2"
        instruct = (payload.instruct_text if payload else "") or str(
            style_cfg.get("instruct_text", "用亲切自然、语速适中、清晰热情的科技展厅导览员语气说话<|endofprompt|>")
        )
        if "<|endofprompt|>" not in instruct:
            instruct = instruct.strip() + "<|endofprompt|>"
        zero_shot_prompt = (payload.speaker_prompt_text if payload else "") or str(
            style_cfg.get("zero_shot_prompt_text", "希望你以后能够做的比我还好呦。")
        )
        prompt_wav = self._resolve_prompt_wav(
            (payload.prompt_wav if payload else "") or str(style_cfg.get("prompt_wav", ""))
        )
        raw_speed = payload.speed if (payload and payload.speed is not None) else style_cfg.get("speed", 1.05)
        speed = max(0.7, min(1.4, float(raw_speed)))
        return {
            "mode": mode,
            "instruct_text": instruct,
            "zero_shot_prompt_text": zero_shot_prompt,
            "prompt_wav": prompt_wav,
            "speed": speed,
            "cfg": cfg,
        }

    def _ensure_speaker_cached(self, mode: str, prompt_or_instruct: str, prompt_wav: Path) -> str:
        mtime = prompt_wav.stat().st_mtime if prompt_wav.exists() else 0.0
        sig = f"{mode}|{prompt_or_instruct}|{prompt_wav}|{mtime:.3f}"
        spk_id = "tg_" + hashlib.sha1(sig.encode("utf-8")).hexdigest()[:12]
        if spk_id in self._cached_spk_ids and spk_id in self.tts_model.frontend.spk2info:
            self._cached_spk_ids.move_to_end(spk_id)
            return spk_id
        while len(self._cached_spk_ids) >= self._max_cached_spks:
            old_id, _ = self._cached_spk_ids.popitem(last=False)
            self.tts_model.frontend.spk2info.pop(old_id, None)
        self.tts_model.add_zero_shot_spk(prompt_or_instruct, str(prompt_wav), spk_id)
        if mode == "instruct2":
            self._align_instruct_prompt_tokens(spk_id)
        self._cached_spk_ids[spk_id] = sig
        return spk_id

    def _align_instruct_prompt_tokens(self, spk_id: str) -> None:
        """Align cached prompt speech tokens in instruct2 mode to a multiple of hop=25 to avoid first-chunk padding."""
        import torch  # type: ignore

        info = self.tts_model.frontend.spk2info.get(spk_id)
        if not isinstance(info, dict) or "flow_prompt_speech_token" not in info:
            return
        tok = info["flow_prompt_speech_token"]
        orig_len = int(tok.shape[1]) if getattr(tok, "ndim", 0) >= 2 else 0
        aligned_len = (orig_len // 25) * 25
        if aligned_len < 25 or aligned_len == orig_len:
            return
        info["flow_prompt_speech_token"] = tok[:, :aligned_len]
        if "flow_prompt_speech_token_len" in info:
            ref = info["flow_prompt_speech_token_len"]
            info["flow_prompt_speech_token_len"] = torch.tensor([aligned_len], dtype=ref.dtype, device=ref.device)
        if "llm_prompt_speech_token" in info:
            info["llm_prompt_speech_token"] = info["llm_prompt_speech_token"][:, :aligned_len]
        if "llm_prompt_speech_token_len" in info:
            ref = info["llm_prompt_speech_token_len"]
            info["llm_prompt_speech_token_len"] = torch.tensor([aligned_len], dtype=ref.dtype, device=ref.device)
        if "prompt_speech_feat" in info:
            info["prompt_speech_feat"] = info["prompt_speech_feat"][:, : 2 * aligned_len, :]
        if "prompt_speech_feat_len" in info:
            ref = info["prompt_speech_feat_len"]
            info["prompt_speech_feat_len"] = torch.tensor([2 * aligned_len], dtype=ref.dtype, device=ref.device)

    @staticmethod
    def _resolve_seed(spk_id: str) -> int:
        """Return a deterministic synthesis seed for the given speaker cache key."""
        try:
            base = int(os.environ.get("COSYVOICE_SEED", "42"))
        except ValueError:
            base = 42
        digest = int(hashlib.sha1(spk_id.encode("utf-8")).hexdigest()[:8], 16)
        return (base ^ digest) % 2147483647 or 42

    @staticmethod
    def _seed_cosyvoice(seed: int) -> None:
        """Seed RNGs before CosyVoice2 sampling to keep speaking rate and timbre steady."""
        try:
            from cosyvoice.utils.common import set_all_random_seed  # type: ignore

            set_all_random_seed(int(seed))
            return
        except Exception:
            pass
        random.seed(int(seed))
        try:
            import numpy as np  # type: ignore

            np.random.seed(int(seed))
        except Exception:
            pass
        try:
            import torch  # type: ignore

            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
        except Exception:
            pass

    @staticmethod
    def _apply_speed_waveform(wav_tensor: Any, sample_rate: int, speed: float) -> Any:
        """Apply pitch-preserving tempo adjustment uniformly across stream and non-stream outputs."""
        if abs(float(speed) - 1.0) < 1e-3:
            return wav_tensor
        if getattr(wav_tensor, "shape", None) and wav_tensor.shape[-1] < int(max(1, sample_rate) * 0.12):
            return wav_tensor
        spd = max(0.7, min(1.4, float(speed)))
        cpu_wav = wav_tensor.detach().float().cpu()
        try:
            import torchaudio  # type: ignore

            out, _ = torchaudio.sox_effects.apply_effects_tensor(
                cpu_wav,
                int(sample_rate),
                [["tempo", "-s", f"{spd:.3f}"]],
            )
            if out.numel() > 0:
                return out
        except Exception:
            pass
        import torch.nn.functional as F  # type: ignore

        target_len = max(1, int(round(cpu_wav.shape[-1] / spd)))
        return F.interpolate(cpu_wav.unsqueeze(0), size=target_len, mode="linear", align_corners=False).squeeze(0)

    def _find_local_vad_dir(self) -> Optional[Path]:
        env_vad = os.environ.get("SENSEVOICE_VAD_DIR", "").strip()
        candidates: List[Path] = []
        if env_vad:
            candidates.append(Path(env_vad))
        candidates.extend(
            [
                MODELS_DIR / "fsmn_vad",
                MODELS_DIR / "fsmn-vad",
                MODELS_DIR / "vad",
                MODELS_DIR / "speech_fsmn_vad_zh-cn-16k-common-pytorch",
            ]
        )
        for c in candidates:
            found = self._find_model_dir(c, "model.pt") or self._find_model_dir(c, "am.mvn")
            if found is not None:
                return found
        ms_cache = MODELS_DIR / "modelscope_cache"
        if ms_cache.exists():
            for marker in ("model.pt", "am.mvn"):
                for sub in ms_cache.rglob(marker):
                    if "vad" in str(sub.parent).lower():
                        return sub.parent
        return None

    def _load_sensevoice(self) -> None:
        model_dir = self._find_model_dir(SENSEVOICE_DIR, "model.pt")
        if model_dir is None:
            self.asr_error = f"SenseVoice weights not found under {SENSEVOICE_DIR}"
            return
        try:
            from funasr import AutoModel  # type: ignore

            enable_fsmn_vad = str(os.environ.get("SENSEVOICE_ENABLE_FSMN_VAD", "")).strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            vad_dir = self._find_local_vad_dir() if enable_fsmn_vad else None
            auto_kwargs: Dict[str, Any] = {
                "model": str(model_dir),
                "vad_model": str(vad_dir) if vad_dir is not None else None,
                "device": "cuda:0",
                "disable_update": True,
            }
            if vad_dir is not None:
                auto_kwargs["vad_kwargs"] = {"max_single_segment_time": 30000}
            self.asr_model = AutoModel(**auto_kwargs)
            self.asr_ready = True
            self.asr_error = ""
        except Exception as exc:
            self.asr_error = f"Failed to load SenseVoice: {exc}"

    def _load_paraformer(self) -> None:
        override = os.environ.get("PARAFORMER_MODEL_DIR", "").strip()
        model_id = os.environ.get("PARAFORMER_MODEL_ID", "").strip()
        cache = Path(os.environ.get("MODELSCOPE_CACHE", str(MODELS_DIR / "modelscope_cache")))
        candidates = (
            (Path(override),) if override else (
                MODELS_DIR / "paraformer_contextual",
                cache / "models" / PARAFORMER_MODEL_ID.replace("/", "--") / "snapshots" / "master",
                cache / PARAFORMER_MODEL_ID,
            )
        )
        local_dir = next((p for p in candidates if (p / "model.pt").is_file()), None)
        try:
            if local_dir is None and (override or not model_id):
                raise FileNotFoundError(f"Contextual Paraformer weights missing: {candidates[0]}")
            from funasr import AutoModel  # type: ignore

            vad_dir = self._find_local_vad_dir() if os.environ.get("PARAFORMER_ENABLE_FSMN_VAD") == "1" else None
            kwargs: Dict[str, Any] = {
                "model": str(local_dir) if local_dir is not None else model_id,
                "vad_model": str(vad_dir) if vad_dir is not None else None,
                "device": "cuda:0",
                "disable_update": True,
            }
            if vad_dir is not None:
                kwargs["vad_kwargs"] = {"max_single_segment_time": 30000}
            candidate = AutoModel(**kwargs)
            if not callable(getattr(candidate.model, "generate_hotwords_list", None)):
                raise ValueError("Model does not support native contextual hotwords")
            self.asr_model = candidate
            self.asr_ready = True
            self.asr_error = ""
        except Exception as exc:
            self.asr_fallback_reason = f"Failed to load contextual Paraformer: {exc}"
            print(f"[speech_service] {self.asr_fallback_reason}; using SenseVoice", flush=True)
            self.asr_engine = "sensevoice"
            self._load_sensevoice()

    @property
    def asr_hotwords(self) -> str:
        return self._scene_hotwords.get(os.environ.get("ASR_HOTWORDS", ""))

    def _load_whisper(self) -> None:
        model_name = os.environ.get("WHISPER_MODEL", "turbo").strip() or "turbo"
        try:
            import whisper  # type: ignore

            self.asr_model = whisper.load_model(model_name, device="cuda")
            self.asr_ready = True
            self.asr_error = ""
        except Exception as exc:
            self.asr_error = f"Failed to load Whisper ({model_name}): {exc}; falling back to SenseVoice"
            self.asr_engine = "sensevoice"
            self._load_sensevoice()

    def _load_cosyvoice2(self) -> None:
        model_dir = self._find_model_dir(COSYVOICE_DIR, "cosyvoice2.yaml") or self._find_model_dir(
            COSYVOICE_DIR, "llm.pt"
        )
        if model_dir is None:
            self.tts_error = f"CosyVoice2 weights not found under {COSYVOICE_DIR}"
            return
        try:
            from cosyvoice.cli.cosyvoice import CosyVoice2  # type: ignore

            self.tts_model = CosyVoice2(str(model_dir), load_jit=False, load_trt=False, fp16=True)
            style = self._resolve_style()
            self.prompt_wav_path = style["prompt_wav"]
            self._last_mode = style["mode"]
            self._last_instruct = style["instruct_text"]
            self._last_speed = style["speed"]
            if self.prompt_wav_path is not None:
                prompt_text = (
                    style["instruct_text"] if style["mode"] == "instruct2" else style["zero_shot_prompt_text"]
                )
                self._ensure_speaker_cached(style["mode"], prompt_text, self.prompt_wav_path)
            self.tts_ready = True
            self.tts_error = ""
            if os.environ.get("SPEECH_WARMUP_ON_STARTUP", "1") == "1":
                self._warmup_cosyvoice2(style)
        except Exception as exc:
            self.tts_error = f"Failed to load CosyVoice2: {exc}"

    def _warmup_cosyvoice2(self, style: Dict[str, Any]) -> None:
        """Warm up LLM, Flow (finalize=False/True), and HiFT CUDA kernels on startup."""
        warmup_text = "您好，欢迎来到幺八零一科研实验室，我们现在开始参观。"
        try:
            for _ in self._iter_clause_audio_chunks(warmup_text, style, stream=True):
                pass
        except Exception:
            pass

    def transcribe(self, audio_bytes: bytes, suffix: str = ".wav", *, min_rms: Optional[float] = None) -> Dict[str, Any]:
        if not self.asr_ready or self.asr_model is None:
            raise RuntimeError(self.asr_error or "ASR model not loaded")
        t0 = time.perf_counter()
        if min_rms is None and self.asr_engine in ("paraformer", "sensevoice"):
            default_rms = "30.0" if self.asr_engine == "sensevoice" else "15.0"
            env_min = os.environ.get("X2_ASR_MIN_RMS", default_rms).strip()
            try:
                min_rms = max(1.0, float(env_min))
            except ValueError:
                min_rms = float(default_rms)
        proc_bytes, prep_stats = preprocess_asr_audio(
            audio_bytes,
            suffix=suffix,
            passthrough_if_speech=(self.asr_engine == "paraformer"),
            quiet_agc_threshold_dbfs=-24.0 if self.asr_engine == "paraformer" else -44.0,
            min_rms=min_rms,
        )
        if prep_stats.get("is_silence"):
            clip_id = save_asr_debug_triple(
                raw_bytes=audio_bytes,
                proc_bytes=proc_bytes,
                suffix=suffix,
                engine=self.asr_engine,
                text="",
                raw_text="[SILENCE_SKIPPED]",
                asr_ms=0.0,
                prep_stats=prep_stats,
            )
            return {"text": "", "asr_ms": 0.0, "audio_prep": prep_stats, "engine": self.asr_engine, "debug_clip": clip_id}
        asr_lock = getattr(self, "_asr_lock", self._gpu_lock)
        raw_text = ""
        text = ""
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(proc_bytes)
            tmp.flush()
            with asr_lock:
                if self.asr_engine == "whisper":
                    w_res = self.asr_model.transcribe(
                        tmp.name,
                        language=os.environ.get("SENSEVOICE_LANGUAGE", "zh"),
                        initial_prompt=self.asr_hotwords,
                        fp16=True,
                    )
                    raw_text = str((w_res or {}).get("text", ""))
                    text = raw_text.strip()
                else:
                    gen_kwargs: Dict[str, Any] = {
                        "input": tmp.name,
                        "cache": {},
                        "batch_size_s": 60,
                    }
                    if self.asr_engine == "paraformer":
                        gen_kwargs["hotword"] = self.asr_hotwords
                    else:
                        gen_kwargs["language"] = os.environ.get("SENSEVOICE_LANGUAGE", "zh")
                        gen_kwargs["use_itn"] = True
                    res = self.asr_model.generate(**gen_kwargs)
                    if isinstance(res, list) and res:
                        raw_text = str(res[0].get("text", ""))
                    if self.asr_engine == "sensevoice":
                        try:
                            from funasr.utils.postprocess_utils import rich_transcription_postprocess  # type: ignore

                            text = rich_transcription_postprocess(raw_text).strip()
                        except Exception:
                            text = raw_text.strip()
                    else:
                        text = raw_text.strip()
        text = _normalize_asr_domain_text(text)
        asr_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        clip_id = save_asr_debug_triple(
            raw_bytes=audio_bytes,
            proc_bytes=proc_bytes,
            suffix=suffix,
            engine=self.asr_engine,
            text=text,
            raw_text=raw_text,
            asr_ms=asr_ms,
            prep_stats=prep_stats,
        )
        print(
            f"[speech_service] ASR({self.asr_engine}) {len(audio_bytes)}B -> {asr_ms}ms "
            f"(agc={prep_stats.get('gain_db', 0.0):+.1f}dB trim={prep_stats.get('trimmed_ms', 0)}ms) "
            f"| text={text!r}",
            flush=True,
        )
        return {
            "text": text,
            "asr_ms": asr_ms,
            "audio_prep": prep_stats,
            "engine": self.asr_engine,
            "debug_clip": clip_id,
        }

    def _iter_clause_audio_chunks(
        self, spoken_text: str, style: Dict[str, Any], stream: bool = True
    ) -> Iterator[Tuple[Any, float]]:
        import torch  # type: ignore

        prompt_wav: Optional[Path] = style["prompt_wav"]
        if prompt_wav is None or not prompt_wav.exists():
            fallback_wav = Path("/tmp/cosyvoice_fallback_16k.wav")
            if not fallback_wav.exists():
                with getattr(self, "_tts_lock", self._gpu_lock):
                    if not fallback_wav.exists():
                        with wave.open(str(fallback_wav), "wb") as wf:
                            wf.setnchannels(1)
                            wf.setsampwidth(2)
                            wf.setframerate(16000)
                            wf.writeframes(b"\x00" * (16000 * 2))
            prompt_wav = fallback_wav

        mode = style["mode"]
        prompt_or_instruct = style["instruct_text"] if mode == "instruct2" else style["zero_shot_prompt_text"]
        # Always run CosyVoice2 at speed=1.0 and apply pitch-preserving sox tempo uniformly
        # across both stream=True and stream=False to avoid F.interpolate pitch shifts.
        cosy_speed = 1.0
        sr = int(self.tts_model.sample_rate)

        # True streaming: produce GPU chunks in a worker thread into a bounded queue so chunk 0
        # streams out immediately over HTTP while GPU synthesizes chunks 1..N.
        chunk_q: "queue.Queue[Tuple[str, Any]]" = queue.Queue(maxsize=4)
        cancel_ev = threading.Event()

        def _producer() -> None:
            try:
                with getattr(self, "_tts_lock", self._gpu_lock):
                    self.prompt_wav_path = prompt_wav
                    self._last_mode = mode
                    self._last_instruct = style["instruct_text"]
                    self._last_speed = style["speed"]
                    spk_id = self._ensure_speaker_cached(mode, prompt_or_instruct, prompt_wav)
                    self._seed_cosyvoice(self._resolve_seed(spk_id))
                    if hasattr(self.tts_model, "model"):
                        self.tts_model.model.token_hop_len = 25
                        self.tts_model.model.stream_scale_factor = 1
                    t0 = time.perf_counter()
                    if mode == "instruct2":
                        gen = self.tts_model.inference_instruct2(
                            spoken_text,
                            style["instruct_text"],
                            str(prompt_wav),
                            zero_shot_spk_id=spk_id,
                            stream=stream,
                            speed=cosy_speed,
                        )
                    else:
                        gen = self.tts_model.inference_zero_shot(
                            spoken_text,
                            style["zero_shot_prompt_text"],
                            str(prompt_wav),
                            zero_shot_spk_id=spk_id,
                            stream=stream,
                            speed=cosy_speed,
                        )
                    def _put_if_alive(item: Tuple[str, Any]) -> bool:
                        while not cancel_ev.is_set():
                            try:
                                chunk_q.put(item, timeout=0.1)
                                return True
                            except queue.Full:
                                continue
                        return False

                    for chunk in gen:
                        if cancel_ev.is_set():
                            break
                        wav_chunk = chunk["tts_speech"].cpu()
                        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        if not _put_if_alive(("chunk", (wav_chunk, elapsed_ms))):
                            break
            except Exception as exc:
                while not cancel_ev.is_set():
                    try:
                        chunk_q.put(("error", exc), timeout=0.1)
                        break
                    except queue.Full:
                        continue
            finally:
                while not cancel_ev.is_set():
                    try:
                        chunk_q.put(("done", None), timeout=0.1)
                        break
                    except queue.Full:
                        continue

        worker = threading.Thread(target=_producer, daemon=True)
        worker.start()
        try:
            while True:
                kind, payload_item = chunk_q.get()
                if kind == "done":
                    break
                if kind == "error":
                    raise payload_item
                wav_chunk, elapsed_ms = payload_item
                yield self._apply_speed_waveform(wav_chunk, sr, style["speed"]), elapsed_ms
        finally:
            # P1-6: Signal cancellation AND drain bounded queue before joining so producer
            # can never deadlock on a full queue when consumer breaks early.
            cancel_ev.set()
            while True:
                try:
                    chunk_q.get_nowait()
                except queue.Empty:
                    break
            worker.join(timeout=2.0)

    @staticmethod
    def _encode_wav_b64(wav_tensor: Any, sample_rate: int) -> str:
        """Encode float waveform tensor/ndarray [-1, 1] as PCM16 WAV via stdlib wave (avoids torchcodec BytesIO bugs)."""
        import numpy as _np  # type: ignore

        arr = (
            wav_tensor.detach().cpu().float().numpy()
            if hasattr(wav_tensor, "detach")
            else _np.asarray(wav_tensor, dtype=_np.float32)
        )
        arr = _np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        if arr.ndim == 0:
            channels = 1
            pcm16 = _np.zeros(0, dtype="<i2")
        elif arr.ndim == 1:
            channels = 1
            pcm16 = _np.clip(_np.round(arr * 32767.0), -32768.0, 32767.0).astype("<i2")
        else:
            if arr.shape[0] > arr.shape[-1] and arr.shape[-1] <= 8:
                arr = arr.T
            channels = max(1, int(arr.shape[0]))
            pcm16 = _np.clip(_np.round(arr.T * 32767.0), -32768.0, 32767.0).astype("<i2")

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(max(1, int(sample_rate)))
            wf.writeframes(pcm16.tobytes())
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _synthesize_clause(self, spoken_text: str, style: Dict[str, Any], stream: bool) -> Dict[str, Any]:
        import torch  # type: ignore

        t0 = time.perf_counter()
        ttfa_ms: Optional[float] = None
        chunks = []
        for wav_chunk, chunk_ms in self._iter_clause_audio_chunks(spoken_text, style, stream=stream):
            if ttfa_ms is None:
                ttfa_ms = chunk_ms
            chunks.append(wav_chunk)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not chunks:
            raise RuntimeError("CosyVoice2 produced empty audio")

        full_audio = torch.cat(chunks, dim=-1)
        wav_b64 = self._encode_wav_b64(full_audio, int(self.tts_model.sample_rate))
        return {
            "wav_b64": wav_b64,
            "sample_rate": int(self.tts_model.sample_rate),
            "ttfa_ms": ttfa_ms or total_ms,
            "total_tts_ms": total_ms,
        }

    def synthesize(self, text: str, payload: Optional[TtsPayload] = None, stream: bool = True) -> Dict[str, Any]:
        if not self.tts_ready or self.tts_model is None:
            raise RuntimeError(self.tts_error or "CosyVoice2 TTS not loaded")
        style = self._resolve_style(payload)
        do_norm = payload.normalize if payload is not None else True
        spoken_text = normalize_text_for_tts(text, config=style["cfg"]) if do_norm else text.strip()
        if not spoken_text:
            spoken_text = text.strip()
        res = self._synthesize_clause(spoken_text, style, stream=stream)
        res.update(
            {
                "normalized_text": spoken_text,
                "tts_mode": style["mode"],
                "instruct_text": style["instruct_text"],
                "prompt_wav": str(self.prompt_wav_path) if self.prompt_wav_path else "",
                "speed": style["speed"],
            }
        )
        return res

    def synthesize_stream_sentences(
        self, text: str, payload: Optional[TtsPayload] = None, stream: bool = True
    ) -> Iterator[bytes]:
        if not self.tts_ready or self.tts_model is None:
            raise RuntimeError(self.tts_error or "CosyVoice2 TTS not loaded")
        t_req = time.perf_counter()
        style = self._resolve_style(payload)
        do_norm = payload.normalize if payload is not None else True
        spoken_text = normalize_text_for_tts(text, config=style["cfg"]) if do_norm else text.strip()
        if not spoken_text:
            spoken_text = text.strip()
        max_chars = int((style["cfg"].get("streaming") or {}).get("max_sentence_chars", 42))
        clauses = split_sentences_for_tts(spoken_text, max_chars=max_chars) or [spoken_text]
        total_clauses = len(clauses)
        sample_rate = int(self.tts_model.sample_rate)
        global_idx = 0
        first_ttfa_ms: Optional[float] = None
        for c_idx, clause in enumerate(clauses):
            if not clause.strip():
                continue
            for c_chunk_idx, (wav_chunk, _) in enumerate(self._iter_clause_audio_chunks(clause, style, stream=stream)):
                elapsed_ms = round((time.perf_counter() - t_req) * 1000.0, 2)
                if first_ttfa_ms is None:
                    first_ttfa_ms = elapsed_ms
                wav_b64 = self._encode_wav_b64(wav_chunk, sample_rate)
                chunk_dur_s = round(wav_chunk.shape[-1] / float(sample_rate), 3) if sample_rate > 0 else 0.0
                line_obj = {
                    "type": "audio_chunk",
                    "index": global_idx,
                    "clause_index": c_idx,
                    "total_clauses": total_clauses,
                    "chunk_in_clause": c_chunk_idx,
                    "is_final": False,
                    "text": clause,
                    "normalized_text": spoken_text if global_idx == 0 else clause,
                    "wav_b64": wav_b64,
                    "sample_rate": sample_rate,
                    "ttfa_ms": first_ttfa_ms,
                    "elapsed_ms": elapsed_ms,
                    "chunk_duration_s": chunk_dur_s,
                    "tts_mode": style["mode"],
                    "prompt_wav": str(self.prompt_wav_path) if self.prompt_wav_path else "",
                    "speed": style["speed"],
                }
                yield (json.dumps(line_obj, ensure_ascii=False) + "\n").encode("utf-8")
                global_idx += 1

        if global_idx > 0:
            total_ms = round((time.perf_counter() - t_req) * 1000.0, 2)
            done_obj = {
                "type": "done",
                "is_final": True,
                "total_chunks": global_idx,
                "ttfa_ms": first_ttfa_ms or total_ms,
                "total_tts_ms": total_ms,
                "speed": style["speed"],
            }
            yield (json.dumps(done_obj, ensure_ascii=False) + "\n").encode("utf-8")


runtime = SpeechRuntime()


@app.on_event("startup")
async def _startup() -> None:
    if os.environ.get("SPEECH_LOAD_ON_STARTUP", "1") == "1":
        await run_in_threadpool(runtime.load_models)


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "healthy": runtime.asr_ready and runtime.tts_ready,
        "degraded": not (runtime.asr_ready and runtime.tts_ready) or bool(runtime.asr_fallback_reason),
        "requested_asr_engine": runtime.requested_asr_engine,
        "asr_ready": runtime.asr_ready,
        "asr_engine": runtime.asr_engine,
        "asr_error": runtime.asr_error,
        "asr_fallback_reason": runtime.asr_fallback_reason,
        "asr_debug_enabled": _is_asr_debug_enabled(),
        "asr_debug_dir": str(_get_asr_debug_dir()),
        "tts_ready": runtime.tts_ready,
        "tts_error": runtime.tts_error,
        "tts_mode": runtime._last_mode,
        "instruct_text": runtime._last_instruct,
        "prompt_wav": str(runtime.prompt_wav_path) if runtime.prompt_wav_path else "",
        "speed": runtime._last_speed,
        "speaker_cached": bool(runtime._cached_spk_ids),
    }


@app.post("/asr")
async def asr_endpoint(file: UploadFile = File(...)) -> Dict[str, Any]:
    data = await file.read()
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    try:
        return await run_in_threadpool(runtime.transcribe, data, suffix)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/asr/debug/recent")
async def asr_debug_recent(limit: int = 30) -> Dict[str, Any]:
    data = list_asr_debug_clips(limit=limit)
    data["engine"] = runtime.asr_engine
    return data


@app.get("/asr/debug/file/{filename}")
async def asr_debug_file(filename: str) -> Any:
    path = resolve_asr_debug_file(filename)
    if path is None:
        raise HTTPException(status_code=404, detail="ASR debug file not found")
    media = "audio/wav" if path.suffix.lower() == ".wav" else "application/json"
    return FileResponse(str(path), media_type=media)


@app.post("/tts")
def tts_endpoint(payload: TtsPayload) -> Dict[str, Any]:
    try:
        return runtime.synthesize(payload.text, payload=payload, stream=payload.stream)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/tts/stream")
def tts_stream_endpoint(payload: TtsPayload) -> StreamingResponse:
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="TTS text must not be empty")
    if not runtime.tts_ready or runtime.tts_model is None:
        raise HTTPException(status_code=503, detail=runtime.tts_error or "CosyVoice2 TTS not loaded")
    try:
        return StreamingResponse(
            runtime.synthesize_stream_sentences(payload.text, payload=payload, stream=payload.stream),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
