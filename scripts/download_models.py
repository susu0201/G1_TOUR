#!/usr/bin/env python3
"""Download and verify local model weights into the repository's models/ directory.

Uses curl -4 (with resume) against HF_ENDPOINT=https://hf-mirror.com for GGUF files
and ModelScope for SenseVoiceSmall, Paraformer, and CosyVoice2-0.5B (RTX 5090 D v2 24GB Route 1).
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from typing import List

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

DEFAULT_MODELS_DIR = Path(os.environ.get("MODELS_DIR", str(Path(__file__).resolve().parents[1] / "models")))


def _curl_download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "curl",
        "-4",
        "-L",
        "-C",
        "-",
        "--retry",
        "5",
        "--retry-delay",
        "3",
        "--connect-timeout",
        "15",
        "-o",
        str(dest),
        url,
    ]
    subprocess.run(cmd, check=True)


def download_vad_models(models_dir: Path) -> None:
    """Download lightweight Silero-VAD v5 ONNX (for Orin onboard) and FunASR FSMN-VAD (for workstation ASR)."""
    silero_dir = models_dir / "silero_vad"
    silero_dir.mkdir(parents=True, exist_ok=True)
    silero_onnx = silero_dir / "silero_vad.onnx"
    if not (silero_onnx.exists() and silero_onnx.stat().st_size > 500_000):
        urls = [
            "https://hf-mirror.com/onnx-community/silero-vad/resolve/main/onnx/model.onnx",
            "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx",
        ]
        last_err: Exception | None = None
        for url in urls:
            try:
                print(f"[VAD] Downloading Silero-VAD ONNX {url} -> {silero_onnx}")
                _curl_download(url, silero_onnx)
                if silero_onnx.exists() and silero_onnx.stat().st_size > 500_000:
                    last_err = None
                    break
            except Exception as exc:
                last_err = exc
        if last_err is not None and not (silero_onnx.exists() and silero_onnx.stat().st_size > 500_000):
            print(f"[VAD] WARN: Silero-VAD ONNX download failed ({last_err}); continuing")

    fsmn_dir = models_dir / "fsmn_vad"
    fsmn_dir.mkdir(parents=True, exist_ok=True)
    if not any(fsmn_dir.rglob("model.pt")):
        try:
            from modelscope import snapshot_download  # type: ignore

            print(f"[VAD] Downloading iic/speech_fsmn_vad_zh-cn-16k-common-pytorch -> {fsmn_dir}")
            snapshot_download("iic/speech_fsmn_vad_zh-cn-16k-common-pytorch", local_dir=str(fsmn_dir))
        except Exception as exc:
            print(f"[VAD] WARN: FSMN-VAD download failed ({exc}); continuing")


def download_route1(models_dir: Path, include_ptq: bool = False) -> None:
    from huggingface_hub import HfApi  # type: ignore
    from modelscope import snapshot_download  # type: ignore

    bonsai_dir = models_dir / "bonsai_27b"
    bonsai_dir.mkdir(parents=True, exist_ok=True)

    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
    api = HfApi(endpoint=endpoint)
    repo_id = "prism-ml/Ternary-Bonsai-2.5-27B-GGUF"
    files = api.list_repo_files(repo_id=repo_id)

    targets: List[str] = [
        f
        for f in files
        if f in {"Ternary-Bonsai-2.5-27B-Q2_0.gguf", "Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf"}
    ]
    if include_ptq and "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf" in files:
        targets.append("Ternary-Bonsai-2.5-27B-PTQ1_0.gguf")

    if len(targets) < 2:
        raise RuntimeError(f"Expected Bonsai Q2_0 + mmproj files not found in {repo_id}: {files}")

    for fname in targets:
        dest = bonsai_dir / fname
        url = f"{endpoint}/{repo_id}/resolve/main/{fname}"
        print(f"[Route 1] Downloading {url} -> {dest}")
        _curl_download(url, dest)

    sv_dir = models_dir / "sensevoice"
    sv_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Route 1] Downloading iic/SenseVoiceSmall -> {sv_dir}")
    snapshot_download("iic/SenseVoiceSmall", local_dir=str(sv_dir))

    pf_dir = models_dir / "paraformer_contextual"
    pf_id = "iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404"
    print(f"[Route 1] Downloading {pf_id} -> {pf_dir}")
    snapshot_download(pf_id, local_dir=str(pf_dir))

    cv_dir = models_dir / "cosyvoice2"
    cv_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Route 1] Downloading iic/CosyVoice2-0.5B -> {cv_dir}")
    snapshot_download("iic/CosyVoice2-0.5B", local_dir=str(cv_dir))

    download_vad_models(models_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download local multimodal weights into persistent models/ dir")
    parser.add_argument("--route", choices=["route1", "vad"], default="route1")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--include-ptq", action="store_true")
    args = parser.parse_args()

    args.models_dir.mkdir(parents=True, exist_ok=True)
    if args.route == "route1":
        download_route1(args.models_dir, include_ptq=args.include_ptq)
    elif args.route == "vad":
        download_vad_models(args.models_dir)
    print("Model download completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
