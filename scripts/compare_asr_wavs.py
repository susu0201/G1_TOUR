#!/usr/bin/env python3
"""Compare local ASR engines on an explicit set of archived raw WAVs. Never calls the robot."""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import unicodedata
from pathlib import Path


def normalize(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", required=True, help="First archived clip ID (inclusive)")
    parser.add_argument("--last", required=True, help="Last archived clip ID (inclusive)")
    parser.add_argument("--count", type=int, default=36)
    parser.add_argument('--references', type=Path, help='JSON object: clip id -> independent human transcript')
    args = parser.parse_args()
    os.environ["ASR_DEBUG_DUMP"] = "0"
    import torch
    from brain_server.speech_service import SpeechRuntime

    ids = [p.stem for p in sorted(args.audio_dir.glob("*.json")) if args.first <= p.stem <= args.last]
    if len(ids) != args.count:
        parser.error(f"Expected {args.count} clips in the named range, found {len(ids)}")
    rows = []
    for clip in ids:
        meta = json.loads((args.audio_dir / f"{clip}.json").read_text(encoding="utf-8"))
        rows.append({"id": clip, "archived_text": meta.get("text", ""), "duration_ms": meta.get("duration_ms")})
    audio = [(args.audio_dir / f"{clip}_raw.wav").read_bytes() for clip in ids]
    refs = None
    if args.references:
        from rapidfuzz.distance import Levenshtein
        refs = json.loads(args.references.read_text(encoding='utf-8'))
        if not all(isinstance(refs.get(key), str) for key in ids):
            parser.error('Every clip requires an independent reference; use an empty string for silence')
    summary = {}
    for engine in ("sensevoice", "paraformer"):
        os.environ["ASR_ENGINE"] = engine
        rt = SpeechRuntime()
        rt._load_asr()
        if not rt.asr_ready or rt.asr_engine != engine:
            raise RuntimeError(f"Could not load {engine}: {rt.asr_error or rt.asr_fallback_reason}")
        rt.transcribe(audio[0])  # warm up CUDA independently for each engine
        times = []
        for row, wav in zip(rows, audio):
            result = rt.transcribe(wav)
            row[engine] = {k: result[k] for k in ("text", "asr_ms")}
            if result["asr_ms"]:
                times.append(result["asr_ms"])
        summary[engine] = {"nonempty": sum(bool(row[engine]["text"]) for row in rows),
                           "decoded": len(times), "latency_median_ms": statistics.median(times),
                           "latency_p95_ms": statistics.quantiles(times, n=20, method="inclusive")[-1]}
        if engine == "paraformer":
            summary[engine]["hotwords"] = rt.asr_hotwords.split()
        if refs is not None:
            pairs = [(normalize(refs[r['id']]), normalize(r[engine]['text'])) for r in rows]
            chars = sum(len(ref) for ref, _ in pairs)
            edits = sum(Levenshtein.distance(ref, hyp) for ref, hyp in pairs)
            summary[engine].update(cer=edits / chars if chars else None,
                                   missed=sum(bool(ref and not hyp) for ref, hyp in pairs),
                                   false_positive=sum(bool(hyp and not ref) for ref, hyp in pairs))
        del rt
        gc.collect()
        torch.cuda.empty_cache()
    summary["normalized_output_changes"] = sum(normalize(r["sensevoice"]["text"]) !=
                                                normalize(r["paraformer"]["text"]) for r in rows)
    args.output.write_text(json.dumps({"summary": summary, "clips": rows}, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
