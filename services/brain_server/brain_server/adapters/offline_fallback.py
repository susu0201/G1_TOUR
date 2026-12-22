"""Zero-network deterministic offline fallback adapter."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List

import yaml

from ..action_catalog import PROJECT_ROOT
from ..adapter_base import OmniBrainAdapter
from ..rag_engine import GroundedRAGEngine
from ..schemas import BackendHealth, BrainRequest, BrainResponse, VisionFrame
from .local_omni import _is_status_query, summarize_robot_telemetry_speech

DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "audio_cache" / "manifest.yaml"


class OfflineFallbackAdapter(OmniBrainAdapter):
    """Serves pre-cached audio manifests and local RAG chunks with zero external dependencies."""

    backend_name = "offline_fallback"

    def __init__(self, config: Dict[str, Any], rag_engine: GroundedRAGEngine) -> None:
        self.config = config
        self.rag_engine = rag_engine
        manifest_rel = str(config.get("audio_manifest", str(DEFAULT_MANIFEST_PATH)))
        manifest_path = Path(manifest_rel)
        if not manifest_path.is_absolute():
            manifest_path = PROJECT_ROOT / manifest_path
        self.manifest: Dict[str, Dict[str, str]] = {}
        if manifest_path.exists():
            raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
            self.manifest = dict(raw.get("items") or {})

    async def health(self) -> BackendHealth:
        return BackendHealth(
            backend_name=self.backend_name,
            healthy=True,
            mode="deterministic_offline",
            detail=f"cached_audio_items={len(self.manifest)}",
            active_profile="offline_cache",
            ttft_target_ms=50.0,
        )

    async def interact(self, request: BrainRequest, frames: List[VisionFrame] | None = None) -> BrainResponse:
        t0 = time.perf_counter()
        audio_id = ""
        if request.poi_id and self.rag_engine.scene_graph:
            dev = self.rag_engine.scene_graph.devices.get(request.poi_id)
            if dev and dev.offline_audio_id in self.manifest:
                audio_id = dev.offline_audio_id
        elif request.room_id and self.rag_engine.scene_graph:
            dev = self.rag_engine.scene_graph.get_primary_device(request.room_id)
            if dev and dev.offline_audio_id in self.manifest:
                audio_id = dev.offline_audio_id

        if audio_id:
            text = self.manifest[audio_id]["text"]
            grounded = True
            confidence = 1.0
            citations = [f"audio_manifest:{audio_id}"]
        elif getattr(request, "robot_telemetry", None) and _is_status_query(request.query_text):
            text = summarize_robot_telemetry_speech(request.robot_telemetry)
            grounded = True
            confidence = 0.95
            citations = ["telemetry:live"]
        else:
            rag_res = self.rag_engine.build_grounded_answer(
                query=request.query_text,
                room_id=request.room_id,
                poi_id=request.poi_id,
                audience_level=request.audience_level,
            )
            text = str(rag_res["answer"])
            grounded = bool(rag_res["grounded"])
            confidence = float(rag_res["confidence"])
            citations = list(rag_res.get("citations") or [])

        return BrainResponse(
            reply_text=text,
            backend_name=self.backend_name,
            grounded=grounded,
            confidence=confidence,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            citations=citations,
            offline_audio_id=audio_id,
            metadata={"offline": True},
        )
