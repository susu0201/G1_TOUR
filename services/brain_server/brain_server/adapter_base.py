"""Abstract OmniBrainAdapter contract and confidentiality privacy filter."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from .schemas import BackendHealth, BrainRequest, BrainResponse, VisionFrame


class OmniBrainAdapter(ABC):
    """Unified interface for local_omni (4090), cloud_realtime, and offline_fallback."""

    backend_name: str = "base"

    @abstractmethod
    async def health(self) -> BackendHealth:
        """Return health & target latency status for heartbeat monitoring."""

    @abstractmethod
    async def interact(self, request: BrainRequest, frames: List[VisionFrame] | None = None) -> BrainResponse:
        """Handle multimodal user query and emit grounded speech + optional function tool calls."""
