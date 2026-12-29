"""Backend factory and runtime switcher for OmniBrainAdapter."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Awaitable, Callable, Dict, List, Optional

import yaml

from .action_catalog import PROJECT_ROOT
from .adapter_base import OmniBrainAdapter
from .adapters.cloud_openai import CloudOpenAiAdapter
from .adapters.local_omni import LocalOmniAdapter
from .adapters.offline_fallback import OfflineFallbackAdapter
from .adapters.prompt_builder import RELATIVE_TOOLS, explicit_motion  # noqa: F401
from .rag_engine import GroundedRAGEngine
from .schemas import BackendHealth, BrainRequest, BrainResponse, ToolCall, VisionFrame

_EMERGENCY_STOP_RE = re.compile(
    r"(?:急停|停下|停止移动|停止走路|别走了|停止运动|别动|不要动|\bstop\b)", re.I
)
_NAVIGATION_TOOLS = frozenset({"navigate_to_room", "approach_object", "return_to_standby"})


def _sanitize_tool_call_bounds(
    tool_calls: List[ToolCall],
    *,
    unbounded: bool = False,
) -> List[ToolCall]:
    """Validate and clamp LLM-emitted motion parameters while respecting LLM autonomy."""
    sanitized: List[ToolCall] = []
    max_fwd = 15.0 if unbounded else 1.0
    max_back = 5.0 if unbounded else 0.6
    max_lat = 5.0 if unbounded else 0.4
    # In-place rotation does not translate the robot; allow full [-360, +360] deg by default
    max_turn = 360.0
    for tc in tool_calls:
        args = dict(tc.arguments or {})
        if tc.name == "move_relative":
            try:
                dx = float(args.get("dx_m", 0.0) or 0.0)
                dy = float(args.get("dy_m", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if not (abs(dx) < 1e6 and abs(dy) < 1e6):
                continue
            dx = round(max(-max_back, min(max_fwd, dx)), 3)
            dy = round(max(-max_lat, min(max_lat, dy)), 3)
            if (dx * dx + dy * dy) ** 0.5 < 0.05:
                continue
            sanitized.append(ToolCall("move_relative", {"dx_m": dx, "dy_m": dy}))
        elif tc.name == "turn_body":
            try:
                ang = float(args.get("angle_deg", 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            if not (abs(ang) < 1e6):
                continue
            ang = round(max(-max_turn, min(max_turn, ang)), 1)
            if abs(ang) < 3.0:
                continue
            sanitized.append(ToolCall("turn_body", {"angle_deg": ang}))
        elif tc.name == "approach_object":
            sanitized.append(ToolCall(tc.name, args))
        else:
            sanitized.append(tc)
    return sanitized

DEFAULT_BACKENDS_CONFIG = PROJECT_ROOT / "config" / "brain_backends.yaml"


class BrainAdapterManager:
    """Manages hot-switching and automatic failover across OmniBrainAdapter backends."""

    def __init__(
        self,
        config_path: Path = DEFAULT_BACKENDS_CONFIG,
        rag_engine: GroundedRAGEngine | None = None,
    ) -> None:
        self.config_path = config_path
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        self.config: Dict[str, Any] = dict(raw or {})
        self.rag_engine = rag_engine or GroundedRAGEngine()

        backends_cfg = dict(self.config.get("backends") or {})
        self.adapters: Dict[str, OmniBrainAdapter] = {
            "local_omni": LocalOmniAdapter(dict(backends_cfg.get("local_omni") or {}), self.rag_engine),
            "cloud_api": CloudOpenAiAdapter(self.rag_engine),
            "offline_fallback": OfflineFallbackAdapter(dict(backends_cfg.get("offline_fallback") or {}), self.rag_engine),
        }
        self.active_backend: str = str(self.config.get("active_backend", "local_omni"))
        self.fallback_backend: str = str(self.config.get("fallback_backend", "offline_fallback"))

    def switch_backend(self, backend_name: str) -> str:
        if backend_name not in self.adapters:
            raise KeyError(f"Unknown backend '{backend_name}'. Available: {list(self.adapters.keys())}")
        self.active_backend = backend_name
        return self.active_backend

    def switch_local_profile(self, profile_name: str) -> str:
        local = self.adapters["local_omni"]
        if not isinstance(local, LocalOmniAdapter):
            raise RuntimeError("local_omni adapter unavailable")
        return local.switch_profile(profile_name)

    def get_active_adapter(self) -> OmniBrainAdapter:
        return self.adapters[self.active_backend]

    async def health(self) -> BackendHealth:
        return await self.get_active_adapter().health()

    async def interact(
        self,
        request: BrainRequest,
        frames: List[VisionFrame] | None = None,
        on_text_delta: Optional[Callable[[str], Awaitable[None]]] = None,
    ) -> BrainResponse:
        query = request.query_text or ''
        unbounded = bool((request.robot_telemetry or {}).get('unbounded_motion'))

        if _EMERGENCY_STOP_RE.search(query):
            return BrainResponse(
                '收到停止请求。',
                'motion_guard',
                True,
                1.0,
                0.0,
                tool_calls=[ToolCall('stop_motion', {})],
            )

        adapter = self.get_active_adapter()
        try:
            if on_text_delta is not None and isinstance(adapter, LocalOmniAdapter):
                resp = await adapter.interact(request, frames=frames, on_text_delta=on_text_delta)
            else:
                resp = await adapter.interact(request, frames=frames)
        except Exception as exc:
            fb = self.adapters[self.fallback_backend]
            resp = await fb.interact(request, frames=None)
            resp.metadata["failover_from"] = self.active_backend
            resp.metadata["failover_reason"] = str(exc)

        names = [tc.name for tc in resp.tool_calls]
        if 'stop_motion' in names:
            resp.tool_calls = [ToolCall('stop_motion', {})]
            resp.reply_text = '收到停止请求。'
        else:
            # Allow the LLM full autonomy over natural language tool selection,
            # enforcing numeric sanity bounds here while hardware HAL enforces physical safety.
            resp.tool_calls = _sanitize_tool_call_bounds(resp.tool_calls, unbounded=unbounded)
        return resp
