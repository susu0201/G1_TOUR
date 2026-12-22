"""Optional remote Vision-Language Navigation (NaVILA/Uni-NaVid style) local skill plugin.

Disabled by default (requires `VLA_NAV_URL` to be explicitly set) so 4090 local VRAM
stays strictly reserved for Qwen + YOLOE + MobileCLIP2 + Whisper. Every step maps
onto the safety-gated `adapter.move_relative` / `adapter.turn_body` / `adapter.stop_all`
primitives and aborts immediately on `SAFETY_BLOCKED`, `POLICY_DENIED`, or cancellation.
"""

from __future__ import annotations

import json
import os
import threading
import urllib.request
from typing import Any, Dict, List, Optional

from ..schemas import AutonomyLevel, McpToolResult, McpToolSpec

VLA_LOCAL_NAV_TOOL_SPEC = McpToolSpec(
    name="skill.vla_local_navigate",
    description=(
        "Execute bounded local visual-language navigation steps via an external NaVILA/Uni-NaVid "
        "inference service (disabled unless VLA_NAV_URL is configured)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "instruction": {"type": "string", "description": "Natural language target/path instruction."},
            "max_steps": {"type": "integer", "minimum": 1, "maximum": 16, "default": 6},
        },
        "required": ["instruction"],
        "additionalProperties": False,
    },
    min_autonomy=AutonomyLevel.L1_VISUAL_APPROACH,
    requires_locomotion=True,
)


def _post_step_json(url: str, payload: Dict[str, Any], timeout_s: float) -> Dict[str, Any]:
    req = urllib.request.Request(
        url=url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=max(0.5, float(timeout_s))) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw) if raw.strip() else {}
        return data if isinstance(data, dict) else {}


class VlaLocalNavPlugin:
    """Bounded discrete-action VLA local navigation skill plugin."""

    def __init__(
        self,
        endpoint_url: Optional[str] = None,
        *,
        max_steps: int = 8,
        step_forward_m: float = 0.35,
        turn_step_deg: float = 20.0,
        timeout_s: float = 4.0,
    ) -> None:
        raw_url = endpoint_url if endpoint_url is not None else os.getenv("VLA_NAV_URL", "")
        self.endpoint_url: str = str(raw_url or "").strip().rstrip("/")
        self.max_steps: int = max(1, int(max_steps))
        self.step_forward_m: float = max(0.05, min(0.60, float(step_forward_m)))
        self.turn_step_deg: float = max(5.0, min(60.0, float(turn_step_deg)))
        self.timeout_s: float = max(0.5, float(timeout_s))

    @property
    def enabled(self) -> bool:
        return bool(self.endpoint_url)

    def run(
        self,
        adapter: Any,
        instruction: str,
        *,
        max_steps: Optional[int] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
        """Run up to `max_steps` closed-loop VLA step queries through `adapter`."""
        instr = str(instruction or "").strip()
        if not instr:
            return McpToolResult(ok=False, code="ERROR", data={}, human_summary="instruction must not be empty.")
        if not self.enabled:
            return McpToolResult(
                ok=False,
                code="NOT_FOUND",
                data={"plugin": "vla_local_nav", "enabled": False},
                human_summary="VLA local navigation plugin is disabled (VLA_NAV_URL is not configured).",
            )

        budget = max(1, min(self.max_steps, int(max_steps) if max_steps is not None else self.max_steps))
        trace: List[Dict[str, Any]] = []
        step_url = f"{self.endpoint_url}/v1/step"

        for step_idx in range(1, budget + 1):
            if cancel_event is not None and cancel_event.is_set():
                return McpToolResult(
                    ok=False,
                    code="CANCELLED",
                    data={"instruction": instr, "steps": trace},
                    human_summary=f"VLA local navigation cancelled at step {step_idx}.",
                )

            obs_res = adapter.observe_and_locate(query=instr, conf_thresh=0.15)
            obs_data = dict(obs_res.data or {}) if obs_res is not None else {}

            try:
                pred = _post_step_json(
                    step_url,
                    {
                        "instruction": instr,
                        "step": step_idx,
                        "observation": obs_data,
                    },
                    timeout_s=self.timeout_s,
                )
            except Exception as exc:
                return McpToolResult(
                    ok=False,
                    code="TIMEOUT" if "timed out" in str(exc).lower() else "ERROR",
                    data={"instruction": instr, "steps": trace, "error": str(exc)},
                    human_summary=f"VLA step request failed at step {step_idx}: {exc}",
                )

            action = str(pred.get("action") or "stop").strip().lower()
            step_record: Dict[str, Any] = {"step": step_idx, "action": action, "prediction": pred}

            if action == "stop":
                adapter.stop_all(reason="vla_goal_reached")
                trace.append({**step_record, "ok": True})
                return McpToolResult(
                    ok=True,
                    code="OK",
                    data={"instruction": instr, "stopped_by": "vla_stop", "steps": trace},
                    human_summary=f"VLA local navigation completed in {step_idx} step(s).",
                )

            if action == "forward":
                dist = max(0.05, min(0.60, float(pred.get("distance_m", self.step_forward_m))))
                act_res = adapter.move_relative(dx_m=dist, dy_m=0.0, cancel_event=cancel_event)
            elif action in ("turn_left", "left"):
                ang = abs(float(pred.get("angle_deg", self.turn_step_deg)))
                act_res = adapter.turn_body(angle_deg=ang, cancel_event=cancel_event)
            elif action in ("turn_right", "right"):
                ang = -abs(float(pred.get("angle_deg", self.turn_step_deg)))
                act_res = adapter.turn_body(angle_deg=ang, cancel_event=cancel_event)
            else:
                adapter.stop_all(reason=f"unknown_vla_action:{action}")
                trace.append({**step_record, "ok": False, "error": "unknown_action"})
                return McpToolResult(
                    ok=False,
                    code="ERROR",
                    data={"instruction": instr, "steps": trace},
                    human_summary=f"Unsupported VLA action: '{action}'.",
                )

            step_record["ok"] = bool(act_res.ok)
            step_record["code"] = str(act_res.code)
            trace.append(step_record)
            if not act_res.ok:
                return McpToolResult(
                    ok=False,
                    code=str(act_res.code),
                    data={"instruction": instr, "steps": trace, "blocked_at_step": step_idx},
                    human_summary=f"VLA step {step_idx} ({action}) halted ({act_res.code}): {act_res.human_summary}",
                )

        adapter.stop_all(reason="vla_step_budget_exhausted")
        return McpToolResult(
            ok=True,
            code="OK",
            data={"instruction": instr, "stopped_by": "max_steps", "steps": trace},
            human_summary=f"VLA local navigation executed {len(trace)} bounded step(s).",
        )
