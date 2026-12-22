"""Safety and autonomy policy gate enforcing runtime tool permissions."""

from __future__ import annotations

import threading
from typing import Any, Dict, FrozenSet, Optional, Tuple

from .schemas import AutonomyLevel, McpToolSpec, parse_autonomy_level

READ_ONLY_TOOLS: FrozenSet[str] = frozenset(
    {
        "telemetry.get_state",
        "scene_graph.query",
        "vision.observe_and_locate",
        "safety.stop_all",
    }
)


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class SafetyPolicyGate:
    """Evaluates autonomy tiers and live hardware safety locks before tool execution."""

    def __init__(
        self,
        autonomy_level: AutonomyLevel | str = AutonomyLevel.L1_VISUAL_APPROACH,
        require_confirm_for_nav: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self.autonomy_level: AutonomyLevel = parse_autonomy_level(
            autonomy_level,
            default=AutonomyLevel.L1_VISUAL_APPROACH,
        )
        self.require_confirm_for_nav: bool = bool(require_confirm_for_nav)

    def check(
        self,
        spec: McpToolSpec,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str, str]:
        """Return (allowed, result_code, reason) for the given tool spec and telemetry."""
        if spec.name == "safety.stop_all":
            return True, "OK", "always_allowed"

        telem = telemetry or {}
        estop_active = bool(telem.get("estop")) or bool(telem.get("estop_active"))
        is_read_only = spec.name in READ_ONLY_TOOLS

        if estop_active and (not is_read_only or spec.requires_locomotion or spec.requires_gestures):
            return False, "SAFETY_BLOCKED", "estop_active"

        if spec.requires_locomotion:
            if telem.get("enable_locomotion") is False or telem.get("locomotion_enabled") is False:
                return False, "SAFETY_BLOCKED", "chassis_locked"
            if _safe_int(telem.get("alert_count", 0)) > 0:
                return False, "SAFETY_BLOCKED", "hardware_alerts_active"

        if spec.requires_gestures:
            if telem.get("enable_gestures") is False:
                return False, "SAFETY_BLOCKED", "gestures_locked"

        with self._lock:
            current_level = self.autonomy_level
            require_confirm = self.require_confirm_for_nav

        if not current_level.allows(spec.min_autonomy):
            return (
                False,
                "POLICY_DENIED",
                f"autonomy_level_insufficient:{current_level.value}<{spec.min_autonomy.value}",
            )

        if require_confirm and spec.name.startswith("nav.") and not bool(telem.get("nav_confirmed", False)):
            return False, "POLICY_DENIED", "nav_confirmation_required"

        return True, "OK", "allowed"

    def on_estop(self) -> None:
        """Clamp autonomy down to L0_QA_ONLY when E-STOP is engaged."""
        with self._lock:
            self.autonomy_level = AutonomyLevel.L0_QA_ONLY

    def set_autonomy_level(self, level: AutonomyLevel | str) -> AutonomyLevel:
        """Update the active autonomy tier."""
        parsed = parse_autonomy_level(level, default=self.autonomy_level)
        with self._lock:
            self.autonomy_level = parsed
            return self.autonomy_level

    def to_dict(self) -> Dict[str, Any]:
        """Serialize current policy gate configuration."""
        with self._lock:
            return {
                "autonomy_level": self.autonomy_level.value,
                "autonomy_rank": self.autonomy_level.rank(),
                "require_confirm_for_nav": self.require_confirm_for_nav,
            }
