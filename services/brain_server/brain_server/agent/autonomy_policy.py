"""Thread-safe autonomy policy state for the embodied ReAct agent."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional, Tuple

VALID_AUTONOMY_LEVELS: Tuple[str, ...] = (
    "L0_QA_ONLY",
    "L1_VISUAL_APPROACH",
    "L2_AUTONOMOUS_EXPLORE",
)
AUTONOMY_LEVEL_RANK: Dict[str, int] = {lvl: idx for idx, lvl in enumerate(VALID_AUTONOMY_LEVELS)}
DEFAULT_AUTONOMY_LEVEL: str = "L1_VISUAL_APPROACH"


class AutonomyPolicyState:
    """Thread-safe policy state governing robot autonomy level and nav confirmation."""

    def __init__(
        self,
        autonomy_level: str = DEFAULT_AUTONOMY_LEVEL,
        require_confirm_for_nav: bool = False,
        reason: str = "init",
    ) -> None:
        if autonomy_level not in VALID_AUTONOMY_LEVELS:
            raise ValueError(
                f"Invalid autonomy_level {autonomy_level!r}; expected one of {VALID_AUTONOMY_LEVELS}"
            )
        self._lock = threading.RLock()
        self._autonomy_level: str = autonomy_level
        self._require_confirm_for_nav: bool = bool(require_confirm_for_nav)
        self._updated_ts: float = time.time()
        self._last_reason: str = str(reason or "init")

    @property
    def autonomy_level(self) -> str:
        with self._lock:
            return self._autonomy_level

    @property
    def require_confirm_for_nav(self) -> bool:
        with self._lock:
            return self._require_confirm_for_nav

    def get_state(self) -> Dict[str, Any]:
        """Return a thread-safe snapshot of the current autonomy policy."""
        with self._lock:
            return {
                "autonomy_level": self._autonomy_level,
                "require_confirm_for_nav": self._require_confirm_for_nav,
                "updated_ts": self._updated_ts,
                "last_reason": self._last_reason,
            }

    def set_policy(
        self,
        autonomy_level: Optional[str] = None,
        require_confirm_for_nav: Optional[bool] = None,
        reason: str = "operator",
    ) -> Dict[str, Any]:
        """Update autonomy level and/or navigation confirmation flag."""
        if autonomy_level is not None and autonomy_level not in VALID_AUTONOMY_LEVELS:
            raise ValueError(
                f"Invalid autonomy_level {autonomy_level!r}; expected one of {VALID_AUTONOMY_LEVELS}"
            )
        with self._lock:
            if autonomy_level is not None:
                self._autonomy_level = autonomy_level
            if require_confirm_for_nav is not None:
                self._require_confirm_for_nav = bool(require_confirm_for_nav)
            self._updated_ts = time.time()
            self._last_reason = str(reason or "operator")
            return self.get_state()

    def downgrade_on_estop(self, reason: str = "estop") -> Dict[str, Any]:
        """Force autonomy down to L0_QA_ONLY when hardware e-stop engages."""
        with self._lock:
            self._autonomy_level = "L0_QA_ONLY"
            self._updated_ts = time.time()
            self._last_reason = str(reason or "estop")
            return self.get_state()
