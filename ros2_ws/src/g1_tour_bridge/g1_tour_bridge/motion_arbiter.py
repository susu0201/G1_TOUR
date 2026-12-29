"""Single-owner MotionArbiter for Unitree G1 tour_bridge_node.

Guarantees that at most ONE motion source owns /cmd_vel at any instant:
  IDLE | NAV_PREALIGN | NAV_FOLLOW | NAV_FINAL_ALIGN | MICRO_TURN | MICRO_MOVE | TELEOP

Eliminates multi-thread race conditions when retargeting, pausing, cancelling,
e-stopping, or switching between Nav2 goals, Stage-0/Stage-2 closed-loop turns,
short relative moves, and teleop.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Optional

NAV_KINDS = frozenset({"NAV_PREALIGN", "NAV_FOLLOW", "NAV_FINAL_ALIGN", "CORRIDOR_YIELD"})
MICRO_KINDS = frozenset({"NAV_PREALIGN", "NAV_FINAL_ALIGN", "MICRO_TURN", "MICRO_MOVE"})


@dataclass
class MotionToken:
    """Exclusive ownership handle returned by MotionArbiter.claim()."""

    motion_id: int
    kind: str
    label: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event)

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()


class MotionArbiter:
    """Thread-safe exclusive motion slot with monotonic generation tokens."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq: int = 0
        self._current: Optional[MotionToken] = None
        self._last_cancel_reason: str = ""

    def claim(self, kind: str, label: str = "") -> MotionToken:
        """Atomically preempt any active motion and grant ownership to a new token."""
        with self._lock:
            prev = self._current
            if prev is not None:
                prev.cancel_event.set()
            self._seq += 1
            tok = MotionToken(motion_id=self._seq, kind=str(kind), label=str(label))
            self._current = tok
            return tok

    def transition(self, token: Optional[MotionToken], new_kind: str) -> bool:
        """Transition kind only if `token` is still the active, uncancelled owner."""
        if token is None:
            return False
        with self._lock:
            if self._current is not token or token.cancel_event.is_set():
                return False
            token.kind = str(new_kind)
            return True

    def is_active(self, token: Optional[MotionToken]) -> bool:
        """Return True iff `token` currently owns motion and has not been cancelled."""
        if token is None:
            return False
        with self._lock:
            return self._current is token and not token.cancel_event.is_set()

    def release(self, token: Optional[MotionToken]) -> bool:
        """Release ownership if and only if `token` is still current.

        Returns True iff this caller owned the slot (and therefore is allowed to
        publish stop zero-velocity or transition external state to IDLE).
        """
        if token is None:
            return False
        with self._lock:
            if self._current is token:
                self._current = None
                return True
            return False

    def cancel_current(self, reason: str = "cancelled") -> Optional[MotionToken]:
        """Cancel and clear the active token (if any), returning the preempted token."""
        with self._lock:
            prev = self._current
            self._seq += 1
            self._last_cancel_reason = str(reason or "cancelled")
            if prev is not None:
                prev.cancel_event.set()
                self._current = None
            return prev

    def current_token(self) -> Optional[MotionToken]:
        with self._lock:
            return self._current

    def current_id(self) -> int:
        with self._lock:
            return self._current.motion_id if self._current is not None else 0

    def current_kind(self) -> str:
        with self._lock:
            return self._current.kind if self._current is not None else "IDLE"

    def is_any_active(self) -> bool:
        with self._lock:
            return self._current is not None

    def is_nav_active(self) -> bool:
        with self._lock:
            return self._current is not None and self._current.kind in NAV_KINDS

    def is_micro_active(self) -> bool:
        with self._lock:
            return self._current is not None and self._current.kind in MICRO_KINDS

    def is_teleop_active(self) -> bool:
        with self._lock:
            return self._current is not None and self._current.kind == "TELEOP"
