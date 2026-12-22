"""Heartbeat & Wi-Fi roaming link monitor for degradable LAN brain connectivity."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List


class BrainLinkState(str, Enum):
    ONLINE = "ONLINE"
    DEGRADED = "DEGRADED"
    OFFLINE_FALLBACK = "OFFLINE_FALLBACK"


@dataclass
class LinkSnapshot:
    state: BrainLinkState
    last_rtt_ms: float
    consecutive_failures: int
    consecutive_successes: int
    reconnect_wait_s: float
    degraded_reason: str


class BrainLinkMonitor:
    """Tracks heartbeat RTT/timeouts between onboard Orin and 4090 Brain Server."""

    def __init__(
        self,
        degraded_timeout_s: float = 2.5,
        offline_timeout_s: float = 5.0,
        healthy_recovery_count: int = 3,
        reconnect_backoff_s: List[float] | None = None,
    ) -> None:
        self.degraded_timeout_s = degraded_timeout_s
        self.offline_timeout_s = offline_timeout_s
        self.healthy_recovery_count = healthy_recovery_count
        self.reconnect_backoff_s = reconnect_backoff_s or [1.0, 2.0, 5.0]

        self.state: BrainLinkState = BrainLinkState.ONLINE
        self.last_heartbeat_ts: float = 0.0
        self.last_rtt_ms: float = 0.0
        self.consecutive_failures: int = 0
        self.consecutive_successes: int = 0
        self.degraded_reason: str = ""

    def record_heartbeat(self, now_ts: float, ok: bool, rtt_ms: float = 0.0, reason: str = "") -> BrainLinkState:
        if ok:
            self.last_heartbeat_ts = now_ts
            self.last_rtt_ms = rtt_ms
            self.consecutive_failures = 0
            self.consecutive_successes += 1
            if self.state == BrainLinkState.ONLINE:
                self.degraded_reason = ""
            elif self.consecutive_successes >= self.healthy_recovery_count:
                self.state = BrainLinkState.ONLINE
                self.degraded_reason = ""
        else:
            self.consecutive_successes = 0
            self.consecutive_failures += 1
            self.degraded_reason = reason or "heartbeat_failed"
            if self.consecutive_failures >= 3:
                self.state = BrainLinkState.OFFLINE_FALLBACK
            else:
                self.state = BrainLinkState.DEGRADED
        return self.state

    def check_timeout(self, now_ts: float) -> BrainLinkState:
        if self.last_heartbeat_ts <= 0.0:
            return self.state
        elapsed = max(0.0, now_ts - self.last_heartbeat_ts)
        if elapsed >= self.offline_timeout_s:
            self.state = BrainLinkState.OFFLINE_FALLBACK
            self.consecutive_successes = 0
            self.degraded_reason = f"heartbeat_timeout_{elapsed:.1f}s"
        elif elapsed >= self.degraded_timeout_s and self.state == BrainLinkState.ONLINE:
            self.state = BrainLinkState.DEGRADED
            self.consecutive_successes = 0
            self.degraded_reason = f"heartbeat_slow_{elapsed:.1f}s"
        return self.state

    def next_reconnect_delay_s(self) -> float:
        if self.consecutive_failures <= 0:
            return 0.0
        idx = min(self.consecutive_failures - 1, len(self.reconnect_backoff_s) - 1)
        return self.reconnect_backoff_s[idx]

    def snapshot(self) -> LinkSnapshot:
        return LinkSnapshot(
            state=self.state,
            last_rtt_ms=self.last_rtt_ms,
            consecutive_failures=self.consecutive_failures,
            consecutive_successes=self.consecutive_successes,
            reconnect_wait_s=self.next_reconnect_delay_s(),
            degraded_reason=self.degraded_reason,
        )
