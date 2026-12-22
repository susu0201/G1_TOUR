"""Interrupt gate supporting 1v1 free barge-in and noisy group anti-false-trigger mode."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List


class InterruptMode(str, Enum):
    ONE_ON_ONE_FREE = "one_on_one_free"
    GROUP_ANTI_FALSE_TRIGGER = "group_anti_false_trigger"


@dataclass
class InterruptCandidate:
    source: str = "mic"  # mic | web_console | wake_button
    doa_deg: float = 0.0
    distance_m: float = 1.0
    snr_db: float = 15.0
    wake_word_detected: bool = False
    transcript: str = ""


@dataclass
class InterruptDecision:
    accepted: bool
    reason: str
    mode: InterruptMode


class InterruptGate:
    """Filters background chatter during group tours while keeping instant 1v1 interruption."""

    def __init__(
        self,
        mode: InterruptMode = InterruptMode.GROUP_ANTI_FALSE_TRIGGER,
        wake_words: List[str] | None = None,
        max_frontal_angle_deg: float = 35.0,
        max_near_distance_m: float = 1.8,
        min_snr_db: float = 8.0,
    ) -> None:
        self.mode = mode
        self.wake_words = wake_words or ["灵犀", "小犀", "你好灵犀", "打扰一下"]
        self.max_frontal_angle_deg = max_frontal_angle_deg
        self.max_near_distance_m = max_near_distance_m
        self.min_snr_db = min_snr_db

    def set_mode(self, mode: InterruptMode | str) -> None:
        self.mode = InterruptMode(mode)

    def _contains_wake_word(self, transcript: str) -> bool:
        text = transcript.strip()
        return any(w in text for w in self.wake_words)

    def evaluate(self, candidate: InterruptCandidate, robot_speaking: bool = True) -> InterruptDecision:
        if candidate.source in {"web_console", "wake_button"}:
            return InterruptDecision(True, "operator_override", self.mode)

        if self.mode == InterruptMode.ONE_ON_ONE_FREE:
            if candidate.snr_db >= 3.0 and (candidate.transcript.strip() or candidate.wake_word_detected):
                return InterruptDecision(True, "one_on_one_speech_detected", self.mode)
            return InterruptDecision(False, "empty_or_low_snr_audio", self.mode)

        # Group anti-false-trigger mode while robot is actively explaining
        has_wake = candidate.wake_word_detected or self._contains_wake_word(candidate.transcript)
        if has_wake:
            return InterruptDecision(True, "wake_word_matched", self.mode)

        if not robot_speaking and candidate.snr_db >= self.min_snr_db and candidate.transcript.strip():
            return InterruptDecision(True, "qa_window_speech_accepted", self.mode)

        is_frontal = abs(candidate.doa_deg) <= self.max_frontal_angle_deg
        is_near = candidate.distance_m <= self.max_near_distance_m
        is_clean = candidate.snr_db >= self.min_snr_db
        if is_frontal and is_near and is_clean and candidate.transcript.strip():
            return InterruptDecision(True, "frontal_near_field_high_snr", self.mode)

        return InterruptDecision(False, "group_noise_filtered", self.mode)
