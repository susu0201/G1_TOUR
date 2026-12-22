"""Structured [EMOTION:...][GESTURE:...] protocol parser & streaming chunk filter."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

from .action_catalog import EMOTION_ALIASES, GESTURE_ALIASES

ACTION_TAG_RE = re.compile(r"\[\s*(EMOTION|GESTURE)\s*[:：]\s*([^\]]*?)\s*\]", re.IGNORECASE)
_TAG_START_PREFIX_RE = re.compile(r"^(?:E(?:M(?:O(?:T(?:I(?:O(?:N)?)?)?)?)?)?|G(?:E(?:S(?:T(?:U(?:R(?:E)?)?)?)?)?)?)$", re.IGNORECASE)


def extract_action_tags(text: str) -> Tuple[str, Dict[str, str]]:
    """Strip all [EMOTION:...] / [GESTURE:...] tags and return (clean_text, validated_cue)."""
    raw = str(text or "")
    cue: Dict[str, str] = {}

    def _collect(match: re.Match[str]) -> str:
        kind = match.group(1).upper()
        val = re.sub(r"\s+", "_", match.group(2).strip().lower())
        if kind == "EMOTION" and val in EMOTION_ALIASES:
            cue["expression_id"] = EMOTION_ALIASES[val]
        elif kind == "GESTURE" and val in GESTURE_ALIASES:
            cue["gesture_id"] = GESTURE_ALIASES[val]
        return ""

    cleaned = ACTION_TAG_RE.sub(_collect, raw)
    # Collapse leading whitespace/punctuation gap left right after stripped tags
    cleaned = re.sub(r"^[ \t]+", "", cleaned).strip()
    return cleaned, cue


def strip_action_tags(text: str) -> str:
    """Remove all [EMOTION:...] / [GESTURE:...] tags cleanly from text."""
    cleaned, _ = extract_action_tags(text)
    return cleaned


class StreamingActionTagFilter:
    """Incremental chunk filter that strips partial/complete [EMOTION:...]/[GESTURE:...] tags."""

    def __init__(self) -> None:
        self._buf: str = ""

    def push(self, delta: str) -> Tuple[str, List[Dict[str, str]]]:
        if not delta:
            return "", []
        self._buf += delta
        out_parts: List[str] = []
        cues: List[Dict[str, str]] = []

        while self._buf:
            idx = self._buf.find("[")
            if idx == -1:
                out_parts.append(self._buf)
                self._buf = ""
                break

            if idx > 0:
                out_parts.append(self._buf[:idx])
                self._buf = self._buf[idx:]

            # self._buf starts with '['
            close_idx = self._buf.find("]")
            if close_idx != -1:
                candidate = self._buf[: close_idx + 1]
                m = ACTION_TAG_RE.fullmatch(candidate)
                if m is not None:
                    self._buf = self._buf[close_idx + 1 :]
                    _, cue = extract_action_tags(candidate)
                    if cue:
                        cues.append(cue)
                    # Trim single space immediately following a tag
                    self._buf = self._buf.lstrip(" \t")
                else:
                    inner_open = candidate.find("[", 1)
                    if inner_open != -1:
                        out_parts.append(candidate[:inner_open])
                        self._buf = self._buf[inner_open:]
                    else:
                        out_parts.append(candidate)
                        self._buf = self._buf[close_idx + 1 :]
                continue

            # No closing ']' yet: check if prefix inside '[' can still match EMOTION/GESTURE
            inner = self._buf[1:]
            if len(inner) > 48:
                out_parts.append(self._buf[0])
                self._buf = self._buf[1:]
                continue

            stripped_left = inner.lstrip()
            if not stripped_left:
                # Wait for next char after '['
                break
            m_colon = re.match(r"^([A-Za-z]+)\s*[:：]", stripped_left)
            if m_colon:
                kw = m_colon.group(1).upper()
                if kw in ("EMOTION", "GESTURE"):
                    # Keep buffering until ']' arrives
                    break
                # Different bracket expression (e.g. [1806: ...]) -> flush '[' immediately
                out_parts.append(self._buf[0])
                self._buf = self._buf[1:]
                continue

            if _TAG_START_PREFIX_RE.fullmatch(stripped_left):
                # Partial prefix of EMOTION or GESTURE -> wait for more tokens
                break

            # Cannot possibly be [EMOTION:...] or [GESTURE:...] -> release immediately
            out_parts.append(self._buf[0])
            self._buf = self._buf[1:]

        return "".join(out_parts), cues

    def flush(self) -> Tuple[str, List[Dict[str, str]]]:
        rem = self._buf
        self._buf = ""
        if not rem:
            return "", []
        clean, cue = extract_action_tags(rem)
        return clean, ([cue] if cue else [])
