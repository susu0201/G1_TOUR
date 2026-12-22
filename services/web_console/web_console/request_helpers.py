"""Shared request parsing and validation helpers for Web Console FastAPI and Flask entrypoints."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple


def parse_bool_flag(
    value: Any,
    default: Optional[bool] = None,
    *,
    strict: bool = False,
    field_name: str = "boolean",
) -> Optional[bool]:
    """Parse boolean flags safely from JSON booleans, ints, or string literals."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if value == 1:
            return True
        if value == 0:
            return False
        if strict:
            raise ValueError(f"invalid {field_name} value: {value!r}")
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if not norm:
            return default
        if norm in {"true", "1", "yes", "y", "on"}:
            return True
        if norm in {"false", "0", "no", "n", "off"}:
            return False
        if strict:
            raise ValueError(f"invalid {field_name} value: {value!r}")
        return default
    if strict:
        raise ValueError(f"invalid {field_name} type: {type(value).__name__}")
    return bool(value)


def parse_float_field(
    value: Any,
    default: Optional[float] = None,
    *,
    field_name: str = "value",
) -> Optional[float]:
    """Parse a finite float field, returning default for None/blank strings."""
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"invalid {field_name} float: {value!r}")
    if isinstance(value, str) and not value.strip():
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {field_name} float: {value!r}") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"non-finite {field_name} float: {value!r}")
    return parsed


def parse_int_field(
    value: Any,
    default: int = 0,
    *,
    field_name: str = "value",
) -> int:
    """Parse an integer field with fallback default."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    if isinstance(value, bool):
        raise ValueError(f"invalid {field_name} integer: {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def parse_locate_payload(payload: Dict[str, Any]) -> Tuple[str, float, str, str]:
    """Validate and normalize /api/vision/locate fields across FastAPI and Flask."""
    object_name = str(payload.get("object_name") or payload.get("query") or "").strip()
    if not object_name:
        raise ValueError("object_name must not be empty")
    conf_thresh = parse_float_field(payload.get("conf_thresh"), default=0.25, field_name="conf_thresh")
    if conf_thresh is None:
        conf_thresh = 0.25
    image_b64 = str(payload.get("image_b64") or "")
    prompt_en = str(payload.get("prompt_en") or "").strip()
    return object_name, conf_thresh, image_b64, prompt_en


def parse_pose_payload(payload: Dict[str, Any]) -> Tuple[float, float, float, str]:
    """Validate free-pose navigation target (x, y, yaw, label)."""
    if "x" not in payload or "y" not in payload:
        raise ValueError("pose requires numeric 'x' and 'y'")
    x = parse_float_field(payload.get("x"), default=None, field_name="x")
    y = parse_float_field(payload.get("y"), default=None, field_name="y")
    if x is None or y is None:
        raise ValueError("pose requires numeric 'x' and 'y'")
    if abs(x) > 200.0 or abs(y) > 200.0:
        raise ValueError("pose x/y out of +/-200m bounds")
    yaw = parse_float_field(payload.get("yaw"), default=0.0, field_name="yaw")
    yaw_val = 0.0 if yaw is None else math.atan2(math.sin(yaw), math.cos(yaw))
    label = str(payload.get("label") or "").strip()[:64]
    return x, y, round(yaw_val, 4), label


def parse_teleop_payload(payload: Dict[str, Any]) -> Tuple[float, float, float, float]:
    """Validate bounded teleop velocity command (vx, vy, wz, timeout_s)."""
    vx = parse_float_field(payload.get("vx", 0.0), default=0.0, field_name="vx")
    vy = parse_float_field(payload.get("vy", 0.0), default=0.0, field_name="vy")
    wz = parse_float_field(payload.get("wz", 0.0), default=0.0, field_name="wz")
    tout = parse_float_field(payload.get("timeout_s", 0.4), default=0.4, field_name="timeout_s")
    return (
        0.0 if vx is None else vx,
        0.0 if vy is None else vy,
        0.0 if wz is None else wz,
        0.4 if tout is None else tout,
    )
