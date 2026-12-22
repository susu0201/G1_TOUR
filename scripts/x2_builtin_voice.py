#!/usr/bin/env python3
"""CLI helper to inspect or toggle AgiBot X2 Ultra built-in voice (normal <-> only_voice) via soc2 em-server."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HAL_SRC = ROOT / "ros2_ws" / "src" / "agibot_x2_hal"
if str(HAL_SRC) not in sys.path:
    sys.path.insert(0, str(HAL_SRC))

from agibot_x2_hal.agent_voice_ctl import read_builtin_voice_status, set_builtin_voice  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage AgiBot X2 built-in voice interaction (soc2 agent)")
    parser.add_argument("action", choices=["status", "on", "off"], help="Inspect or switch built-in voice mode")
    parser.add_argument("--force", action="store_true", help="Force reload agent even if already in target mode")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args(argv)

    if args.action == "status":
        res = read_builtin_voice_status()
        ok = bool(res.get("supported") and res.get("agent_reachable", True))
    else:
        res = set_builtin_voice(enabled=(args.action == "on"), force_reload=args.force)
        ok = bool(res.get("success"))

    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        state_str = "ON (normal · 原厂助手)" if res.get("enabled") else "OFF (only_voice · 导览独占)"
        msg = res.get("message") or ""
        print(
            f"[builtin-voice] {state_str} | cfg={res.get('configured_mode')} "
            f"| runtime={res.get('effective_mode')} (run_mode={res.get('omnis_run_mode')}) "
            f"| soc2_agent={res.get('agent_status')}"
            + (f" | {msg}" if msg else "")
        )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
