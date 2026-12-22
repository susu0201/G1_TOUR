"""Shared test path bootstrap & isolation fixtures (no hardcoded host /home/zzh paths)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterator

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = REPO_ROOT

SERVICE_PATHS = (
    REPO_ROOT / "ros2_ws/src/agibot_x2_hal",
    REPO_ROOT / "ros2_ws/src/tour_guide_fsm",
    REPO_ROOT / "ros2_ws/src/tour_guide_bringup",
    REPO_ROOT / "services",
    REPO_ROOT / "services/brain_server",
    REPO_ROOT / "services/web_console",
    REPO_ROOT / "data/knowledge_base",
    REPO_ROOT,
)


def bootstrap_sys_path() -> Path:
    """Ensure workspace packages are importable from any mount path or CI runner."""
    for p in SERVICE_PATHS:
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    return REPO_ROOT


bootstrap_sys_path()


@pytest.fixture(autouse=True)
def _isolate_global_console_and_brain_sync(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    if os.environ.get("RUN_E2E_LIVE") != "1":
        monkeypatch.setenv("AGIBOT_TEST_DISABLE_BRAIN_SYNC", "1")
    flask_mod = sys.modules.get("web_console.flask_app")
    orig_bridge = getattr(flask_mod, "bridge", None) if flask_mod is not None else None
    orig_allow_synth = (
        getattr(getattr(orig_bridge, "slam_monitor", None), "_allow_synthetic", None)
        if orig_bridge is not None
        else None
    )
    yield
    flask_mod_after = sys.modules.get("web_console.flask_app")
    if flask_mod_after is not None:
        restore = orig_bridge if orig_bridge is not None else getattr(flask_mod_after, "_DEFAULT_BRIDGE", None)
        if restore is not None:
            flask_mod_after.bridge = restore
            slam_mon = getattr(restore, "slam_monitor", None)
            if slam_mon is not None and hasattr(slam_mon, "set_synthetic_enabled"):
                target_synth = (
                    orig_allow_synth
                    if orig_allow_synth is not None
                    else (getattr(restore, "bridge_mode", "standalone") == "standalone")
                )
                slam_mon.set_synthetic_enabled(bool(target_synth))
