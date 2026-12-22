"""Phase 1A regression tests: MiniCPM cleanup, HTTP decoding, lexicon, unified map metadata, SceneManager, and slimming limits."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
from unittest import mock
import zlib

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT,
    ROOT / "ros2_ws/src/agibot_x2_hal",
    ROOT / "ros2_ws/src/tour_guide_bringup",
    ROOT / "ros2_ws/src/tour_guide_fsm",
    ROOT / "services",
    ROOT / "services/web_console",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _write_png_gray(path: Path, width: int, height: int, val: int = 254) -> None:
    rows = b"".join(bytes([0] + [val] * width) for _ in range(height))
    comp = zlib.compress(rows)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", comp) + _chunk(b"IEND", b""))


def test_bridge_agent_decode_raw_json_obj_handles_dict_bytes_and_str() -> None:
    from web_console import bridge_agent_mixin as bam

    assert bam._decode_raw_json_obj({"ok": True, "items": [1]}) == {"ok": True, "items": [1]}
    assert bam._decode_raw_json_obj(b'{"a": 2}') == {"a": 2}
    assert bam._decode_raw_json_obj('{"b": "ok"}') == {"b": "ok"}
    assert bam._decode_raw_json_obj(b"not json") is None
    assert bam._decode_raw_json_obj(None) is None

    class _DummyBridge(bam.AgentBridgeMixin):
        brain_server_url = "http://127.0.0.1:8100"

    bridge = _DummyBridge()
    with mock.patch.object(bam, "_default_http_get_raw", return_value=(200, {"autonomy_level": "L1", "tasks": [{"id": "t1"}], "tools": [{"name": "x"}]})):
        assert bridge.get_agent_policy()["autonomy_level"] == "L1"
        assert bridge.get_recent_agent_tasks()["tasks"] == [{"id": "t1"}]
        assert bridge.get_agent_tools()["tools"] == [{"name": "x"}]


def test_unified_vision_lexicon_live_prompts_and_conf_thresh() -> None:
    from scene_graph_3d._lexicon import get_default_live_yolo_prompts, get_default_yolo_conf_thresh

    lex = json.loads((ROOT / "config/object_lexicon.json").read_text(encoding="utf-8"))
    prompts = get_default_live_yolo_prompts()
    conf = get_default_yolo_conf_thresh()
    assert prompts == lex["default_live_prompts"]
    assert len(prompts) >= 8
    assert conf == pytest.approx(float(lex["default_yolo_conf_thresh"]))
    assert 0.1 <= conf <= 0.9


def test_unified_map_metadata_roundtrip_validation_and_readonly_field_load(tmp_path: Path) -> None:
    from tour_guide_bringup.map_metadata import (
        load_map_metadata,
        pixel_to_world,
        validate_map_dir,
        world_to_pixel,
    )

    mdir = tmp_path / "syn_map"
    mdir.mkdir()
    _write_png_gray(mdir / "map.png", 40, 30, val=254)
    (mdir / "map.yaml").write_text(
        "image: map.png\nresolution: 0.10\norigin: [-2.0, -1.5, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n",
        encoding="utf-8",
    )
    ok, reason, meta = validate_map_dir(mdir)
    assert ok and reason == "ok" and meta is not None
    assert meta.width == 40 and meta.height == 30
    assert meta.resolution == pytest.approx(0.10)
    assert meta.origin[:2] == pytest.approx([-2.0, -1.5])
    assert meta.map_revision.startswith("rev_")

    # Check Y-axis flip & world<->pixel round-trip (px, py=height-1 is origin)
    px, py = world_to_pixel(-2.0, -1.5, meta)
    assert px == pytest.approx(0.0, abs=1e-6)
    assert py == pytest.approx(29.0, abs=1e-6)
    wx, wy = pixel_to_world(12.5, 7.25, meta)
    rx, ry = world_to_pixel(wx, wy, meta)
    assert (rx, ry) == pytest.approx((12.5, 7.25), abs=1e-5)

    # Corrupt dir rejected cleanly
    bad = tmp_path / "empty_map"
    bad.mkdir()
    bad_ok, bad_reason, _ = validate_map_dir(bad)
    assert not bad_ok and bad_reason == "missing_grid_and_cloud"

    # Read-only validation against production field map (must not write anything)
    field_map = ROOT / "config/scenes/floor_18f/maps/18F_edit"
    if field_map.is_dir():
        f_ok, f_reason, f_meta = validate_map_dir(field_map)
        assert f_ok and f_reason == "ok" and f_meta is not None
        assert f_meta.map_name == "18F_edit"
        assert f_meta.resolution > 0.0


def test_scene_manager_respects_project_root_and_counts_subdir_maps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tour_guide_fsm.scene_manager import SceneManager

    cfg = tmp_path / "config"
    maps = cfg / "scenes/floor_test/maps"
    (maps / "map_sub").mkdir(parents=True)
    _write_png_gray(maps / "map_sub/map.png", 16, 16)
    (maps / "map_sub/meta.json").write_text(json.dumps({"name": "map_sub", "resolution": 0.1, "origin": [0.0, 0.0, 0.0]}), encoding="utf-8")
    (cfg / "scenes/floor_test/scene.yaml").write_text(
        "scene_id: floor_test\nfloor_name: Test\nrooms: {}\ndevices: {}\n",
        encoding="utf-8",
    )
    (cfg / "active_scene.yaml").write_text("active_scene_id: floor_test\n", encoding="utf-8")
    # Ensure legacy builtin path won't interfere or copy from real workspace
    monkeypatch.setenv("AGIBOT_PROJECT_ROOT", str(tmp_path))
    mgr = SceneManager()
    assert mgr.root == tmp_path
    listed = mgr.list_scenes()["scenes"]
    rec = next(s for s in listed if s["scene_id"] == "floor_test")
    assert rec["map_files"] == 1


def test_map_editor_writes_map_version_on_edit(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    from web_console.map_editor import save_edited_map

    def _encode_gray_png(w: int, h: int, arr) -> bytes:
        rows = b"".join(bytes([0]) + bytes(arr[r].tolist()) for r in range(h))
        comp = zlib.compress(rows)

        def _chunk(tag: bytes, payload: bytes) -> bytes:
            return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

        return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) + _chunk(b"IDAT", comp) + _chunk(b"IEND", b"")

    mdir = tmp_path / "edit_test"
    mdir.mkdir()
    _write_png_gray(mdir / "map.png", 16, 16, val=0)
    (mdir / "meta.json").write_text(json.dumps({"name": "edit_test", "resolution": 0.1, "origin": [0.0, 0.0, 0.0]}), encoding="utf-8")
    edited_body = bytes([254] * (16 * 16))
    res = save_edited_map(tmp_path, "edit_test", "edit_test_v2", edited_body, _encode_gray_png)
    assert res["success"] is True
    updated_meta = json.loads((tmp_path / "edit_test_v2/meta.json").read_text(encoding="utf-8"))
    assert str(updated_meta.get("map_version") or "").strip() != ""


def test_minicpm_cleanup_and_core_line_limits() -> None:
    sb_lines = (ROOT / "services/web_console/web_console/state_bridge.py").read_text(encoding="utf-8").splitlines()
    hal_lines = (ROOT / "ros2_ws/src/agibot_x2_hal/agibot_x2_hal/aimdk_x2_hal.py").read_text(encoding="utf-8").splitlines()
    assert len(sb_lines) < 2350
    assert len(hal_lines) < 1300

    for rel in (
        "config/brain_backends.yaml",
        "docker-compose.yml",
        "scripts/download_models.py",
        "scripts/x2.sh",
        "services/web_console/frontend/src/domain/labData.ts",
        "services/web_console/frontend/src/types/console.ts",
        "services/web_console/frontend/src/utils/consoleHelpers.ts",
        "services/web_console/frontend/src/views/SettingsView.tsx",
    ):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        assert "minicpm_o_4_5" not in txt, f"Active minicpm_o_4_5 reference still present in {rel}"
        assert "minicpmo_server" not in txt, f"Stale minicpmo_server reference still present in {rel}"
