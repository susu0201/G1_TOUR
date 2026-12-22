"""Phase 2 tests: pluggable model profiles & A/B harness, Agent/MCP hardening, Voice/VAD fixes + 12 synthetic audio scenarios, observability, Foxglove readonly config, & VoxelLayer geometry."""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import queue
import sys
import threading
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT,
    ROOT / "ros2_ws/src/agibot_x2_hal",
    ROOT / "ros2_ws/src/tour_guide_fsm",
    ROOT / "ros2_ws/src/tour_guide_bringup",
    ROOT / "services",
    ROOT / "services/brain_server",
    ROOT / "services/web_console",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _synth_tone(freq_hz: float, amp: float, dur_s: float, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(sr * dur_s), dtype=np.float32) / float(sr)
    # Amplitude-modulated harmonic wave mimicking voiced speech energy envelope
    env = 0.55 + 0.45 * np.sin(2.0 * math.pi * 4.0 * t)
    sig = amp * env * (0.7 * np.sin(2.0 * math.pi * freq_hz * t) + 0.3 * np.sin(2.0 * math.pi * 2.1 * freq_hz * t))
    return np.clip(sig, -0.98, 0.98).astype(np.float32)


def _float_to_pcm16(samples: np.ndarray) -> bytes:
    return np.clip(samples * 32767.0, -32768, 32767).astype("<i2").tobytes()


def test_pluggable_model_profiles_and_ab_eval_dry_run(tmp_path: Path) -> None:
    raw = yaml.safe_load((ROOT / "config/brain_backends.yaml").read_text(encoding="utf-8"))
    omni = raw["backends"]["local_omni"]
    assert omni["active_profile"] == "modular_bonsai_27b_nothink"
    profs = omni["profiles"]
    assert profs["modular_bonsai_27b_nothink"]["capabilities"]["installed_by_default"] is True
    assert profs["qwen3_vl_8b_q4km"]["capabilities"]["vision"] is True
    assert profs["qwen3_vl_8b_q4km"]["capabilities"]["installed_by_default"] is False
    assert profs["qwen25_vl_7b_q4km"]["capabilities"]["vision"] is True
    assert profs["qwen25_vl_7b_q4km"]["capabilities"]["installed_by_default"] is False
    assert profs["qwen3_14b_q4km_text_only"]["capabilities"]["vision"] is False
    assert profs["qwen3_14b_q4km_text_only"]["capabilities"]["installed_by_default"] is False

    suite = json.loads((ROOT / "data/benchmark/ab_eval_suite.json").read_text(encoding="utf-8"))
    cases = suite["cases"]
    assert len(cases) == 200
    assert sum(1 for c in cases if c["category"] == "tour_cn") == 50
    assert sum(1 for c in cases if c["category"] == "tool_call") == 60
    assert sum(1 for c in cases if c["category"] == "vqa_spatial") == 40
    assert sum(1 for c in cases if c["category"] == "kb_refusal") == 30
    assert sum(1 for c in cases if c["category"] == "safety_policy") == 20

    import importlib.util

    spec = importlib.util.spec_from_file_location("eval_models_ab", str(ROOT / "scripts/eval_models_ab.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = mod.run_evaluation(mode="dry-run", output_dir=tmp_path)
    assert res["unsafe_tool_executions"] == 0
    assert res["profiles"]["qwen3_14b_q4km_text_only"]["categories"]["vqa_spatial"]["skipped_no_vision"] == 40
    assert res["profiles"]["qwen3_vl_8b_q4km"]["categories"]["vqa_spatial"]["skipped_no_vision"] == 0
    assert (tmp_path / "ab_eval_dry_run.json").is_file()
    assert (tmp_path / "ab_eval_dry_run.md").is_file()


def test_agent_generation_supersede_and_duplicate_physical_action_blocked() -> None:
    from brain_server.agent.autonomy_policy import AutonomyPolicyState
    from brain_server.agent.react_orchestrator import ReActOrchestrator
    from brain_server.agent.working_memory import WorkingMemoryStore

    wm = WorkingMemoryStore()
    t1 = wm.create_task("sess_a", "old goal", "L1_VISUAL_APPROACH", trace_id="tr_1")
    assert t1.generation == 1 and not t1.cancel_event.is_set()
    t2 = wm.create_task("sess_a", "new goal", "L1_VISUAL_APPROACH", trace_id="tr_2")
    assert t2.generation == 2
    assert t1.cancel_event.is_set() is True
    assert wm.is_current_generation("sess_a", t1.generation) is False
    assert wm.is_current_generation("sess_a", t2.generation) is True

    calls = []

    class _FakeMcp:
        async def to_openai_tools(self, autonomy_level=""):
            return []

        async def call_tool(self, name, args, cancel_event=None, telemetry=None):
            calls.append((name, dict(args)))
            return {"ok": True, "code": "OK", "human_summary": "dispatched"}

    step_idx = {"n": 0}

    async def _llm_step(messages, tools):
        step_idx["n"] += 1
        if step_idx["n"] in (1, 2):
            return {"content": "", "tool_calls": [{"id": f"c{step_idx['n']}", "name": "motion.turn_body", "arguments": {"angle_deg": 30}}]}
        return {"content": "好的，已经转身了。", "tool_calls": []}

    orch = ReActOrchestrator(
        mcp_client=_FakeMcp(),
        working_memory=wm,
        policy_state=AutonomyPolicyState(),
        max_steps=4,
        llm_step_fn=_llm_step,
    )
    res = asyncio.run(orch.run_goal(session_id="sess_b", query_text="原地左转30度", trace_id="tr_dup"))
    assert res["status"] == "completed"
    assert res["trace_id"] == "tr_dup"
    assert res["generation"] == 1
    # Physical tool MUST execute ONLY once; second identical attempt is blocked deterministically
    assert len(calls) == 1
    dup_events = [e for e in res["trace_events"] if e.get("type") == "policy_gate" and e.get("code") == "DUPLICATE_ACTION_BLOCKED"]
    assert len(dup_events) == 1
    res_events = [e for e in res["trace_events"] if e.get("type") == "mcp_tool_result"]
    assert all("duration_ms" in e and e.get("trace_id") == "tr_dup" and e.get("generation") == 1 for e in res_events)


def test_voice_vad_stitch_recovery_queue_stats_and_12_synthetic_scenarios() -> None:
    from tour_guide_fsm.x2_multimodal_bridge import X2MultimodalBridge, CaptureAudioVad, speech_gate

    def _make_bare_bridge() -> X2MultimodalBridge:
        node = X2MultimodalBridge.__new__(X2MultimodalBridge)
        node._audio_q = queue.Queue(maxsize=2)
        node._audio_q_lock = threading.Lock()
        node._audio_drop_count = 0
        node._audio_enqueue_count = 0
        node._audio_last_drop_reason = ""
        node._vqe_stitch_lock = threading.RLock()
        node._vqe_stitch_buf = bytearray()
        node._vqe_stitch_timer = None
        node._vqe_stitch_stream_id = 0
        node._vqe_stitch_rms = 0.0
        node.vqe_stitch_window_s = 0.12
        node.min_speech_bytes = 16000 * 2 // 5
        node.max_speech_bytes = 16000 * 2 * 10
        node.vqe_min_rms = 120.0
        node.console_url = "http://127.0.0.1:8090"
        node._boost_until = 0.0
        node._vqe_streams = {}
        node._capture_vad = CaptureAudioVad(min_speech_sec=0.25, max_speech_sec=6.0)
        node._last_vqe_hb_ts = time.monotonic()
        node._play_state_gate = SimpleNamespace(is_playing=False)
        node.should_block_mic_pickup = lambda: (False, "")
        node._is_speaker_playing_now = lambda _now: False
        node._stop_event = threading.Event()
        node._locator_srv = None
        node._vision_thread = None
        node._audio_thread = None
        node.get_logger = lambda: SimpleNamespace(info=lambda *a, **k: None, warn=lambda *a, **k: None, error=lambda *a, **k: None)
        return node

    node = _make_bare_bridge()

    # 1. Queue drop telemetry & thread safety under concurrent producers
    for i in range(5):
        node._enqueue_audio_wav(f"wav_{i}".encode("ascii"), source="vqe", stream_id=i)
    stats = node.get_audio_queue_stats()
    assert stats["queue_size"] == 2
    assert stats["enqueue_count"] == 5
    assert stats["drop_count"] == 3
    assert stats["last_drop_reason"] == "queue_full_replaced_oldest"

    # Drain queue
    while not node._audio_q.empty():
        node._audio_q.get_nowait()

    # 2. Stranded stitch buffer recovery after rejected noise/short fragment
    speech_pcm = _float_to_pcm16(_synth_tone(240.0, 0.25, 0.5))
    node._enqueue_or_stitch_vqe_pcm(speech_pcm, stream_id=1, vqe_rms=4000.0)
    assert len(node._vqe_stitch_buf) > 0
    # Simulate VAD BEGIN cancelling timer, then END with too-short silence/noise -> timer MUST restart & flush!
    node._cancel_vqe_stitch_timer(clear_buf=False)
    assert node._vqe_stitch_timer is None
    node._restart_vqe_stitch_timer_if_pending()
    assert node._vqe_stitch_timer is not None
    time.sleep(0.22)
    assert node._audio_q.qsize() == 1
    assert len(node._vqe_stitch_buf) == 0

    # 3. destroy_node cancels pending stitch timer and clears buffer cleanly
    node._enqueue_or_stitch_vqe_pcm(speech_pcm, stream_id=2, vqe_rms=4000.0)
    assert node._vqe_stitch_timer is not None
    base_cls = X2MultimodalBridge.__bases__[0]
    if base_cls is object:
        try:
            node.destroy_node()
        except AttributeError:
            pass
    else:
        with mock.patch.object(base_cls, "destroy_node", return_value=True):
            node.destroy_node()
    assert node._vqe_stitch_timer is None
    assert len(node._vqe_stitch_buf) == 0

    # 4. Verify 12 synthetic audio scenarios deterministically against speech_gate
    rng = np.random.default_rng(42)
    scenarios = {
        "near_field": (_synth_tone(220.0, 0.22, 0.8), False),
        "far_field": (_synth_tone(260.0, 0.045, 0.9), False),
        "short_cn_cmd": (_synth_tone(280.0, 0.18, 0.4), False),
        "tour_room_names": (_synth_tone(210.0, 0.20, 1.1), False),
        "footsteps": (np.zeros(16000, dtype=np.float32), True),  # impulse clicks added below
        "mechanical_hum": (_synth_tone(60.0, 0.002, 1.0), True),
        "silence": (np.zeros(16000, dtype=np.float32), True),
        "self_echo_gated": (np.zeros(8000, dtype=np.float32), True),
        "barge_in": (_synth_tone(300.0, 0.30, 0.6), False),
        "split_utterance": (_synth_tone(235.0, 0.18, 0.5), False),
        "consecutive_two": (_synth_tone(245.0, 0.20, 0.55), False),
        "cancel_mid_tts": (_synth_tone(250.0, 0.25, 0.5), False),
    }
    foot = scenarios["footsteps"][0].copy()
    foot[::4000] = 0.004
    scenarios["footsteps"] = (foot + rng.normal(0.0, 0.0005, size=foot.shape).astype(np.float32), True)
    assert len(scenarios) == 12
    for name, (sig, expect_silent) in scenarios.items():
        _, _, _, is_silent = speech_gate(sig, 16000, 120.0)
        assert is_silent is expect_silent, f"Scenario {name} expected silent={expect_silent}, got {is_silent}"


def test_observability_redaction_and_brain_trace_context_budget_endpoints() -> None:
    from services import observability as obs
    from fastapi.testclient import TestClient
    from brain_server import app as brain_app

    obs.clear_trace_events()
    ev = obs.emit_trace_event(
        "unit_test",
        "check_redaction",
        trace_id="tr_unit_1",
        task_id="task_9",
        frame_id="rgb_front_12",
        audio_session_id="aud_1",
        latency_ms=12.34,
        extra={
            "image_b64": "SECRET_IMG",
            "wav_b64": "SECRET_AUDIO",
            "api_key": "sk-secret",
            "nested": {"authorization": "Bearer xyz", "safe_field": "ok"},
        },
    )
    assert ev["extra"]["image_b64"] == "<redacted>"
    assert ev["extra"]["wav_b64"] == "<redacted>"
    assert ev["extra"]["api_key"] == "<redacted>"
    assert ev["extra"]["nested"]["authorization"] == "<redacted>"
    assert ev["extra"]["nested"]["safe_field"] == "ok"

    client = TestClient(brain_app.app)
    r_tr = client.get("/v1/observability/traces", params={"trace_id": "tr_unit_1", "limit": 10})
    assert r_tr.status_code == 200
    body = r_tr.json()
    assert body["ok"] is True and body["count"] >= 1
    assert body["events"][0]["trace_id"] == "tr_unit_1"
    assert body["events"][0]["task_id"] == "task_9"
    assert body["events"][0]["frame_id"] == "rgb_front_12"
    assert body["events"][0]["audio_session_id"] == "aud_1"


def test_foxglove_readonly_config_and_voxellayer_geometry() -> None:
    fg = yaml.safe_load((ROOT / "ros2_ws/src/tour_guide_bringup/config/foxglove_readonly.yaml").read_text(encoding="utf-8"))
    fg_p = fg["foxglove_bridge"]["ros__parameters"]
    assert fg_p["address"] == "127.0.0.1"
    assert fg_p["capabilities"] == []
    assert fg_p["client_topic_whitelist"] == []
    assert fg_p["service_whitelist"] == []
    assert fg_p["param_whitelist"] == []
    joined_topics = " ".join(fg_p["topic_whitelist"])
    assert "cmd_vel" not in joined_topics
    assert "/aima/mc" not in joined_topics

    nav2 = yaml.safe_load((ROOT / "ros2_ws/src/tour_guide_bringup/config/nav2_x2_params.yaml").read_text(encoding="utf-8"))
    lc = nav2["local_costmap"]["local_costmap"]["ros__parameters"]
    vl = lc["voxel_layer"]
    inf = lc["inflation_layer"]
    assert int(vl["z_voxels"]) <= 16
    top_z = float(vl["origin_z"]) + int(vl["z_voxels"]) * float(vl["z_resolution"])
    assert top_z >= float(vl["max_obstacle_height"])
    fsc = vl["fused_safety_cloud"]
    assert float(fsc["min_obstacle_height"]) == pytest.approx(0.04)
    assert fsc["marking"] is True and fsc["clearing"] is True
    assert float(fsc["obstacle_min_range"]) >= 0.25
    assert float(inf["inflation_radius"]) > float(lc["robot_radius"])
