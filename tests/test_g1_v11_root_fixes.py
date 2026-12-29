"""Unit tests for v1.1 root-cause fixes:
- Longest-match POI routing (无人机测试场景/场地 vs 无人机体验设备)
- Dynamic SceneHotwords inclusion of all 18F POIs
- Corridor mid-walk U-turn guard & polite yield trigger logic
- Nav2 BT XML well-formedness & IsPathValid / PathExpiringTimer presence
"""
from __future__ import annotations

from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services" / "brain_server"))
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "g1_tour_bridge"))
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "tour_guide_fsm"))

from brain_server.adapters.prompt_builder import resolve_room_or_poi_intent  # noqa: E402
from brain_server.asr_hotwords import SceneHotwords  # noqa: E402
from tour_guide_fsm.scene_graph import FloorSceneGraph  # noqa: E402


def _load_real_18f_scene_graph():
    return FloorSceneGraph.from_yaml(ROOT / "config" / "scenes" / "floor_18f" / "scene.yaml")


def test_drone_poi_routing_never_hijacked_by_short_alias():
    sg = _load_real_18f_scene_graph()

    tc_scene = resolve_room_or_poi_intent("小宇带我去看一下无人机测试场景", scene_graph=sg)
    assert tc_scene is not None
    assert tc_scene.arguments.get("poi_id") == "poi_1814_mxqygcck"

    tc_field = resolve_room_or_poi_intent("小宇带我去看看无人机测试场地", scene_graph=sg)
    assert tc_field is not None
    assert tc_field.arguments.get("poi_id") == "poi_1814_mxqygcck"

    tc_exp = resolve_room_or_poi_intent("带我去看看无人机体验设备", scene_graph=sg)
    assert tc_exp is not None
    assert tc_exp.arguments.get("poi_id") == "poi_1814_mxqyciit"

    tc_4d_shoot = resolve_room_or_poi_intent("带我去4D高斯拍摄设备", scene_graph=sg)
    assert tc_4d_shoot is not None
    assert tc_4d_shoot.arguments.get("poi_id") == "poi_1814_mxqyffb8"

    tc_4d_exp = resolve_room_or_poi_intent("带我去4D高斯文旅沉浸式体验设备", scene_graph=sg)
    assert tc_4d_exp is not None
    assert tc_4d_exp.arguments.get("poi_id") == "poi_1814_mxqyepeh"


def test_scene_hotwords_include_all_canonical_18f_exhibits():
    hw = SceneHotwords(ROOT / "config").get(
        extra="小宇 宇树 宇树G1 具身智能 空间智能 机械臂 机器狗 机械狗 灵巧手 小车 1801 1814 前进 后退 左转 右转 停下"
    )
    terms = hw.split()
    assert len(terms) <= 48
    # Wake word & emergency controls MUST stay pinned at the very front (never crowded out by aliases!)
    assert terms[0] == "小宇"
    for core in ("小宇", "停下", "暂停", "继续"):
        assert core in terms[:8], f"Core control hotword '{core}' crowded out of top 8: {terms[:10]}"
    for expected in (
        "无人机测试场地",
        "无人机体验设备",
        "触觉灵巧手",
        "四足巡检机器狗",
        "宇树G1人形机器人",
        "3D高斯拍摄建模设备",
    ):
        assert expected in terms, f"Missing canonical POI hotword '{expected}' from: {terms}"


def test_single_explain_handles_http_json_dict_and_none_without_crashing(monkeypatch):
    import threading
    import pytest

    pytest.importorskip("rclpy")
    from g1_tour_bridge import tour_bridge_node as tbn

    calls = []

    def _fake_http(url, payload=None, timeout_s=4.0):
        calls.append((url, payload))
        if len(calls) == 1:
            return None  # simulate transient network failure -> must retry cleanly, never raise TypeError!
        return {"ok": True, "reply_text": "这里是无人机测试场地"}

    monkeypatch.setattr(tbn, "_http_json", _fake_http)
    monkeypatch.setattr(tbn.time, "sleep", lambda _s: None)

    stub = tbn.G1TourBridgeNode.__new__(tbn.G1TourBridgeNode)
    stub._lock = threading.Lock()
    stub._estop = False
    stub._seq_gen = 7
    stub._state = "IDLE"
    stub._current_room_id = "1801"
    stub._current_poi_id = ""
    stub._detail_message = ""
    stub._enable_gestures = False
    stub._auto_speaking_gestures = False
    stub._suppress_next_explain = False
    stub._speaking = False
    stub._tour_active = False
    stub._nav_active = False
    stub._stop_threads = threading.Event()
    stub.console_url = "http://127.0.0.1:8090"

    class _DummyLogger:
        def warn(self, _msg):
            pass

    stub.get_logger = lambda: _DummyLogger()
    stub._run_single_explain("poi_1814_mxqygcck", "无人机测试场地", "1814", "standard", 7)
    assert len(calls) == 2
    assert stub._state == "IDLE"
    assert "无人机测试场地" in stub._detail_message


def test_corridor_uturn_guard_triggers_only_on_midwalk_blocked_reversal():
    import pytest

    rclpy = pytest.importorskip("rclpy")
    _ = rclpy
    from g1_tour_bridge.tour_bridge_node import evaluate_corridor_uturn_guard

    # Case 1: Mid-corridor walk facing +x (yaw=0), blocked at 1.1m, Nav2 suddenly plans 180deg backward loop (+10m)
    backward_plan = [(float(x), 0.0) for x in [0.0, -0.5, -1.0, -3.0, -6.0, -10.0, -15.0]]
    should_yield, plen, ddeg = evaluate_corridor_uturn_guard(
        backward_plan,
        robot_x=0.0,
        robot_y=0.0,
        robot_yaw=0.0,
        prev_plan_len_m=5.0,
        front_obstacle_m=1.1,
        nav_follow_elapsed_s=6.0,
        dist_to_goal_m=5.0,
    )
    assert should_yield is True
    assert plen > 14.0
    assert ddeg > 160.0

    # Case 2: Smooth forward detour (+35 deg, only +0.8m longer) -> MUST NOT trigger yield (keep detouring!)
    detour_plan = [(0.0, 0.0), (0.8, 0.55), (1.8, 0.70), (3.0, 0.2), (5.0, 0.0)]
    should_yield_2, _, _ = evaluate_corridor_uturn_guard(
        detour_plan,
        robot_x=0.0,
        robot_y=0.0,
        robot_yaw=0.0,
        prev_plan_len_m=5.0,
        front_obstacle_m=1.1,
        nav_follow_elapsed_s=6.0,
        dist_to_goal_m=5.0,
    )
    assert should_yield_2 is False

    # Case 3: Normal 90-deg corridor corner (no +3.5m length jump) -> MUST NOT trigger yield
    corner_plan = [(0.0, 0.0), (0.0, 0.8), (0.0, 2.0), (0.0, 4.5)]
    should_yield_3, _, _ = evaluate_corridor_uturn_guard(
        corner_plan,
        robot_x=0.0,
        robot_y=0.0,
        robot_yaw=0.0,
        prev_plan_len_m=4.6,
        front_obstacle_m=1.2,
        nav_follow_elapsed_s=6.0,
        dist_to_goal_m=4.5,
    )
    assert should_yield_3 is False

    # Case 4: Early startup (<2.5s) -> MUST NOT trigger yield
    should_yield_4, _, _ = evaluate_corridor_uturn_guard(
        backward_plan,
        robot_x=0.0,
        robot_y=0.0,
        robot_yaw=0.0,
        prev_plan_len_m=5.0,
        front_obstacle_m=1.1,
        nav_follow_elapsed_s=1.0,
        dist_to_goal_m=5.0,
    )
    assert should_yield_4 is False


def test_nav_bt_xml_valid_and_uses_event_driven_side_lock():
    bt_path = ROOT / "ros2_ws" / "src" / "g1_tour_bridge" / "config" / "g1_nav_bt.xml"
    tree = ET.parse(bt_path)
    tags = {el.tag for el in tree.getroot().iter()}
    assert "IsPathValid" in tags
    assert "PathExpiringTimer" in tags
    assert "GlobalUpdatedGoal" in tags
    assert "Spin" not in tags
    assert "BackUp" not in tags


def test_voice_session_handles_repeated_homophones_and_noisy_mid_utterance_wake():
    sys.path.insert(0, str(ROOT / "services" / "web_console"))
    from web_console.voice_session import VoiceSession

    vs = VoiceSession(wake="小宇", wake_word_required=True)

    # Exact real 1814 transcripts that were previously dropped with ignored=True:
    assert vs.admit("小雨小雨小雨小雨") == ("wake", "")
    # Reset wake window to verify each utterance independently
    vs._remaining = 0.0
    assert vs.admit("非常多小雨小雨") == ("wake", "")

    vs._remaining = 0.0
    assert vs.admit("那边聊天的非常多小雨，带我去无人机测试场地") == ("query", "带我去无人机测试场地")

    vs._remaining = 0.0
    assert vs.admit("小宇小宇，带我去1814") == ("query", "带我去1814")

    vs._remaining = 0.0
    assert vs.admit("带我去1814吧小宇") == ("query", "带我去1814")

    # Weather chatter containing "下小雨" / "有小雨" must NOT false-trigger wake:
    vs._remaining = 0.0
    assert vs.admit("今天会下小雨吗")[0] == "ignore"
    vs._remaining = 0.0
    assert vs.admit("外面有小雨")[0] == "ignore"
    vs._remaining = 0.0
    assert vs.admit("小雨，今天会下小雨吗") == ("query", "今天会下小雨吗")
