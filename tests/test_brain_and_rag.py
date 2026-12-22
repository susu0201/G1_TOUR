"""Unit tests for DynamicVisionSampler, KB ingest + GroundedRAGEngine, and OmniBrainAdapter."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT / "ros2_ws/src/agibot_x2_hal",
    ROOT / "ros2_ws/src/tour_guide_fsm",
    ROOT / "services/brain_server",
    ROOT / "data/knowledge_base",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from brain_server.factory import BrainAdapterManager
from brain_server.rag_engine import GroundedRAGEngine
from brain_server.schemas import BrainRequest, PrivacyPolicy, VisionFrame
from brain_server.vision_sampler import DynamicVisionSampler
from ingest import ingest_directory


FIXTURE_SCENE_GRAPH = ROOT / "tests/fixtures/sample_scene_graph.yaml"
FIXTURE_KB_DIR = ROOT / "tests/fixtures"


class TestBrainAndRag(unittest.TestCase):
    def test_vision_sampler_rate_limits_and_ring_buffer(self) -> None:
        sampler = DynamicVisionSampler(
            baseline_fps=0.5,
            boost_fps=2.5,
            max_allowed_fps=4.0,
            ring_buffer_seconds=10.0,
            ring_buffer_max_frames=20,
        )
        # Baseline: 0.5 FPS -> 2.0s interval
        self.assertTrue(sampler.submit_frame(VisionFrame(timestamp_s=1.0, frame_id="f1")))
        self.assertFalse(sampler.submit_frame(VisionFrame(timestamp_s=1.5, frame_id="f2_too_fast")))
        self.assertTrue(sampler.submit_frame(VisionFrame(timestamp_s=3.0, frame_id="f3")))

        # Trigger boost: 2.5 FPS -> 0.4s interval, still rejects 30fps (0.033s)
        sampler.trigger_boost(now_ts=4.0, duration_s=5.0, reason="qa")
        self.assertTrue(sampler.submit_frame(VisionFrame(timestamp_s=4.0, frame_id="f4", is_hd=True)))
        self.assertFalse(sampler.submit_frame(VisionFrame(timestamp_s=4.033, frame_id="f5_30fps_drop")))
        self.assertTrue(sampler.submit_frame(VisionFrame(timestamp_s=4.45, frame_id="f6")))

        # Evict frames older than 10s
        recent = sampler.get_recent_keyframes(now_ts=13.5, limit=10)
        ids = [f.frame_id for f in recent]
        self.assertNotIn("f1", ids)
        self.assertIn("f6", ids)

        with self.assertRaises(ValueError):
            DynamicVisionSampler(max_allowed_fps=30.0)

    def test_kb_ingest_and_anti_hallucination_rag(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            meta = ingest_directory(raw_dir=FIXTURE_KB_DIR, out_dir=out_dir)
            self.assertGreater(meta["chunk_count"], 5)
            rag = GroundedRAGEngine(chunks_path=out_dir / "chunks.jsonl", scene_graph_path=FIXTURE_SCENE_GRAPH)

            hit = rag.build_grounded_answer("视触觉灵巧手怎么抓取", room_id="1803", audience_level="standard")
            self.assertTrue(hit["grounded"])
            self.assertIn("触觉", hit["answer"])

            unknown = rag.build_grounded_answer("请问实验室地下三层核反应堆功率是多少瓦")
            self.assertFalse(unknown["grounded"])
            self.assertIn("未收录", unknown["answer"])

    def test_adapter_switching_local_and_offline_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            ingest_directory(raw_dir=FIXTURE_KB_DIR, out_dir=out_dir)
            rag = GroundedRAGEngine(chunks_path=out_dir / "chunks.jsonl", scene_graph_path=FIXTURE_SCENE_GRAPH)
            mgr = BrainAdapterManager(rag_engine=rag)
            req = BrainRequest(query_text="带我去 1808 房间", room_id="1801")
            resp_local = asyncio.run(mgr.interact(req))
            self.assertEqual(resp_local.backend_name, "local_omni")
            self.assertEqual(resp_local.tool_calls[0].name, "navigate_to_room")
            self.assertEqual(resp_local.tool_calls[0].arguments["room_id"], "1808")

            # Deprecated cloud_realtime adapter has been removed for strict local-only privacy
            with self.assertRaises(KeyError):
                mgr.switch_backend("cloud_realtime")

            mgr.switch_backend("offline_fallback")
            resp_offline = asyncio.run(mgr.interact(BrainRequest(query_text="介绍一下 1803 灵巧手设备", room_id="1803")))
            self.assertEqual(resp_offline.backend_name, "offline_fallback")
            self.assertTrue(resp_offline.grounded)
            self.assertIn("灵巧", resp_offline.reply_text)

    def test_openai_tools_schema_includes_poi_enum(self) -> None:
        from brain_server.adapters.local_omni import _build_openai_tools
        from tour_guide_fsm.scene_graph import FloorSceneGraph

        sg = FloorSceneGraph.from_yaml(FIXTURE_SCENE_GRAPH)
        tools = _build_openai_tools(poi_ids=list(sg.devices.keys()), room_ids=list(sg.rooms.keys()))
        by_name = {t["function"]["name"]: t["function"] for t in tools}

        explain_fn = by_name["explain_device"]
        self.assertIn("poi_1803_dexterous_hand", explain_fn["parameters"]["properties"]["poi_id"]["enum"])
        self.assertEqual(explain_fn["parameters"]["required"], ["poi_id"])
        self.assertEqual(
            explain_fn["parameters"]["properties"]["audience_level"]["enum"],
            ["brief", "standard", "expert"],
        )

        nav_fn = by_name["navigate_to_room"]
        self.assertIn("1803", nav_fn["parameters"]["properties"]["room_id"]["enum"])
        self.assertEqual(nav_fn["parameters"]["required"], ["room_id"])

        gesture_fn = by_name["play_gesture"]
        self.assertIn("wave_welcome", gesture_fn["parameters"]["properties"]["gesture_id"]["enum"])
        self.assertIn("salute", gesture_fn["parameters"]["properties"]["gesture_id"]["enum"])

    def test_get_device_explanation_returns_grounded_kb_text(self) -> None:
        from brain_server.rag_engine import GroundedRAGEngine

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            ingest_directory(raw_dir=FIXTURE_KB_DIR, out_dir=out_dir)
            engine = GroundedRAGEngine(chunks_path=out_dir / "chunks.jsonl", scene_graph_path=FIXTURE_SCENE_GRAPH)
            exp = engine.get_device_explanation(
                poi_id="poi_1803_dexterous_hand",
                room_id="1803",
                audience_level="expert",
            )
            self.assertTrue(exp["grounded"])
            self.assertIn("凝胶弹性体形变重建", exp["explanation"])
            self.assertTrue(exp["citations"])

    @unittest.skipUnless(
        bool(importlib.util.find_spec("fastapi")) and bool(importlib.util.find_spec("httpx")),
        "FastAPI/httpx installed inside containers",
    )
    def test_brain_fastapi_routes(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore
        import brain_server.app as brain_app_mod  # type: ignore
        from brain_server.app import app

        client_brain_mock = mock.patch(
            "brain_server.adapters.local_omni.LocalOmniAdapter._probe_endpoint",
            return_value=False,
        )
        with client_brain_mock:
            client = TestClient(app)
            h = client.get("/health")
            self.assertEqual(h.status_code, 200)
            self.assertEqual(h.json()["backend_name"], "local_omni")

            sw = client.post("/v1/backend/switch", json={"backend": "offline_fallback"})
            self.assertEqual(sw.status_code, 200)
            self.assertEqual(sw.json()["active_backend"], "offline_fallback")

            client.post("/v1/backend/switch", json={"backend": "local_omni"})
            ir = client.post("/v1/interact", json={"query_text": "带我去 1803 房间", "room_id": "1801"})
            self.assertEqual(ir.status_code, 200)
            self.assertEqual(ir.json()["tool_calls"][0]["arguments"]["room_id"], "1803")

            empty_tts = client.post("/v1/tts", json={"text": "   "})
            self.assertEqual(empty_tts.status_code, 400)

            # Telemetry cache + status Q&A injection
            t_resp = client.post(
                "/v1/telemetry",
                json={
                    "battery_pct": 84,
                    "battery_voltage": 52.2,
                    "chassis_temp_c": 30.1,
                    "mc_action": "STAND_DEFAULT",
                    "alert_count": 0,
                },
            )
            self.assertEqual(t_resp.status_code, 200)
            st_q = client.post("/v1/interact", json={"query_text": "你现在电量、温度和运控状态怎么样？"})
            self.assertEqual(st_q.status_code, 200)
            st_json = st_q.json()
            self.assertTrue(st_json["grounded"])
            self.assertIn("84%", st_json["reply_text"])
            self.assertIn("STAND_DEFAULT", st_json["reply_text"])

            # Vision auto-attach & boost when fresh frames are in vision_sampler
            v_resp = client.post(
                "/v1/vision/frame",
                json={"frame_id": "head_1", "image_b64": "ZmFrZV9qcGVn", "room_id": "1803"},
            )
            self.assertEqual(v_resp.status_code, 200)
            latest_v = client.get("/v1/vision/latest")
            self.assertEqual(latest_v.status_code, 200)
            latest_json = latest_v.json()
            self.assertTrue(latest_json["available"])
            self.assertEqual(latest_json["frame_id"], "head_1")
            self.assertEqual(latest_json["image_b64"], "ZmFrZV9qcGVn")
            self.assertEqual(latest_json["source"], "brain_ring_buffer")
            self.assertGreaterEqual(latest_json["ring_buffer_len"], 1)
            vis_q = client.post(
                "/v1/interact",
                json={"query_text": "你现在眼前看到了什么？", "attach_recent_frames": False},
            )
            self.assertEqual(vis_q.status_code, 200)
            self.assertGreaterEqual(vis_q.json()["metadata"]["frames_attached"], 1)

            # /v1/telemetry key-merge preserves locator_url & head_yaw_rad when partial update arrives
            client.post(
                "/v1/telemetry",
                json={"locator_url": "http://192.168.1.200:8095", "head_yaw_rad": 0.42},
            )
            merged_resp = client.post("/v1/telemetry", json={"battery_pct": 88})
            self.assertEqual(merged_resp.status_code, 200)
            tel_state = client.get("/v1/telemetry").json()["telemetry"]
            self.assertEqual(tel_state["locator_url"], "http://192.168.1.200:8095")
            self.assertAlmostEqual(tel_state["head_yaw_rad"], 0.42)
            self.assertEqual(tel_state["battery_pct"], 88)

            # RAG metadata bonus must not false-ground on "1806 实验室的核反应堆功率是多少？"
            ans_reactor = client.post(
                "/v1/interact",
                json={"query_text": "1806 实验室的核反应堆功率是多少？"},
            )
            self.assertEqual(ans_reactor.status_code, 200)
            self.assertFalse(ans_reactor.json()["grounded"])

    def test_rag_oov_idf_nested_action_tags_and_ingest_subheading(self) -> None:
        import json
        from brain_server.action_tags import StreamingActionTagFilter
        from brain_server.rag_engine import GroundedRAGEngine, _tokenize_mixed
        from data.knowledge_base.ingest import ingest_directory

        flt = StreamingActionTagFilter()
        txt_p1, cues_p1 = flt.push("[[EMOTION:happy]] 您好 [GESTURE:wave]")
        txt_p2, cues_p2 = flt.flush()
        out_txt = txt_p1 + txt_p2
        all_cues = cues_p1 + cues_p2
        self.assertNotIn("EMOTION", out_txt)
        self.assertIn("您好", out_txt)
        self.assertIn({"expression_id": "happy"}, all_cues)
        self.assertIn({"gesture_id": "wave_welcome"}, all_cues)

        with tempfile.TemporaryDirectory() as tmpdir:
            kb_dir = Path(tmpdir) / "kb"
            out_dir = Path(tmpdir) / "processed"
            kb_dir.mkdir()
            (kb_dir / "rooms_overview.md").write_text(
                "## 1806 算力机房 [room:1806] [poi:poi_1806_gpu_rack]\n> 重要安全提示：机房恒温运行。\n### 显存规格\n单卡 RTX 4090 48GB 显存用于多模态推理。\n",
                encoding="utf-8",
            )
            report = ingest_directory(kb_dir, out_dir)
            self.assertEqual(report["chunk_count"], 2)
            out_jsonl = out_dir / "chunks.jsonl"
            chunks = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(chunks[1]["room_id"], "1806")
            self.assertEqual(chunks[1]["poi_id"], "poi_1806_gpu_rack")
            self.assertIn("重要安全提示", chunks[0]["text"])

            rag = GroundedRAGEngine(chunks_path=out_jsonl)
            oov_toks = _tokenize_mixed("不存在设备超导磁体")
            self.assertTrue(len(oov_toks) >= 2)
            ans = rag.build_grounded_answer("1806 实验室的核反应堆功率是多少？", room_id="1806")
            self.assertFalse(ans["grounded"])
            self.assertIn("hits", ans)


if __name__ == "__main__":
    unittest.main()
