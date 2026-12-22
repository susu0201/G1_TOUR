"""Isolated simulation E2E integration test for ROS 2 mock_mvp + brain_server + web_console.

Skipped automatically during offline unit tests unless RUN_E2E_LIVE=1 is set.
Strictly refuses to run against a real robot (requires hal_backend == mock_x2_hal and is_real_robot == False).
"""

from __future__ import annotations

import os
import time
import unittest


@unittest.skipUnless(os.environ.get("RUN_E2E_LIVE") == "1", "Set RUN_E2E_LIVE=1 with live isolated simulation stack running")
class TestLiveE2EMvpLoop(unittest.TestCase):
    def test_three_way_ros_brain_console_loop(self) -> None:
        import httpx  # type: ignore

        console_url = os.environ.get("CONSOLE_URL", "http://127.0.0.1:8090").rstrip("/")
        brain_url = os.environ.get("BRAIN_URL", "http://127.0.0.1:8100").rstrip("/")
        allow_offline_brain = os.environ.get("E2E_ALLOW_OFFLINE_BRAIN", "0") == "1"

        with httpx.Client(trust_env=False, timeout=25.0) as client:
            # 1. Verify console gateway identity & strictly mock HAL (never real robot)
            gw_info = client.get(f"{console_url}/api/gateway/info")
            self.assertEqual(gw_info.status_code, 200)
            self.assertEqual(gw_info.json().get("gateway_mode"), "direct_console")

            bh = client.get(f"{brain_url}/health")
            self.assertEqual(bh.status_code, 200)
            if not allow_offline_brain:
                self.assertEqual(bh.json().get("mode"), "live_gpu_inference")

            deadline = time.time() + 12.0
            st = {}
            while time.time() < deadline:
                st = client.get(f"{console_url}/api/status?probe_brain=true").json()
                if st.get("bridge_mode") == "ros2" and st.get("state") not in {"CONNECTING", ""}:
                    break
                time.sleep(0.3)
            self.assertEqual(st.get("bridge_mode"), "ros2")
            self.assertFalse(st.get("is_real_robot", True), "E2E simulation test must NEVER run against real robot!")
            self.assertEqual(st.get("hal_backend"), "mock_x2_hal", "E2E simulation test requires mock_x2_hal!")
            self.assertEqual(
                st.get("active_scene_id"),
                os.environ.get("EXPECTED_SIM_SCENE_ID", "sim_18f"),
                "E2E simulation test must target isolated simulation scene, never production floor_18f!",
            )
            self.assertEqual(st.get("brain_link_state"), "ONLINE")

            # 2. Text interaction against simulation fixture (1808 room from sample_scene_graph.yaml)
            ir = client.post(
                f"{console_url}/api/interact",
                json={"query_text": "带我去 1808 房间"},
            )
            self.assertEqual(ir.status_code, 200)
            data = ir.json()
            self.assertEqual(data["brain"]["tool_calls"][0]["name"], "navigate_to_room")
            self.assertEqual(data["brain"]["tool_calls"][0]["arguments"]["room_id"], "1808")
            self.assertEqual(data["status"]["state"], "NAVIGATING")
            self.assertEqual(data["status"]["current_room_id"] or data["status"]["target_room_id"], "1808")

            # 3. RAG grounded hit against sample_lab_devices.md (1806) & anti-hallucination refusal
            rag_hit = client.post(
                f"{console_url}/api/interact",
                json={"query_text": "介绍一下 1806 算力节点"},
            ).json()
            self.assertTrue(rag_hit["brain"]["grounded"])

            rag_miss = client.post(
                f"{console_url}/api/interact",
                json={"query_text": "请问实验室地下三层核反应堆功率是多少瓦"},
            ).json()
            self.assertFalse(rag_miss["brain"]["grounded"])

            # 4. Web rescue commands mutate isolated Mock ROS 2 fsm_node state
            p = client.post(f"{console_url}/api/command", json={"command": "pause"}).json()
            self.assertEqual(p["status"]["state"], "PAUSED")

            m = client.post(f"{console_url}/api/command", json={"command": "mute", "enabled": True}).json()
            self.assertTrue(m["status"]["muted"])

            off = client.post(f"{console_url}/api/command", json={"command": "offline_fallback", "enabled": True}).json()
            self.assertEqual(off["status"]["active_backend"], "offline_fallback")

            client.post(f"{console_url}/api/command", json={"command": "offline_fallback", "enabled": False})
            client.post(f"{console_url}/api/command", json={"command": "mute", "enabled": False})
            ret = client.post(f"{console_url}/api/command", json={"command": "return_standby"}).json()
            self.assertEqual(ret["status"]["state"], "RETURNING")

            estop = client.post(f"{console_url}/api/command", json={"command": "estop"}).json()
            self.assertTrue(estop["result"]["success"])
            self.assertEqual(estop["result"]["state"], "ESTOP")
            st_estop = dict(estop.get("status") or {})
            deadline_estop = time.time() + 1.0
            while time.time() < deadline_estop:
                if st_estop.get("estop_active") is True and st_estop.get("state") == "ESTOP":
                    break
                time.sleep(0.05)
                st_estop = client.get(f"{console_url}/api/status").json()
            self.assertTrue(st_estop.get("estop_active"))
            self.assertEqual(st_estop.get("state"), "ESTOP")


if __name__ == "__main__":
    unittest.main()
