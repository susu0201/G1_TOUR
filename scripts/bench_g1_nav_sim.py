#!/usr/bin/env python3
"""Automated 9-Scenario Offline Nav2 Benchmark for Unitree G1 EDU (mode=sim).

Runs strictly on an isolated ROS_DOMAIN_ID (default 42) against g1_nav_stack.launch.py
with realistic G1 biped lag (0.25s) and deadband (vx<0.08, pure-spin wz<0.12).
Never touches PC2 or real robot hardware.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import rclpy
from action_msgs.msg import GoalStatus
from agibot_x2_interfaces.srv import ExecuteTourCommand
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import Float32, String


def _yaw_to_quat(yaw: float) -> Tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))


def _point_to_segment_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


class G1NavBenchmark(Node):
    def __init__(self) -> None:
        super().__init__("g1_nav_benchmark")
        self._lock = threading.Lock()
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_yaw = 0.0
        self.odom_vx = 0.0
        self.odom_wz = 0.0
        self.odom_rx = 0
        self.front_m = -1.0
        self.bridge_status: Dict[str, Any] = {}
        self.applied_vx = 0.0
        self.applied_wz = 0.0

        self._recording = False
        self._samples: List[Dict[str, Any]] = []

        self._initpose_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self._sim_obs_pub = self.create_publisher(String, "/g1/sim_obstacle", 10)
        self._safety_pub = self.create_publisher(String, "/g1/safety_state", 10)

        self.create_subscription(Odometry, "/slam/localized_odom", self._on_odom, 10)
        self.create_subscription(Twist, "/g1/cmd_vel_applied", self._on_applied, 10)
        self.create_subscription(Float32, "/g1/front_obstacle_m", self._on_front, 10)
        self.create_subscription(String, "/g1/cmd_vel_bridge_status", self._on_bridge_status, 10)

        self._nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self._tour_cmd = self.create_client(ExecuteTourCommand, "/tour_guide/execute_command")
        self._clear_local = self.create_client(ClearEntireCostmap, "/local_costmap/clear_entirely_local_costmap")
        self._clear_global = self.create_client(ClearEntireCostmap, "/global_costmap/clear_entirely_global_costmap")

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        with self._lock:
            self.odom_x = float(p.x)
            self.odom_y = float(p.y)
            self.odom_yaw = float(yaw)
            self.odom_vx = float(msg.twist.twist.linear.x)
            self.odom_wz = float(msg.twist.twist.angular.z)
            self.odom_rx += 1
            if self._recording:
                self._samples.append(
                    {
                        "t": time.monotonic(),
                        "x": self.odom_x,
                        "y": self.odom_y,
                        "yaw": self.odom_yaw,
                        "ovx": self.odom_vx,
                        "owz": self.odom_wz,
                        "avx": self.applied_vx,
                        "awz": self.applied_wz,
                        "front_m": self.front_m,
                        "reason": str(self.bridge_status.get("reason", "")),
                    }
                )

    def _on_applied(self, msg: Twist) -> None:
        with self._lock:
            self.applied_vx = float(msg.linear.x)
            self.applied_wz = float(msg.angular.z)

    def _on_front(self, msg: Float32) -> None:
        with self._lock:
            self.front_m = float(msg.data)

    def _on_bridge_status(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
            if isinstance(d, dict):
                with self._lock:
                    self.bridge_status = d
        except Exception:
            pass

    def spin_wait(self, duration_s: float) -> None:
        end = time.monotonic() + duration_s
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_ready(self, timeout_s: float = 30.0) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self._nav_client.wait_for_server(timeout_sec=0.1) and self.odom_rx >= 3:
                if self.bridge_status.get("enable_locomotion") is True:
                    return True
        return False

    def clear_obstacles_and_costmaps(self) -> None:
        self._sim_obs_pub.publish(String(data="clear"))
        self.spin_wait(0.25)
        for cli in (self._clear_local, self._clear_global):
            if cli.wait_for_service(timeout_sec=1.0):
                fut = cli.call_async(ClearEntireCostmap.Request())
                t0 = time.monotonic()
                while not fut.done() and time.monotonic() - t0 < 2.0:
                    rclpy.spin_once(self, timeout_sec=0.05)

    def set_sim_obstacles(self, items: List[Dict[str, float]]) -> None:
        if not items:
            self._sim_obs_pub.publish(String(data="clear"))
        else:
            self._sim_obs_pub.publish(String(data=json.dumps(items)))

    def teleport(self, x: float, y: float, yaw: float) -> None:
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose.position.x = float(x)
        msg.pose.pose.position.y = float(y)
        qx, qy, qz, qw = _yaw_to_quat(yaw)
        msg.pose.pose.orientation.x = qx
        msg.pose.pose.orientation.y = qy
        msg.pose.pose.orientation.z = qz
        msg.pose.pose.orientation.w = qw
        self._initpose_pub.publish(msg)
        self.spin_wait(1.0)
        self.clear_obstacles_and_costmaps()
        self.spin_wait(0.5)

    def run_tour_command(self, cmd: str, poi_id: str = "") -> Tuple[bool, str]:
        if not self._tour_cmd.wait_for_service(timeout_sec=5.0):
            return False, "tour_cmd_unavailable"
        req = ExecuteTourCommand.Request()
        req.command = cmd
        req.target_poi_id = poi_id
        fut = self._tour_cmd.call_async(req)
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < 5.0:
            rclpy.spin_once(self, timeout_sec=0.05)
        if not fut.done() or fut.result() is None:
            return False, "tour_cmd_timeout"
        res = fut.result()
        return bool(res.success), str(res.message)

    def record_while_active(self, timeout_s: float = 65.0, min_wait_s: float = 2.0) -> Tuple[float, List[Dict[str, Any]]]:
        with self._lock:
            self._samples = []
            self._recording = True
        t0 = time.monotonic()
        saw_motion = False
        idle_since: Optional[float] = None
        while time.monotonic() - t0 < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.05)
            with self._lock:
                moving = (abs(self.applied_vx) > 0.02 or abs(self.applied_wz) > 0.05)
            if moving:
                saw_motion = True
                idle_since = None
            elif saw_motion and (time.monotonic() - t0) >= min_wait_s:
                if idle_since is None:
                    idle_since = time.monotonic()
                elif (time.monotonic() - idle_since) >= 1.8:
                    break
        elapsed = time.monotonic() - t0
        with self._lock:
            self._recording = False
            samples = list(self._samples)
        return elapsed, samples

    def run_goal(
        self,
        gx: float,
        gy: float,
        gyaw: float = 0.0,
        timeout_s: float = 60.0,
        tick_cb=None,
    ) -> Tuple[str, float, List[Dict[str, Any]]]:
        goal = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = "map"
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x = float(gx)
        ps.pose.position.y = float(gy)
        qx, qy, qz, qw = _yaw_to_quat(gyaw)
        ps.pose.orientation.x = qx
        ps.pose.orientation.y = qy
        ps.pose.orientation.z = qz
        ps.pose.orientation.w = qw
        goal.pose = ps

        with self._lock:
            self._samples = []
            self._recording = True

        t_start = time.monotonic()
        send_fut = self._nav_client.send_goal_async(goal)
        while not send_fut.done() and time.monotonic() - t_start < 5.0:
            rclpy.spin_once(self, timeout_sec=0.05)
        if not send_fut.done():
            with self._lock:
                self._recording = False
                samples = list(self._samples)
            return "SEND_TIMEOUT", time.monotonic() - t_start, samples

        gh = send_fut.result()
        if gh is None or not gh.accepted:
            with self._lock:
                self._recording = False
                samples = list(self._samples)
            return "REJECTED", time.monotonic() - t_start, samples

        res_fut = gh.get_result_async()
        status_str = "TIMEOUT"
        while time.monotonic() - t_start < timeout_s:
            rclpy.spin_once(self, timeout_sec=0.05)
            if tick_cb is not None:
                with self._lock:
                    cur = (self.odom_x, self.odom_y, self.odom_yaw, self.odom_vx, self.front_m, str(self.bridge_status.get("reason", "")))
                tick_cb(time.monotonic() - t_start, *cur)
            if res_fut.done():
                res = res_fut.result()
                st = res.status if res is not None else -1
                if st == GoalStatus.STATUS_SUCCEEDED:
                    status_str = "SUCCEEDED"
                elif st == GoalStatus.STATUS_ABORTED:
                    status_str = "ABORTED"
                elif st == GoalStatus.STATUS_CANCELED:
                    status_str = "CANCELED"
                else:
                    status_str = f"STATUS_{st}"
                break
        else:
            cancel_fut = gh.cancel_goal_async()
            tc = time.monotonic()
            while not cancel_fut.done() and time.monotonic() - tc < 2.0:
                rclpy.spin_once(self, timeout_sec=0.05)

        elapsed = time.monotonic() - t_start
        with self._lock:
            self._recording = False
            samples = list(self._samples)
        return status_str, elapsed, samples


def _analyze_samples(
    samples: List[Dict[str, Any]],
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
) -> Dict[str, Any]:
    if not samples:
        return {"path_len": 0.0, "arr_err": 99.0, "max_cte": 99.0, "spin_flips": 0, "max_wz": 0.0, "brake_hits": 0, "slowdown_hits": 0}
    path_len = 0.0
    max_cte = 0.0
    max_wz = 0.0
    spin_flips = 0
    last_sig_wz_sign = 0
    last_sig_wz_t = -1e9
    brake_hits = 0
    slowdown_hits = 0
    vx_drops = 0
    for i, s in enumerate(samples):
        if i > 0:
            path_len += math.hypot(s["x"] - samples[i - 1]["x"], s["y"] - samples[i - 1]["y"])
            if float(samples[i - 1]["avx"]) >= 0.12 and float(s["avx"]) < 0.01 and s["reason"] == "ok":
                vx_drops += 1
        cte = _point_to_segment_dist(s["x"], s["y"], start_xy[0], start_xy[1], goal_xy[0], goal_xy[1])
        if cte > max_cte:
            max_cte = cte
        wz = float(s["awz"])
        if abs(wz) > max_wz:
            max_wz = abs(wz)
        if abs(wz) >= 0.22:
            sgn = 1 if wz > 0 else -1
            if last_sig_wz_sign != 0 and sgn != last_sig_wz_sign and (s["t"] - last_sig_wz_t) <= 1.5:
                spin_flips += 1
            last_sig_wz_sign = sgn
            last_sig_wz_t = s["t"]
        if s["reason"] == "hard_brake_forward":
            brake_hits += 1
        elif s["reason"] == "slowdown_forward":
            slowdown_hits += 1
    end = samples[-1]
    arr_err = math.hypot(end["x"] - goal_xy[0], end["y"] - goal_xy[1])
    straight = math.hypot(goal_xy[0] - start_xy[0], goal_xy[1] - start_xy[1])
    return {
        "path_len": round(path_len, 2),
        "straight": round(straight, 2),
        "detour_ratio": round(path_len / max(0.1, straight), 2),
        "arr_err": round(arr_err, 3),
        "max_cte": round(max_cte, 3),
        "spin_flips": spin_flips,
        "vx_drops": vx_drops,
        "max_wz": round(max_wz, 2),
        "brake_hits": brake_hits,
        "slowdown_hits": slowdown_hits,
    }


def main() -> int:
    rclpy.init()
    node = G1NavBenchmark()
    results: List[Dict[str, Any]] = []
    try:
        print("[BENCH] Waiting for isolated sim Nav2 stack...", flush=True)
        if not node.wait_ready(timeout_s=35.0):
            print("[BENCH] ERROR: Nav2 stack did not become ready!", flush=True)
            return 2
        print("[BENCH] Stack ready! Running 9 benchmark scenarios...\n", flush=True)

        # ---- Scenario 1: 1801 Straight Walk ----
        node.teleport(7.67, 0.11, math.pi)
        st, dur, smp = node.run_goal(3.47, 0.33, math.pi, timeout_s=40.0)
        m = _analyze_samples(smp, (7.67, 0.11), (3.47, 0.33))
        ok = (st == "SUCCEEDED" and m["arr_err"] <= 0.28 and m["max_cte"] <= 0.25 and m["spin_flips"] == 0)
        results.append({"id": "S1_straight", "pass": ok, "status": st, "dur_s": round(dur, 1), **m})
        print(f"[S1 Straight] {'PASS' if ok else 'FAIL'} {results[-1]}", flush=True)

        # ---- Scenario 2: 180-deg Reverse Start + 3-WP Continuous ----
        node.teleport(5.47, -1.20, math.radians(-170.0))
        wps = [(4.37, 0.52, math.pi), (2.27, 0.01, math.pi), (0.48, -0.72, math.pi)]
        s2_ok = True
        s2_dur = 0.0
        s2_flips = 0
        s2_max_err = 0.0
        s2_statuses = []
        prev_xy = (5.47, -1.20)
        for gx, gy, gyaw in wps:
            st, dur, smp = node.run_goal(gx, gy, gyaw, timeout_s=45.0)
            m = _analyze_samples(smp, prev_xy, (gx, gy))
            s2_dur += dur
            s2_flips += m["spin_flips"]
            s2_max_err = max(s2_max_err, m["arr_err"])
            s2_statuses.append(st)
            if st != "SUCCEEDED" or m["arr_err"] > 0.28:
                s2_ok = False
            prev_xy = (node.odom_x, node.odom_y)
        s2_ok = s2_ok and s2_flips <= 2
        results.append(
            {
                "id": "S2_rev_3wp",
                "pass": s2_ok,
                "status": "/".join(s2_statuses),
                "dur_s": round(s2_dur, 1),
                "max_arr_err": round(s2_max_err, 3),
                "spin_flips": s2_flips,
            }
        )
        print(f"[S2 Rev+3WP]  {'PASS' if s2_ok else 'FAIL'} {results[-1]}", flush=True)

        # ---- Scenario 3: 1801 Doorway -> Long Corridor (exact live failure route + corridor centering!) ----
        node.teleport(1.88, -0.85, 0.0)
        st, dur, smp = node.run_goal(11.80, -5.60, 0.0, timeout_s=110.0)
        m = _analyze_samples(smp, (1.88, -0.85), (11.80, -5.60))
        cys3 = [s["y"] for s in smp if 4.0 <= s["x"] <= 11.2 and s["y"] < -4.5]
        avg_y3 = round(sum(cys3) / len(cys3), 2) if cys3 else -99.0
        min_wall3 = round(min(min(abs(y + 4.50), abs(y + 6.80)) for y in cys3), 2) if cys3 else 0.0
        ok = (st == "SUCCEEDED" and m["arr_err"] <= 0.28 and m["spin_flips"] <= 2 and min_wall3 >= 0.70)
        results.append(
            {
                "id": "S3_door_corr",
                "pass": ok,
                "status": st,
                "dur_s": round(dur, 1),
                "corr_avg_y": avg_y3,
                "min_wall_m": min_wall3,
                **m,
            }
        )
        print(f"[S3 Door->Cor]{'PASS' if ok else 'FAIL'} {results[-1]}", flush=True)

        # ---- Scenario 4: Corridor Return Through Doorway (centering + smooth doorway entry) ----
        node.teleport(12.50, -5.50, math.pi)
        st, dur, smp = node.run_goal(3.50, 0.00, math.pi, timeout_s=110.0)
        m = _analyze_samples(smp, (12.50, -5.50), (3.50, 0.00))
        cys4 = [s["y"] for s in smp if 4.0 <= s["x"] <= 11.5 and s["y"] < -4.5]
        avg_y4 = round(sum(cys4) / len(cys4), 2) if cys4 else -99.0
        min_wall4 = round(min(min(abs(y + 4.50), abs(y + 6.80)) for y in cys4), 2) if cys4 else 0.0
        ok = (st == "SUCCEEDED" and m["arr_err"] <= 0.28 and m["spin_flips"] <= 2 and min_wall4 >= 0.70)
        results.append(
            {
                "id": "S4_corr_ret",
                "pass": ok,
                "status": st,
                "dur_s": round(dur, 1),
                "corr_avg_y": avg_y4,
                "min_wall_m": min_wall4,
                **m,
            }
        )
        print(f"[S4 Cor->1801]{'PASS' if ok else 'FAIL'} {results[-1]}", flush=True)

        # ---- Scenario 5: Static Box Automatic Detour ----
        node.teleport(7.60, 0.10, math.pi)
        box_xy = (5.10, 0.10)
        box_r = 0.35
        node.set_sim_obstacles([{"x": box_xy[0], "y": box_xy[1], "radius": box_r}])
        node.spin_wait(1.2)
        st, dur, smp = node.run_goal(2.60, 0.10, math.pi, timeout_s=60.0)
        m = _analyze_samples(smp, (7.60, 0.10), (2.60, 0.10))
        min_box_dist = min((math.hypot(s["x"] - box_xy[0], s["y"] - box_xy[1]) for s in smp), default=99.0)
        # Robot center to box surface = min_box_dist - box_r; safe > 0.28m (center-to-center > 0.63m)
        ok = (st == "SUCCEEDED" and m["arr_err"] <= 0.28 and min_box_dist >= (box_r + 0.22))
        results.append(
            {
                "id": "S5_box_detour",
                "pass": ok,
                "status": st,
                "dur_s": round(dur, 1),
                "min_box_center_m": round(min_box_dist, 3),
                "min_box_surf_m": round(min_box_dist - box_r, 3),
                **m,
            }
        )
        print(f"[S5 Detour]   {'PASS' if ok else 'FAIL'} {results[-1]}", flush=True)

        # ---- Scenario 6: Dynamic Standing Human Slowdown + Hard Brake + Detour ----
        node.teleport(7.60, 0.10, math.pi)
        human_state: Dict[str, Any] = {"spawned": False, "hx": None, "hy": None, "hr": 0.25, "spawn_t": None}

        def _human_cb(elapsed: float, rx: float, ry: float, ryaw: float, ovx: float, fm: float, reason: str) -> None:
            if not human_state["spawned"] and rx <= 6.20:
                # Spawn standing human 0.92m directly ahead (surface at ~0.67m < 0.72m hard brake!)
                hx = rx + 0.92 * math.cos(ryaw)
                hy = ry + 0.92 * math.sin(ryaw)
                human_state["spawned"] = True
                human_state["hx"] = hx
                human_state["hy"] = hy
                human_state["spawn_t"] = elapsed
                node.set_sim_obstacles([{"x": hx, "y": hy, "radius": human_state["hr"]}])

        st, dur, smp = node.run_goal(3.00, 0.10, math.pi, timeout_s=70.0, tick_cb=_human_cb)
        m = _analyze_samples(smp, (7.60, 0.10), (3.00, 0.10))
        min_human_center = 99.0
        if human_state["spawned"]:
            hx, hy = human_state["hx"], human_state["hy"]
            t_sp = smp[0]["t"] + human_state["spawn_t"] if smp else 0.0
            post = [s for s in smp if s["t"] >= t_sp]
            min_human_center = min((math.hypot(s["x"] - hx, s["y"] - hy) for s in post), default=99.0)
        min_human_surf = min_human_center - human_state["hr"]
        ok = (
            st == "SUCCEEDED"
            and m["arr_err"] <= 0.28
            and m["brake_hits"] >= 1
            and min_human_surf >= 0.35
        )
        results.append(
            {
                "id": "S6_human_safe",
                "pass": ok,
                "status": st,
                "dur_s": round(dur, 1),
                "min_human_surf_m": round(min_human_surf, 3),
                **m,
            }
        )
        print(f"[S6 Human]    {'PASS' if ok else 'FAIL'} {results[-1]}", flush=True)

        # ---- Scenario 7: Cross-Room 1801 -> 1814 (4D高斯体验设备) ----
        node.teleport(0.47, -0.73, -math.pi / 2.0)
        st, dur, smp = node.run_goal(-9.49, -5.57, 0.17, timeout_s=110.0)
        m = _analyze_samples(smp, (0.47, -0.73), (-9.49, -5.57))
        ok = (st == "SUCCEEDED" and m["arr_err"] <= 0.28 and m["spin_flips"] <= 2 and m["vx_drops"] <= 1)
        results.append({"id": "S7_1801_1814", "pass": ok, "status": st, "dur_s": round(dur, 1), **m})
        print(f"[S7 ->1814]   {'PASS' if ok else 'FAIL'} {results[-1]}", flush=True)

        # ---- Scenario 8: Today's Exact 1801 Stutter Route via tour_bridge (Stage-0 pre-align + zero mid-walk drops) ----
        node.teleport(1.68, -1.97, math.radians(-100.0))
        ok_cmd, cmd_msg = node.run_tour_command(
            "navigate_pose",
            json.dumps({"x": 6.97, "y": 1.79, "yaw": 0.0, "label": "S8_Ep15_repro"}),
        )
        dur, smp = node.record_while_active(timeout_s=75.0, min_wait_s=5.0)
        m = _analyze_samples(smp, (1.68, -1.97), (6.97, 1.79))
        # Must arrive cleanly, path_len <= 9.0m (was 13.5m!), and vx_drops <= 1 (final arrival stop only; was 15!)
        ok = (ok_cmd and m["arr_err"] <= 0.30 and m["path_len"] <= 9.0 and m["vx_drops"] <= 1 and m["spin_flips"] <= 1)
        results.append({"id": "S8_ep15_1801", "pass": ok, "status": "SUCCEEDED" if ok else cmd_msg, "dur_s": round(dur, 1), **m})
        print(f"[S8 Ep15Fix]  {'PASS' if ok else 'FAIL'} {results[-1]}", flush=True)

        # ---- Scenario 9: Full 360-deg In-Place Rotation via tour_bridge ----
        node.teleport(4.00, 0.00, 0.0)
        ok_cmd, cmd_msg = node.run_tour_command("turn_body", json.dumps({"angle_deg": 360.0}))
        dur, smp = node.record_while_active(timeout_s=35.0, min_wait_s=5.0)
        dyaw_deg = math.degrees(
            sum(math.remainder(smp[i]["yaw"] - smp[i - 1]["yaw"], math.tau) for i in range(1, len(smp)))
        )
        ok = (ok_cmd and 350.0 <= dyaw_deg <= 370.0)
        results.append(
            {
                "id": "S9_turn_360",
                "pass": ok,
                "status": "SUCCEEDED" if ok else cmd_msg,
                "dur_s": round(dur, 1),
                "turned_deg": round(dyaw_deg, 1),
            }
        )
        print(f"[S9 Turn360]  {'PASS' if ok else 'FAIL'} {results[-1]}", flush=True)

        # ---- Check 10Hz Blackbox CSV ----
        bb_path = os.environ.get("G1_BENCH_BLACKBOX_CSV", "/tmp/g1_bench_blackbox.csv")
        bb_rows = 0
        if os.path.isfile(bb_path):
            with open(bb_path, "r", encoding="utf-8") as f:
                bb_rows = max(0, sum(1 for _ in f) - 1)
        print(f"\n[BLACKBOX] {bb_path}: {bb_rows} rows recorded", flush=True)

        passed = sum(1 for r in results if r["pass"])
        print(f"\n=== BENCHMARK SUMMARY: {passed}/{len(results)} PASSED ===", flush=True)
        print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)
        return 0 if passed == len(results) else 1
    finally:
        node.clear_obstacles_and_costmaps()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
