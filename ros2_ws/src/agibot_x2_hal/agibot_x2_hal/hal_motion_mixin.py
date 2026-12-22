"""Locomotion, path-following, teleop, and safety envelope mixin for AimDKX2HAL."""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from .base_hal import NavStatus, Pose2D
from .hal_constants import (
    _DANGEROUS_MC_ACTION_TOKENS,
    _hal_sleep,
    _wrap_angle_rad,
    EXCLUSIVE_BLOCKED_INPUT_SOURCES,
    FORWARD_OBSTACLE_BRAKE_M,
    FORWARD_OBSTACLE_SLOWDOWN_M,
    GESTURE_BLOCKED_MC_ACTION_VALUES,
    GESTURE_BLOCKED_MC_ACTIONS,
    LATERAL_OBSTACLE_BRAKE_M,
    MAX_ANGULAR_RAD_S,
    MAX_AUDIT_HISTORY,
    MAX_DX_M,
    MAX_DY_M,
    MAX_LINEAR_MPS,
    MAX_MOVE_DURATION_S,
    MAX_TURN_DEG,
    MAX_TURN_DURATION_S,
    MC_ACTION_CN_LABELS,
    MC_INPUT_SOURCE_NAME,
    MC_INPUT_SOURCE_PRIORITY,
    MC_INPUT_SOURCE_TIMEOUT_MS,
    MIN_DX_M,
    MOTION_ALLOWED_MC_ACTION_VALUES,
    MOTION_ALLOWED_MC_ACTIONS,
    MOTION_WARM_HOLD_S,
    PRE_MOTION_WAIST_IDLE_TIMEOUT_S,
    UNBOUNDED_MAX_DX_M,
    UNBOUNDED_MAX_DY_M,
    UNBOUNDED_MAX_TURN_DEG,
    UNBOUNDED_MIN_DX_M,
    VALID_TTS_ENGINE_MODES,
)


class AimDKMotionMixin:
    """Bounded/unbounded motion execution, nav path follower, teleop watchdog, and MC lease."""

    def _run_path_follower(
        self,
        *,
        my_nav_epoch: int,
        target: Pose2D,
        path_points: List[Tuple[float, float]],
        max_speed_mps: float,
        arrival_tolerance_m: Optional[float] = None,
        align_final_yaw: bool = True,
        replan_fn: Optional[Any] = None,
    ) -> None:
        """Closed-loop A* lookahead path follower with dynamic replanning & local obstacle detour."""
        cap_vx = max(0.10, min(float(max_speed_mps), self.max_speed_mps, 0.30))
        cap_wz = 0.35
        lookahead_m = 0.55
        goal_pos_tol_m = .22 if arrival_tolerance_m is None else min(.22, arrival_tolerance_m)
        unlatch_dist_m = max(goal_pos_tol_m + 0.25, 0.55)
        goal_yaw_tol_rad = math.radians(12.5)
        dt = 0.05
        pts = list(path_points)
        # Compute generous deadline based on path length
        path_len = sum(
            math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts[:-1], pts[1:])
        )
        max_dur = min(180.0, max(12.0, path_len / 0.12 + 18.0))
        deadline = time.monotonic() + max_dur

        enable_ok, enable_err = self._prepare_for_locomotion()
        if self._aimdk_bound and not enable_ok:
            with self._lock:
                if self._nav_epoch == my_nav_epoch:
                    self._nav_status.state = "IDLE"
                    self._nav_status.reason = enable_err
                    self._nav_status.crowd_blocked = False
            return

        final_state = "ARRIVED"
        final_reason = "goal_reached"
        seq = 1
        blocked_since_mono: Optional[float] = None
        last_replan_mono: float = -1e9
        replan_count: int = 0
        max_replans: int = 8
        recovery_cycles: int = 0
        max_recovery_cycles: int = 3
        last_recovery_mono: float = -1e9
        try:
            aligning_yaw = False
            while time.monotonic() < deadline:
                with self._lock:
                    if self._nav_epoch != my_nav_epoch or self._nav_cancel.is_set() or self._estop:
                        final_state = "ESTOP" if self._estop else "IDLE"
                        final_reason = "estop_active" if self._estop else "cancelled"
                        break
                    rx, ry, ryaw = self._current_pose.x, self._current_pose.y, self._current_pose.yaw
                    odom_fresh = self._odom_source == 'prior_reloc' and 0 <= time.time() - self._last_odom_ts <= 1.0

                if self._aimdk_bound and not odom_fresh:
                    final_state = "IDLE"
                    final_reason = "slam_odometry_timeout"
                    break

                dist_goal = math.hypot(target.x - rx, target.y - ry)
                with self._lock:
                    self._nav_status.distance_remaining_m = round(dist_goal, 3)

                if dist_goal <= goal_pos_tol_m:
                    aligning_yaw = True
                elif aligning_yaw and dist_goal > unlatch_dist_m:
                    aligning_yaw = False

                if aligning_yaw:
                    if not align_final_yaw:
                        final_state = "ARRIVED"
                        final_reason = "goal_reached"
                        break
                    yaw_err = _wrap_angle_rad(target.yaw - ryaw)
                    if abs(yaw_err) <= goal_yaw_tol_rad:
                        final_state = "ARRIVED"
                        final_reason = "goal_reached"
                        break
                    safe, safe_reason = self.check_motion_safety(require_forward_clear=False)
                    if not safe:
                        final_state = "IDLE"
                        final_reason = safe_reason
                        break
                    wz = max(-cap_wz, min(cap_wz, yaw_err * 0.9))
                    if abs(wz) < 0.10:
                        wz = math.copysign(0.10, yaw_err)
                    seq += 1
                    self._publish_velocity_cmd(0.0, 0.0, wz, seq=seq)
                    _hal_sleep(dt)
                    continue

                eff_lookahead_m = max(0.30, min(lookahead_m, dist_goal * 0.65)) if dist_goal < 1.2 else lookahead_m
                # Find lookahead waypoint along A* polyline
                best_i = 0
                best_d2 = float("inf")
                for i, (px, py) in enumerate(pts):
                    d2 = (px - rx) ** 2 + (py - ry) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best_i = i
                start_i = best_i
                if best_i + 1 < len(pts):
                    seg_dx = pts[best_i + 1][0] - pts[best_i][0]
                    seg_dy = pts[best_i + 1][1] - pts[best_i][1]
                    if (rx - pts[best_i][0]) * seg_dx + (ry - pts[best_i][1]) * seg_dy >= 0.0:
                        start_i = best_i + 1
                la_x, la_y = pts[-1]
                accum = 0.0
                prev_x, prev_y = rx, ry
                for px, py in pts[start_i:]:
                    seg = math.hypot(px - prev_x, py - prev_y)
                    if accum + seg >= eff_lookahead_m and seg > 1e-6:
                        ratio = (eff_lookahead_m - accum) / seg
                        la_x = prev_x + ratio * (px - prev_x)
                        la_y = prev_y + ratio * (py - prev_y)
                        break
                    accum += seg
                    prev_x, prev_y = px, py

                desired_yaw = math.atan2(la_y - ry, la_x - rx)
                head_err = _wrap_angle_rad(desired_yaw - ryaw)
                need_fwd = abs(head_err) < math.radians(38.0)

                safe, safe_reason = self.check_motion_safety(
                    require_forward_clear=need_fwd,
                    require_live_lidar=need_fwd,
                )
                if not safe:
                    if "obstacle" in safe_reason:
                        now_blk = time.monotonic()
                        if blocked_since_mono is None:
                            blocked_since_mono = now_blk
                        blocked_dur = now_blk - blocked_since_mono
                        with self._lock:
                            if self._nav_epoch != my_nav_epoch or self._nav_cancel.is_set():
                                break
                            # Attempt silent dynamic replan first; only raise crowd_blocked prompt after >= 3.0s
                            self._nav_status.crowd_blocked = blocked_dur >= 3.0
                            self._nav_status.reason = safe_reason
                            f_obs_now, _ = self._front_reading(now_blk)
                            l_obs_now = min((s.left for s in self._sensors.values() if s.fresh(now_blk) and s.left is not None), default=None)
                            r_obs_now = min((s.right for s in self._sensors.values() if s.fresh(now_blk) and s.right is not None), default=None)

                        # If path/detour already diverges from straight-ahead (>= 12 deg), rotate in place toward detour!
                        if abs(head_err) >= math.radians(12.0):
                            rot_safe, _ = self.check_motion_safety(require_forward_clear=False, require_live_lidar=False)
                            if rot_safe:
                                seq += 1
                                wz_turn = max(-cap_wz, min(cap_wz, head_err * 1.25))
                                if abs(wz_turn) < 0.14:
                                    wz_turn = math.copysign(0.14, head_err)
                                self._publish_velocity_cmd(0.0, 0.0, wz_turn, seq=seq)
                                _hal_sleep(0.10)
                                continue

                        self._publish_velocity_zero_burst(1)

                        # Stage 1 Dynamic Detour: silently replan around live obstacle after >=0.45s hold
                        if (
                            blocked_dur >= 0.45
                            and (now_blk - last_replan_mono) >= 1.6
                            and replan_count < max_replans
                        ):
                            last_replan_mono = now_blk
                            new_pts = []
                            if replan_fn is not None:
                                try:
                                    obs_d = float(f_obs_now) if f_obs_now is not None else 0.72
                                    obs_wx = rx + obs_d * math.cos(ryaw)
                                    obs_wy = ry + obs_d * math.sin(ryaw)
                                    fwd_x, fwd_y = math.cos(ryaw), math.sin(ryaw)
                                    perp_x, perp_y = -math.sin(ryaw), math.cos(ryaw)
                                    block_pts = [
                                        [
                                            round(obs_wx + depth_off * fwd_x + lat_off * perp_x, 3),
                                            round(obs_wy + depth_off * fwd_y + lat_off * perp_y, 3),
                                        ]
                                        for depth_off in (0.0, 0.25)
                                        for lat_off in (-0.45, -0.22, 0.0, 0.22, 0.45)
                                    ]
                                    cand = replan_fn(
                                        Pose2D(rx, ry, ryaw),
                                        target,
                                        {
                                            "front_m": f_obs_now,
                                            "left_m": l_obs_now,
                                            "right_m": r_obs_now,
                                            "obstacle_points_xy": block_pts,
                                        },
                                    )
                                    if isinstance(cand, list) and len(cand) >= 2:
                                        new_pts = [(float(p[0]), float(p[1])) for p in cand if len(p) >= 2]
                                except Exception:
                                    new_pts = []
                            if len(new_pts) >= 2:
                                pts = new_pts
                                replan_count += 1
                                blocked_since_mono = None
                                with self._lock:
                                    self._nav_status.detour_count = replan_count
                                    self._nav_status.last_replan_reason = f"detour_replan:{safe_reason}"
                                    self._nav_status.crowd_blocked = False
                                continue

                        # Stage 2 Self-Recovery: cautious backup (when too close) + turn toward clearer side
                        if (
                            blocked_dur >= 3.5
                            and (now_blk - last_recovery_mono) >= 3.2
                            and recovery_cycles < max_recovery_cycles
                        ):
                            last_recovery_mono = now_blk
                            recovery_cycles += 1
                            # None means no lateral obstacle within 0.90m (completely clear), NOT 0.0!
                            left_c = float(l_obs_now) if l_obs_now is not None else 9.9
                            right_c = float(r_obs_now) if r_obs_now is not None else 9.9
                            side_dir = 1.0 if left_c >= right_c else -1.0
                            chosen_c = left_c if side_dir > 0.0 else right_c
                            recovered = False

                            # 2a) If obstacle is inside tight brake zone (<0.62m), gently back up 0.14m first
                            if f_obs_now is None or float(f_obs_now) < 0.62:
                                for _ in range(8):
                                    if self._nav_epoch != my_nav_epoch or self._nav_cancel.is_set():
                                        break
                                    bk_safe, _ = self.check_motion_safety(
                                        require_forward_clear=False,
                                        require_live_lidar=False,
                                    )
                                    if not bk_safe:
                                        break
                                    seq += 1
                                    self._publish_velocity_cmd(-0.12, 0.0, 0.0, seq=seq)
                                    recovered = True
                                    _hal_sleep(0.12)
                                self._publish_velocity_zero_burst(1)

                            # 2b) Rotate toward clearer side (in-place turn needs no forward clearance)
                            for _ in range(6):
                                if self._nav_epoch != my_nav_epoch or self._nav_cancel.is_set():
                                    break
                                rot_safe, _ = self.check_motion_safety(
                                    require_forward_clear=False,
                                    require_live_lidar=False,
                                )
                                if not rot_safe:
                                    break
                                seq += 1
                                vy_cmd = 0.08 * side_dir if chosen_c >= LATERAL_OBSTACLE_BRAKE_M + 0.15 else 0.0
                                self._publish_velocity_cmd(0.0, vy_cmd, 0.28 * side_dir, seq=seq)
                                recovered = True
                                _hal_sleep(0.12)
                            self._publish_velocity_zero_burst(1)

                            if recovered:
                                replan_count += 1
                                blocked_since_mono = now_blk
                                with self._lock:
                                    self._nav_status.detour_count = replan_count
                                    self._nav_status.last_replan_reason = f"self_recovery_{recovery_cycles}"
                                continue

                        # Escalate to human takeover cleanly if repeated replan & self-recovery cycles cannot clear path
                        if blocked_dur >= 28.0 or (
                            recovery_cycles >= max_recovery_cycles and blocked_dur >= 7.0
                        ):
                            final_state = "FAILED"
                            final_reason = "stuck_need_takeover"
                            break

                        _hal_sleep(0.15)
                        continue
                    final_state = "IDLE"
                    final_reason = safe_reason
                    break

                blocked_since_mono = None
                recovery_cycles = 0

                with self._lock:
                    if self._nav_epoch != my_nav_epoch or self._nav_cancel.is_set():
                        break
                    self._nav_status.crowd_blocked = False
                    f_obs, _ = self._front_reading(time.monotonic())

                if not need_fwd:
                    vx = 0.0
                    wz = max(-cap_wz, min(cap_wz, head_err * 1.2))
                    if abs(wz) < 0.12:
                        wz = math.copysign(0.12, head_err)
                else:
                    eff_cap = cap_vx
                    if f_obs is not None and FORWARD_OBSTACLE_BRAKE_M <= f_obs < FORWARD_OBSTACLE_SLOWDOWN_M:
                        ratio = (f_obs - FORWARD_OBSTACLE_BRAKE_M) / max(0.05, FORWARD_OBSTACLE_SLOWDOWN_M - FORWARD_OBSTACLE_BRAKE_M)
                        eff_cap = max(0.09, 0.09 + ratio * (cap_vx - 0.09))
                    scale_v = 0.50 if dist_goal < 0.8 else 0.65
                    vx = max(0.08, min(eff_cap, dist_goal * scale_v * max(0.25, math.cos(head_err))))
                    wz = max(-cap_wz, min(cap_wz, head_err * 1.2))

                seq += 1
                self._publish_velocity_cmd(vx, 0.0, wz, seq=seq)
                _hal_sleep(dt)
            else:
                final_state = "IDLE"
                final_reason = "nav_timeout"
        finally:
            try:
                self._disable_motion_input_source()
            finally:
                with self._lock:
                    self._last_motion_end_mono = time.monotonic()
                    if self._nav_epoch == my_nav_epoch:
                        self._nav_status.crowd_blocked = False
                        self._nav_status.state = final_state
                        self._nav_status.lifecycle_state = "Succeeded" if final_state == "ARRIVED" else ("Cancelled" if final_reason == "cancelled" else "Failed")
                        self._nav_status.reason = final_reason
                        self._active_nav_task_id = ""
                        if final_state == "ARRIVED":
                            self._nav_status.distance_remaining_m = 0.0

    def _publish_safety_gate_state(self) -> None:
        if not getattr(self, "_aimdk_bound", False) or "safety_gate" not in getattr(self, "_pubs", {}):
            return
        msg_cls = self._msg_types.get("RosString")
        if msg_cls is None:
            return
        try:
            import json as _json
            import uuid as _uuid

            with self._lock:
                pub_id = str(getattr(self, "_safety_gate_pub_id", "") or "")
                if not pub_id:
                    pub_id = _uuid.uuid4().hex[:12]
                    self._safety_gate_pub_id = pub_id
                seq = int(getattr(self, "_safety_gate_seq", 0)) + 1
                self._safety_gate_seq = seq
                active_tid = str(getattr(self, "_active_nav_task_id", "") or "")
                nav_state = str(getattr(self._nav_status, "state", "IDLE") or "IDLE")
                nav_active = bool(active_tid) and nav_state == "NAVIGATING" and not bool(self._estop)
                nav_backend = str(getattr(self, "_active_nav_backend", "") or "") if nav_active else ""
                max_spd = float(getattr(self, "_active_nav_max_speed_mps", 0.0) or 0.0) if nav_active else 0.0
                payload = {
                    "schema_version": 2,
                    "publisher_id": pub_id,
                    "seq": seq,
                    "ts": round(time.time(), 4),
                    "estop": bool(self._estop),
                    "enable_locomotion": bool(self.enable_locomotion),
                    "nav_active": nav_active,
                    "nav_task_id": active_tid if nav_active else "",
                    "nav_backend": nav_backend,
                    "max_speed_mps": round(max_spd, 4),
                }
            m = msg_cls()
            m.data = _json.dumps(payload, ensure_ascii=False)
            self._pubs["safety_gate"].publish(m)
        except Exception:
            pass

    def _nav2_connected(self, *, allow_any_pref: bool = False) -> bool:
        try:
            pref_ok = allow_any_pref or getattr(self, "_nav_backend_pref", "nav2") in ("nav2", "auto")
            return bool(
                pref_ok
                and self._aimdk_bound
                and getattr(self, "_nav2_client", None) is not None
                and self._nav2_client.server_is_ready()
            )
        except Exception:
            return False

    def _dispatch_nav2_goal(self, my_nav_epoch: int, target: Pose2D, *, task_id: str = "") -> bool:
        nav2_cls = self._msg_types.get("NavigateToPose")
        client = getattr(self, "_nav2_client", None)
        if nav2_cls is None or client is None:
            return False

        def _is_current_locked() -> bool:
            return self._nav_epoch == my_nav_epoch and (not task_id or getattr(self, "_active_nav_task_id", "") == task_id)

        try:
            goal = nav2_cls.Goal()
            goal.pose.header.stamp = self.node.get_clock().now().to_msg()
            goal.pose.header.frame_id = "map"
            goal.pose.pose.position.x = float(target.x)
            goal.pose.pose.position.y = float(target.y)
            goal.pose.pose.orientation.z = math.sin(0.5 * float(target.yaw))
            goal.pose.pose.orientation.w = math.cos(0.5 * float(target.yaw))

            def _on_feedback(fb_msg: Any) -> None:
                try:
                    rem = float(getattr(fb_msg.feedback, "distance_remaining", 0.0))
                except Exception:
                    return
                with self._lock:
                    if _is_current_locked() and math.isfinite(rem):
                        self._nav_status.distance_remaining_m = round(max(0.0, rem), 3)
                        if self._nav_status.lifecycle_state == "Accepted":
                            self._nav_status.lifecycle_state = "Running"

            def _on_result(res_fut: Any) -> None:
                try:
                    wrapped = res_fut.result()
                    status_code = int(getattr(wrapped, "status", 0))
                except Exception:
                    status_code = 6
                with self._lock:
                    if not _is_current_locked():
                        return
                    self._nav2_goal_handle = None
                    self._active_nav_task_id = ""
                    self._active_nav_max_speed_mps = 0.0
                    self._last_motion_end_mono = time.monotonic()
                    if status_code == 4:  # GoalStatus.STATUS_SUCCEEDED
                        self._nav_status.state = "ARRIVED"
                        self._nav_status.lifecycle_state = "Succeeded"
                        self._nav_status.reason = "nav2_goal_reached"
                        self._nav_status.distance_remaining_m = 0.0
                    elif status_code == 5:  # GoalStatus.STATUS_CANCELED
                        self._nav_status.state = "ESTOP" if self._estop else "IDLE"
                        self._nav_status.lifecycle_state = "Cancelled"
                        self._nav_status.reason = "nav2_goal_cancelled"
                    else:
                        self._nav_status.state = "ESTOP" if self._estop else "FAILED"
                        self._nav_status.lifecycle_state = "Failed"
                        self._nav_status.reason = f"nav2_status_{status_code}"
                self._publish_safety_gate_state()

            def _on_goal_response(resp_fut: Any) -> None:
                try:
                    gh = resp_fut.result()
                except Exception:
                    gh = None
                if gh is None or not getattr(gh, "accepted", False):
                    with self._lock:
                        if _is_current_locked():
                            self._active_nav_task_id = ""
                            self._active_nav_max_speed_mps = 0.0
                            self._target_pose = None
                            self._nav_status.state = "FAILED"
                            self._nav_status.lifecycle_state = "Failed"
                            self._nav_status.reason = "nav2_goal_rejected"
                    self._publish_safety_gate_state()
                    return
                with self._lock:
                    if not _is_current_locked() or self._nav_cancel.is_set() or self._estop:
                        try:
                            gh.cancel_goal_async()
                        except Exception:
                            pass
                        return
                    self._nav2_goal_handle = gh
                    self._nav_status.lifecycle_state = "Accepted"
                self._publish_safety_gate_state()
                gh.get_result_async().add_done_callback(_on_result)

            fut = client.send_goal_async(goal, feedback_callback=_on_feedback)
            fut.add_done_callback(_on_goal_response)
            return True
        except Exception as exc:
            with self._lock:
                if _is_current_locked():
                    self._active_nav_task_id = ""
                    self._active_nav_max_speed_mps = 0.0
                    self._target_pose = None
                    self._nav_status.state = "FAILED"
                    self._nav_status.lifecycle_state = "Failed"
                    self._nav_status.reason = f"nav2_dispatch_failed:{exc}"
            self._publish_safety_gate_state()
            return False

    def _pnc_connected(self) -> bool:
        try:
            return bool(self._aimdk_bound and self._pubs['pnc_request'].get_subscription_count() > 0
                        and self.node.count_publishers('/aima/pnc/pnc_task_response') > 0)
        except (KeyError, AttributeError, RuntimeError):
            return False

    def navigate_to_pose(
        self,
        target: Pose2D,
        max_speed_mps: float = 0.5,
        path_points: Optional[List[Any]] = None,
        *,
        arrival_tolerance_m: Optional[float] = None,
        require_planner: bool = False,
        align_final_yaw: bool = True,
        replan_fn: Optional[Any] = None,
        nav_task_id: str = "",
        nav_backend: str = "",
    ) -> bool:
        if self._estop:
            return False
        if not all(map(math.isfinite, (target.x, target.y, target.yaw, max_speed_mps))) or max_speed_mps <= 0 or (
                arrival_tolerance_m is not None and not 0 < arrival_tolerance_m < math.inf):
            with self._lock:
                self._nav_status.state = "FAILED"
                self._nav_status.lifecycle_state = "Failed"
                self._nav_status.reason = 'invalid_navigation_goal'
            return False
        clamped_speed = min(float(max_speed_mps), self.max_speed_mps, 0.5)
        raw_req_backend = str(nav_backend or "").strip().lower()
        default_pref = "official_pnc" if self.prefer_official_nav else "nav2"
        pref = (
            raw_req_backend
            if raw_req_backend in {"nav2", "official_pnc", "astar", "auto"}
            else str(getattr(self, "_nav_backend_pref", default_pref) or default_pref).strip().lower()
        )
        explicit_pref = bool(raw_req_backend in {"nav2", "official_pnc", "astar"}) or bool(
            getattr(self, "_nav_backend_explicit", False)
        )
        allow_astar_fb = bool(getattr(self, "_allow_astar_fallback", False))
        pnc_ready = (getattr(self, '_verified_official_map_id', None) is not None and self._pnc_connected())
        nav2_ready = hasattr(self, "_nav2_connected") and self._nav2_connected(allow_any_pref=True)
        if require_planner and not path_points and not pnc_ready and not nav2_ready:
            with self._lock:
                self._nav_status.state = "FAILED"
                self._nav_status.lifecycle_state = "Failed"
                self._nav_status.reason = "设备讲解站位需要在线避障规划（Nav2/PNC），不执行直线跟随。"
            return False
        with self._lock:
            desired_target = Pose2D(target.x, target.y, target.yaw)
            if not self.enable_locomotion:
                if require_planner:
                    self._nav_status.reason = "底盘运动已安全锁定，未前往讲解站位。"
                    return False
                self._target_pose = None
                self._nav_status.state = "IDLE"
                self._nav_status.lifecycle_state = "Failed"
                self._nav_status.target_pose = self._target_pose
                self._nav_status.distance_remaining_m = 0.0
                self._nav_status.reason = f"locomotion_locked_safe_mode (speed_cap={clamped_speed}m/s)"
                return False

        posture_ok, posture_reason = self.check_standing_posture()
        if not posture_ok:
            with self._lock:
                self._nav_status.state = "IDLE"
                self._nav_status.lifecycle_state = "Failed"
                self._nav_status.reason = posture_reason
                self._last_motion_status = f"rejected:{posture_reason}"
            return False
        with self._lock:
            if self._alert_count > 0:
                reason = f"存在 {self._alert_count} 条硬件告警，拒绝下发导航"
                self._nav_status.state = "IDLE"
                self._nav_status.lifecycle_state = "Failed"
                self._nav_status.reason = reason
                return False

        parsed_pts: List[Tuple[float, float]] = []
        if isinstance(path_points, list):
            for p in path_points:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    try:
                        point = (float(p[0]), float(p[1]))
                        if all(map(math.isfinite, point)):
                            parsed_pts.append(point)
                    except (TypeError, ValueError):
                        pass

        chosen_backend = "nav2"
        use_pnc = False
        use_nav2 = False
        reject_backend_reason = ""
        if self._aimdk_bound:
            if pref == "official_pnc":
                if pnc_ready:
                    use_pnc, chosen_backend = True, "official_pnc"
                else:
                    chosen_backend, reject_backend_reason = "official_pnc", "official_pnc_unavailable_no_silent_fallback"
            elif pref == "nav2":
                if not explicit_pref and self.prefer_official_nav and pnc_ready and not path_points:
                    use_pnc, chosen_backend = True, "official_pnc"
                elif nav2_ready:
                    use_nav2, chosen_backend = True, "nav2"
                elif path_points and allow_astar_fb:
                    chosen_backend = "astar"
                else:
                    chosen_backend, reject_backend_reason = "nav2", "nav2_unavailable_no_silent_fallback"
            elif pref == "astar":
                chosen_backend = "astar"
            else:  # auto
                if self.prefer_official_nav and pnc_ready and not path_points:
                    use_pnc, chosen_backend = True, "official_pnc"
                elif nav2_ready:
                    use_nav2, chosen_backend = True, "nav2"
                else:
                    chosen_backend = "astar"
        else:
            chosen_backend = pref if pref in {"nav2", "official_pnc", "astar"} else "nav2"

        if reject_backend_reason:
            with self._lock:
                self._nav_status.state = "FAILED"
                self._nav_status.lifecycle_state = "Failed"
                self._nav_status.nav_backend = chosen_backend
                self._nav_status.reason = reject_backend_reason
            return False

        with self._lock:
            reason = ''
            if self._aimdk_bound:
                if not use_pnc and not use_nav2 and not path_points:
                    reason = 'planner_unavailable_no_path'
                elif not use_pnc and not use_nav2 and (len(parsed_pts) < 2 or len(parsed_pts) != len(path_points)):
                    reason = 'invalid_astar_path'
                elif not use_pnc and not use_nav2 and (math.dist(parsed_pts[-1], (target.x, target.y)) > .15
                                                      or math.dist(parsed_pts[0], (self._current_pose.x, self._current_pose.y)) > .4):
                    reason = 'path_endpoint_mismatch'
                elif not use_nav2 and (self._odom_source != ('official' if use_pnc else 'prior_reloc') or not 0 <= time.time() - self._last_odom_ts <= 1.):
                    reason = 'map_localization_unavailable'
                elif use_nav2 and not 0 <= time.time() - self._last_odom_ts <= 1.5:
                    reason = 'map_localization_unavailable'
            if reason or getattr(self, "_pnc_task_id", None) is not None:
                self._nav_status.state = "FAILED"
                self._nav_status.lifecycle_state = "Failed"
                self._nav_status.nav_backend = chosen_backend
                self._nav_status.reason = reason or 'pnc_task_active'
                return False
            self._target_pose = desired_target
            cur_epoch = int(getattr(self, "_nav_epoch", 0)) + 1
            self._nav_epoch = cur_epoch
            my_nav_epoch = cur_epoch
            if hasattr(self, "_nav_cancel"):
                self._nav_cancel.clear()
            task_id = str(nav_task_id or "").strip() or f"nav_{my_nav_epoch}_{int(time.time() * 1000) % 100000}"
            self._active_nav_task_id = task_id
            self._active_nav_backend = chosen_backend
            self._active_nav_max_speed_mps = clamped_speed
        if use_pnc:
            req_cls = self._msg_types["PncTaskRequest"]
            pose_cls = self._msg_types["PoseStamped"]
            hdr_cls = self._msg_types["MessageHeader"]
            self._task_seq += 1
            msg = req_cls()
            msg.header = hdr_cls(stamp=self._now_time_msg(), frame_id="map", sequence=self._task_seq)
            msg.task_type = 1  # TASK_TYPE_PLANNING_NAVI_TO_GOAL
            msg.task_request = 1  # TASK_REQUEST_START
            msg.task_id = self._task_seq
            msg.map_id = self._verified_official_map_id
            ps = pose_cls()
            ps.header.stamp = self._now_time_msg()
            ps.header.frame_id = "map"
            ps.pose.position.x = float(target.x)
            ps.pose.position.y = float(target.y)
            ps.pose.orientation.z = math.sin(target.yaw * 0.5)
            ps.pose.orientation.w = math.cos(target.yaw * 0.5)
            msg.target_pose = ps
            msg.target_pose_radius = 0.35 if arrival_tolerance_m is None else min(.75, max(.1, arrival_tolerance_m))
            nav_reason = f"official_pnc_goal (cap={clamped_speed}m/s)"
        elif use_nav2:
            nav_reason = f"nav2_mppi_goal (cap={clamped_speed}m/s)"
        elif self._aimdk_bound:
            nav_reason = f"astar_closed_loop_nav (pts={len(parsed_pts) or 2}, cap={clamped_speed}m/s)"
        else:
            nav_reason = f"mock_nav_goal ({chosen_backend}, cap={clamped_speed}m/s)"

        with self._lock:
            if getattr(self, "_nav_epoch", 0) != my_nav_epoch or self._estop or not self.enable_locomotion:
                return False
            self._nav_status.state = "NAVIGATING"
            self._nav_status.nav_task_id = task_id
            self._nav_status.nav_backend = chosen_backend
            self._nav_status.lifecycle_state = "Pending" if use_nav2 else "Running"
            self._nav_status.target_pose = self._target_pose
            self._nav_status.distance_remaining_m = round(
                math.hypot(desired_target.x - self._current_pose.x, desired_target.y - self._current_pose.y), 3
            )
            self._nav_status.reason = nav_reason
            if use_pnc:
                self._pnc_task_id = msg.task_id
                self._pubs['pnc_request'].publish(msg)

        if use_nav2:
            self._publish_safety_gate_state()
            if not self._dispatch_nav2_goal(my_nav_epoch, desired_target, task_id=task_id):
                return False
            # Remain in 'Pending' until _on_goal_response confirms gh.accepted == True.
        elif not use_pnc and self._aimdk_bound:
            self._publish_safety_gate_state()
            t = threading.Thread(
                target=self._run_path_follower,
                kwargs={
                    "my_nav_epoch": my_nav_epoch,
                    "target": desired_target,
                    "path_points": parsed_pts,
                    "max_speed_mps": clamped_speed,
                    "arrival_tolerance_m": arrival_tolerance_m,
                    "align_final_yaw": bool(align_final_yaw),
                    "replan_fn": replan_fn,
                },
                daemon=True,
            )
            with self._lock:
                self._nav_thread = t
            t.start()
        return True

    def step_navigation(self, dt_s: float = 0.2) -> NavStatus:
        with self._lock:
            if self._estop:
                self._nav_status.state = "ESTOP"
                self._nav_status.lifecycle_state = "Failed"
                self._nav_status.reason = "estop_active"
            return NavStatus(
                state=self._nav_status.state,
                current_pose=Pose2D(self._current_pose.x, self._current_pose.y, self._current_pose.yaw),
                target_pose=self._nav_status.target_pose,
                distance_remaining_m=self._nav_status.distance_remaining_m,
                door_blocked=self._door_blocked,
                crowd_blocked=bool(self._nav_status.crowd_blocked or self._crowd_blocked),
                reason=self._nav_status.reason,
                detour_count=int(getattr(self._nav_status, "detour_count", 0)),
                last_replan_reason=str(getattr(self._nav_status, "last_replan_reason", "")),
                nav_task_id=str(getattr(self._nav_status, "nav_task_id", "")),
                nav_backend=str(getattr(self._nav_status, "nav_backend", "")),
                lifecycle_state=str(getattr(self._nav_status, "lifecycle_state", "IDLE")),
            )

    def cancel_navigation(self) -> bool:
        with self._lock:
            self._nav_epoch += 1
            self._nav_cancel.set()
            self._active_nav_task_id = ""
            self._active_nav_backend = ""
            self._active_nav_max_speed_mps = 0.0
            self._nav_status.crowd_blocked = False
            cancelled_id, self._pnc_task_id = self._pnc_task_id, None
            nav2_gh, self._nav2_goal_handle = getattr(self, "_nav2_goal_handle", None), None
        if nav2_gh is not None:
            try:
                nav2_gh.cancel_goal_async()
            except Exception:
                pass
        if cancelled_id is not None and self._aimdk_bound and "pnc_request" in self._pubs:
            req_cls = self._msg_types["PncTaskRequest"]
            hdr_cls = self._msg_types["MessageHeader"]
            msg = req_cls()
            msg.header = hdr_cls(stamp=self._now_time_msg(), frame_id="map", sequence=cancelled_id)
            msg.task_type = 1
            msg.task_request = 2  # TASK_REQUEST_STOP
            msg.task_id = cancelled_id
            msg.map_id = self._verified_official_map_id
            self._pubs["pnc_request"].publish(msg)
        with self._lock:
            self._target_pose = None
            self._nav_status.target_pose = None
            self._nav_status.distance_remaining_m = 0.0
            if not self._estop:
                self._nav_status.state = "IDLE"
                self._nav_status.lifecycle_state = "Cancelled"
                self._nav_status.reason = "cancelled"
        if hasattr(self, "_publish_safety_gate_state"):
            self._publish_safety_gate_state()
        return True

    def align_heading(self, delta_yaw_rad: float, delta_x_m: float = 0.0, delta_y_m: float = 0.0) -> Pose2D:
        if self._estop or not self.enable_locomotion or not self.check_standing_posture()[0]:
            return self._current_pose
        # Real X2 requires SetMcInputSource(ENABLE) for velocity commands; delegate non-zero steps to safe micro-motion
        if abs(delta_yaw_rad) > math.radians(2.0):
            self.turn_body(math.degrees(delta_yaw_rad), blocking=False)
        elif abs(delta_x_m) > 0.03 or abs(delta_y_m) > 0.03:
            self.move_relative(delta_x_m, delta_y_m, blocking=False)
        return self._current_pose

    def emergency_stop(self, reason: str = "operator_estop") -> None:
        with self._lock:
            self._estop = True
            self._nav_epoch += 1
            self._nav_cancel.set()
            self._active_nav_task_id = ""
            self._active_nav_backend = ""
            self._active_nav_max_speed_mps = 0.0
            self._nav_status.state = "ESTOP"
            self._nav_status.lifecycle_state = "Failed"
            self._nav_status.reason = reason
        self.stop_speaking()

        # Publish zero velocity & SOFT_EMERGENCY_STOP before disabling the 'interaction' input source,
        # and keep _nav_status.state == "ESTOP" even after cancel_navigation() updates nav flags.
        if self._aimdk_bound and self.enable_locomotion:
            self._publish_velocity_zero_burst(2)
            if "set_mc_action" in self._srvs:
                act_srv = self._srv_types["SetMcAction"]
                cmd_cls = self._msg_types["McActionCommand"]
                act_cls = self._msg_types["McAction"]
                hdr_cls = self._msg_types["RequestHeader"]
                req = act_srv.Request(
                    header=hdr_cls(stamp=self._now_time_msg()),
                    source="interaction",
                    command=cmd_cls(action=act_cls(value=2), action_desc="SOFT_EMERGENCY_STOP"),
                )
                self._call_service_async("set_mc_action", req)
            self.cancel_navigation()
        self.stop_motion(reason=reason)
        with self._lock:
            self._nav_status.state = "ESTOP"
            self._nav_status.reason = reason
        if hasattr(self, "_publish_safety_gate_state"):
            self._publish_safety_gate_state()

    def clear_emergency_stop(self) -> None:
        self._estop = False
        with self._lock:
            if self._nav_status.state == "ESTOP":
                self._nav_status.state = "IDLE"
                self._nav_status.reason = "estop_cleared"
        if hasattr(self, "_publish_safety_gate_state"):
            self._publish_safety_gate_state()

    # --- Safe Bounded Autonomous Micro-Motion (Phase 4C 4-Guard Controller) ---

    def check_standing_posture(self) -> Tuple[bool, str]:
        """Enforce standing/locomotion MC state before unlocking chassis or dispatching motion."""
        with self._lock:
            return self._check_standing_posture_locked()

    def _check_standing_posture_locked(self) -> Tuple[bool, str]:
        if self._estop:
            return False, "急停已激活，禁止运动"
        desc_up = self._mc_action_desc.strip().upper() or "UNKNOWN"
        act_val = int(self._mc_action_value)
        if (
            (desc_up in GESTURE_BLOCKED_MC_ACTIONS and desc_up not in MOTION_ALLOWED_MC_ACTIONS)
            or (
                act_val != 0
                and act_val in GESTURE_BLOCKED_MC_ACTION_VALUES
                and act_val not in MOTION_ALLOWED_MC_ACTION_VALUES
            )
            or (desc_up not in MOTION_ALLOWED_MC_ACTIONS and act_val not in MOTION_ALLOWED_MC_ACTION_VALUES)
        ):
            cn = MC_ACTION_CN_LABELS.get(desc_up, desc_up)
            return False, f"当前处于{cn}({desc_up})，请先切换至站立模式(STAND_DEFAULT)后再运动"
        return True, "ok"

    def set_locomotion_enabled(self, enabled: bool) -> bool:
        want = bool(enabled)
        if want:
            with self._lock:
                has_mc_telemetry = (
                    self._aimdk_bound
                    or self._last_mc_ts > 0.0
                    or (self._mc_action_desc.strip().upper() not in ("", "UNKNOWN"))
                )
                if has_mc_telemetry:
                    ok, reason = self._check_standing_posture_locked()
                    if not ok:
                        self.enable_locomotion = False
                        self._last_motion_status = f"rejected:{reason}"
                        if hasattr(self, "_sync_high_rate_safety_subs"):
                            self._sync_high_rate_safety_subs()
                        return False
        self.enable_locomotion = want
        if not self.enable_locomotion:
            self.stop_motion(reason="locomotion_locked")
        if hasattr(self, "_sync_high_rate_safety_subs"):
            self._sync_high_rate_safety_subs()
        if hasattr(self, "_publish_safety_gate_state"):
            self._publish_safety_gate_state()
        return self.enable_locomotion

    def set_gestures_enabled(self, enabled: bool) -> bool:
        self.enable_gestures = bool(enabled)
        return self.enable_gestures

    def set_unbounded_motion(self, enabled: bool) -> bool:
        self.unbounded_motion = bool(enabled)
        return self.unbounded_motion

    def set_auto_speaking_gestures(self, enabled: bool) -> bool:
        self.auto_speaking_gestures = bool(enabled)
        return self.auto_speaking_gestures

    def set_tts_engine_mode(self, mode: str) -> str:
        norm = str(mode or "cosyvoice_stream").strip().lower()
        if norm in VALID_TTS_ENGINE_MODES:
            self.tts_engine_mode = norm
        return self.tts_engine_mode

    def check_motion_safety(
        self,
        require_forward_clear: bool = False,
        *,
        require_left_clear: bool = False,
        require_right_clear: bool = False,
        require_live_lidar: bool = False,
    ) -> Tuple[bool, str]:
        """Enforce 4-layer safety guard + continuous 3-way LiDAR obstacle avoidance."""
        now_wall = time.time()
        now_mono = time.monotonic()
        with self._lock:
            if not self.enable_locomotion:
                return False, "locomotion_locked_safe_mode"
            if self._estop:
                return False, "estop_active"
            if self._alert_count > 0:
                return False, f"hardware_alerts_active({self._alert_count})"
            # Note: Live X2 Ultra STAND_DEFAULT reports fsm_state=4 (McFsmState.SAFE); do NOT reject
            # based on fsm_state=4. Safety is enforced by _estop, _alert_count, manual overrides,
            # and GESTURE_BLOCKED_MC_ACTIONS / MOTION_ALLOWED_MC_ACTIONS / GESTURE_ALLOWED_MC_ACTIONS.
            src_low = self._mc_input_source.strip().lower()
            if src_low in EXCLUSIVE_BLOCKED_INPUT_SOURCES or "vr" in src_low or "linkswarm" in src_low or "manual" in src_low:
                return False, f"mc_manual_input_source({self._mc_input_source})"
            if (now_mono - self._last_external_vel_mono) <= 2.0:
                return False, f"active_manual_override({self._last_external_vel_source or 'external'})"

            desc_up = self._mc_action_desc.strip().upper() or "UNKNOWN"
            act_val = int(self._mc_action_value)
            if (
                any(tok in desc_up for tok in _DANGEROUS_MC_ACTION_TOKENS)
                or (desc_up in GESTURE_BLOCKED_MC_ACTIONS and desc_up not in MOTION_ALLOWED_MC_ACTIONS)
                or (act_val != 0 and act_val in GESTURE_BLOCKED_MC_ACTION_VALUES and act_val not in MOTION_ALLOWED_MC_ACTION_VALUES)
            ):
                return False, f"blocked_mc_action({desc_up}:{act_val})"
            if desc_up not in MOTION_ALLOWED_MC_ACTIONS and act_val not in MOTION_ALLOWED_MC_ACTION_VALUES:
                return False, f"non_locomotion_mc_action({desc_up}:{act_val})"

            lidar = self._sensors['lidar']
            need_lidar = require_live_lidar or require_forward_clear or require_left_clear or require_right_clear
            distance, source = self._front_reading(now_mono)
            if self._aimdk_bound and need_lidar and not lidar.fresh(now_mono):
                reason, source = f"lidar_unavailable({lidar.error or 'stale'})", 'lidar'
            elif require_forward_clear and distance is not None and distance < FORWARD_OBSTACLE_BRAKE_M:
                reason = f"forward_obstacle_detected({distance:.2f}m)"
            elif require_left_clear and lidar.fresh(now_mono) and lidar.left is not None and lidar.left < LATERAL_OBSTACLE_BRAKE_M:
                reason, source = f"left_obstacle_detected({lidar.left:.2f}m)", 'lidar'
            elif require_right_clear and lidar.fresh(now_mono) and lidar.right is not None and lidar.right < LATERAL_OBSTACLE_BRAKE_M:
                reason, source = f"right_obstacle_detected({lidar.right:.2f}m)", 'lidar'
            else:
                return True, 'ok'
            self._last_safety_rejection = dict(ts=now_wall, reason=reason, source=source,
                sensors={k: v.snapshot(now_mono) for k, v in self._sensors.items()})
            if self.node is not None:
                self.node.get_logger().warn(f"{reason} source={source} {self._last_safety_rejection}", throttle_duration_sec=1.0)
            return False, f"{reason} source={source}"

    def _publish_velocity_cmd(self, vx: float, vy: float, wz: float, seq: int = 1) -> None:
        if not self._aimdk_bound or "velocity" not in self._pubs:
            return
        vel_cls = self._msg_types.get("McLocomotionVelocity")
        hdr_cls = self._msg_types.get("MessageHeader")
        if vel_cls is None or hdr_cls is None:
            return
        v = vel_cls()
        v.header = hdr_cls(stamp=self._now_time_msg(), frame_id="base_link", sequence=int(seq))
        v.source = MC_INPUT_SOURCE_NAME
        v.forward_velocity = float(vx)
        v.lateral_velocity = float(vy)
        v.angular_velocity = float(wz)
        self._pubs["velocity"].publish(v)

    def _publish_velocity_zero_burst(self, count: int = 3) -> None:
        if not self._aimdk_bound or "velocity" not in self._pubs:
            return
        for seq in range(max(1, int(count))):
            self._publish_velocity_cmd(0.0, 0.0, 0.0, seq=seq)
            if seq + 1 < count:
                _hal_sleep(0.02)

    def _set_mc_input_source_action(
        self,
        action_val: int,
        timeout_ms: int = MC_INPUT_SOURCE_TIMEOUT_MS,
    ) -> bool:
        if not self._aimdk_bound or "set_mc_input_source" not in self._srvs:
            return False
        srv_cls = self._srv_types.get("SetMcInputSource")
        act_cls = self._msg_types.get("McInputAction")
        src_cls = self._msg_types.get("McInputSource")
        if srv_cls is None or act_cls is None or src_cls is None:
            return False
        try:
            req = srv_cls.Request(
                request=self._make_common_request(),
                action=act_cls(value=int(action_val)),
                input_source=src_cls(
                    name=MC_INPUT_SOURCE_NAME,
                    priority=MC_INPUT_SOURCE_PRIORITY,
                    timeout=int(timeout_ms),
                ),
            )
            resp = self._call_service_sync("set_mc_input_source", req, timeout_s=0.5, spin_node=False)
            if resp is None:
                if self.node is not None:
                    self.node.get_logger().warn(
                        f"SetMcInputSource(action={action_val}, source={MC_INPUT_SOURCE_NAME}, "
                        f"priority={MC_INPUT_SOURCE_PRIORITY}, timeout={timeout_ms}) -> timeout/None"
                    )
                return False
            inner = getattr(resp, "response", resp)
            hdr = getattr(inner, "header", None)
            code = getattr(hdr, "code", getattr(inner, "code", None))
            st_obj = getattr(inner, "state", None)
            st_val = int(getattr(st_obj, "value", st_obj)) if st_obj is not None else 0
            msg_txt = str(getattr(inner, "message", "") or "")
            ok = (code is None or int(code) == 0) and (st_val != 2)
            if self.node is not None:
                if ok:
                    self.node.get_logger().info(
                        f"SetMcInputSource(action={action_val}, source={MC_INPUT_SOURCE_NAME}, "
                        f"priority={MC_INPUT_SOURCE_PRIORITY}, timeout={timeout_ms}) -> "
                        f"ok={ok}, code={code}, state={st_val}, msg={msg_txt}"
                    )
                else:
                    self.node.get_logger().warn(
                        f"SetMcInputSource(action={action_val}, source={MC_INPUT_SOURCE_NAME}, "
                        f"priority={MC_INPUT_SOURCE_PRIORITY}, timeout={timeout_ms}) -> "
                        f"ok={ok}, code={code}, state={st_val}, msg={msg_txt}"
                    )
            return ok
        except Exception as exc:
            if self.node is not None:
                self.node.get_logger().warn(
                    f"SetMcInputSource(action={action_val}) failed with exception: {exc}"
                )
            return False

    def _cancel_warm_release_locked(self) -> None:
        tmr = self._motion_warm_timer
        self._motion_warm_timer = None
        if tmr is not None:
            try:
                tmr.cancel()
            except Exception:
                pass

    def _schedule_warm_input_release(self, my_epoch: int) -> None:
        """Keep 'interaction' input source warm briefly after normal motion completion for fluid back-to-back voice moves."""
        self._publish_velocity_zero_burst(3)
        with self._lock:
            self._cancel_warm_release_locked()
            self._motion_input_warm = True

            def _expire() -> None:
                with self._lock:
                    if self._motion_epoch != my_epoch or self._motion_active or self._teleop_active:
                        return
                    self._motion_warm_timer = None
                    was_warm = self._motion_input_warm
                    self._motion_input_warm = False
                if was_warm:
                    self._disable_motion_input_source()

            tmr = threading.Timer(MOTION_WARM_HOLD_S, _expire)
            tmr.daemon = True
            self._motion_warm_timer = tmr
            tmr.start()

    def _enable_motion_input_source(self) -> bool:
        with self._lock:
            self._cancel_warm_release_locked()
            if self._motion_input_warm:
                return True
        # soc0 mc pre-registers 'interaction' (priority=50, timeout=1000) at boot;
        # ENABLE(2001) directly first, and fall back to ADD(1001) -> ENABLE(2001) only if unregistered.
        if self._set_mc_input_source_action(2001, timeout_ms=MC_INPUT_SOURCE_TIMEOUT_MS):
            with self._lock:
                self._motion_input_warm = True
            return True
        if self._set_mc_input_source_action(1001, timeout_ms=MC_INPUT_SOURCE_TIMEOUT_MS):
            if self._set_mc_input_source_action(2001, timeout_ms=MC_INPUT_SOURCE_TIMEOUT_MS):
                with self._lock:
                    self._motion_input_warm = True
                return True
        return False

    def _disable_motion_input_source(self) -> None:
        with self._lock:
            self._cancel_warm_release_locked()
            self._motion_input_warm = False
        self._publish_velocity_zero_burst(3)
        self._set_mc_input_source_action(2002, timeout_ms=MC_INPUT_SOURCE_TIMEOUT_MS)

    def _prepare_for_locomotion(
        self,
        *,
        cancel_ev: Optional[threading.Event] = None,
        timeout_s: float = PRE_MOTION_WAIST_IDLE_TIMEOUT_S,
    ) -> Tuple[bool, str]:
        """Ensure upper-body WaistOnlyController is IDLE, enable interaction input, and exit STAND_DEFAULT(200)."""
        if self._aimdk_bound:
            with self._lock:
                should_stop_gesture = bool(
                    self._mc_motion_player_state in (1, 2, 3) or self._auto_owner
                )
            if should_stop_gesture and hasattr(self, "stop_gesture"):
                try:
                    self.stop_gesture("pre_locomotion")
                except Exception:
                    pass
            deadline = time.monotonic() + max(0.2, float(timeout_s))
            while not self._stop_event.is_set() and not self._estop:
                if cancel_ev is not None and cancel_ev.is_set():
                    return False, "preempted"
                now_wall = time.time()
                with self._lock:
                    if self._mc_motion_player_state == 4:
                        return False, 'waist_motion_error'
                    # Expire stale waiting_idle/auto_owner flags if MC already settled to 0 or >1.5s elapsed
                    if self._gesture_finish.get("waiting_idle") and (
                        self._mc_motion_player_state == 0
                        or (now_wall - float(self._gesture_finish.get("ts", 0.0))) >= 1.5
                    ):
                        self._gesture_finish["waiting_idle"] = False
                    if self._auto_owner and self._mc_motion_player_state == 0 and (now_wall - float(self._last_mc_ts or now_wall)) < 1.0:
                        self._auto_owner = None
                    player_busy = (self._mc_motion_player_state != 0 or bool(self._auto_owner)
                                   or self._gesture_finish.get('waiting_idle', False))
                if not player_busy:
                    break
                if time.monotonic() >= deadline:
                    if self.node is not None:
                        self.node.get_logger().warn("WaistOnlyController still playing preset motion; aborted walk")
                    return False, "waist_motion_busy_timeout"
                _hal_sleep(0.05)

        if not self._enable_motion_input_source():
            if self._aimdk_bound:
                return False, "input_source_enable_failed"
            return True, "ok"

        with self._lock:
            act_val = int(self._mc_action_value)
            desc_up = self._mc_action_desc.strip().upper()
            in_stand = (act_val == 200 or desc_up == "STAND_DEFAULT")
            has_set_action = "set_mc_action" in self._srvs
        if self._aimdk_bound and in_stand and has_set_action:
            try:
                act_srv = self._srv_types["SetMcAction"]
                cmd_cls = self._msg_types["McActionCommand"]
                act_cls = self._msg_types["McAction"]
                hdr_cls = self._msg_types["RequestHeader"]
                req = act_srv.Request(
                    header=hdr_cls(stamp=self._now_time_msg()),
                    source=MC_INPUT_SOURCE_NAME,
                    command=cmd_cls(action=act_cls(value=300), action_desc="LOCOMOTION_DEFAULT"),
                )
                self._call_service_sync("set_mc_action", req, timeout_s=0.4, spin_node=False)
            except Exception as exc:
                if self.node is not None:
                    self.node.get_logger().warn(f"Pre-walk LOCOMOTION_DEFAULT(300) request failed: {exc}")
        return True, "ok"

    def stop_teleop(self, reason: str = "teleop_stop") -> bool:
        with self._lock:
            was_active = self._teleop_active
            held = self._teleop_holds_input
            self._teleop_epoch += 1
            self._teleop_active = False
            self._teleop_holds_input = False
            self._teleop_vel = (0.0, 0.0, 0.0)
            self._teleop_deadline_mono = 0.0
            if was_active or held:
                self._last_motion_end_mono = time.monotonic()
                self._last_motion_status = f"stopped:{reason}"
        if was_active or held:
            self._disable_motion_input_source()
        return True

    def _teleop_watchdog_loop(self, my_epoch: int) -> None:
        seq = 1
        while True:
            _hal_sleep(0.05)
            with self._lock:
                if self._teleop_epoch != my_epoch or not self._teleop_active:
                    return
                vx, vy, wz = self._teleop_vel
                deadline = self._teleop_deadline_mono
            if time.monotonic() > deadline:
                self.stop_teleop("teleop_watchdog_expired")
                return
            safe, safe_reason = self.check_motion_safety(
                require_forward_clear=(vx > 0.02),
                require_left_clear=(vy > 0.02),
                require_right_clear=(vy < -0.02),
                require_live_lidar=(vx > 0.02 and self._lidar_sub_bound),
            )
            if not safe:
                self.stop_teleop(safe_reason)
                return
            seq += 1
            self._publish_velocity_cmd(vx, vy, wz, seq=seq)

    def set_teleop_velocity(
        self,
        vx_mps: float,
        vy_mps: float,
        wz_rps: float,
        timeout_s: float = 0.4,
    ) -> Dict[str, Any]:
        vx = round(max(-0.20, min(0.35, float(vx_mps))), 3)
        vy = round(max(-0.15, min(0.15, float(vy_mps))), 3)
        wz = round(max(-0.30, min(0.30, float(wz_rps))), 3)
        tout = max(0.15, min(0.50, float(timeout_s)))

        if abs(vx) < 1e-3 and abs(vy) < 1e-3 and abs(wz) < 1e-3:
            self.stop_teleop("zero_vel")
            return {
                "success": True,
                "vx_mps": 0.0,
                "vy_mps": 0.0,
                "wz_rps": 0.0,
                "teleop_active": False,
                "message": "遥控速度已归零",
            }

        safe, safe_reason = self.check_motion_safety(
            require_forward_clear=(vx > 0.02),
            require_left_clear=(vy > 0.02),
            require_right_clear=(vy < -0.02),
            require_live_lidar=(vx > 0.02 and self._lidar_sub_bound),
        )
        if not safe:
            self.stop_teleop(safe_reason)
            return {
                "success": False,
                "reason": safe_reason,
                "teleop_active": False,
                "message": f"遥控被安全守卫拒绝：{safe_reason}",
            }

        with self._lock:
            if self._motion_active:
                self._motion_epoch += 1
                self._motion_active = False
                self._motion_cancel.set()
            need_enable = not self._teleop_holds_input
            self._teleop_epoch += 1
            my_epoch = self._teleop_epoch

        if need_enable:
            enable_ok, enable_err = self._prepare_for_locomotion()
            if self._aimdk_bound and not enable_ok:
                return {
                    "success": False,
                    "reason": enable_err,
                    "teleop_active": False,
                    "message": f"MC 运动前准备失败 ({enable_err})，无法启动遥控。",
                }

        with self._lock:
            self._teleop_holds_input = True
            self._teleop_active = True
            self._teleop_vel = (vx, vy, wz)
            self._teleop_deadline_mono = time.monotonic() + tout
            self._last_motion_status = f"teleop(vx={vx:+.2f},vy={vy:+.2f},wz={wz:+.2f})"
            start_worker = self._teleop_thread is None or not self._teleop_thread.is_alive()

        self._publish_velocity_cmd(vx, vy, wz, seq=1)
        if start_worker:
            t = threading.Thread(target=self._teleop_watchdog_loop, args=(my_epoch,), daemon=True)
            with self._lock:
                self._teleop_thread = t
            t.start()

        return {
            "success": True,
            "vx_mps": vx,
            "vy_mps": vy,
            "wz_rps": wz,
            "timeout_s": round(tout, 2),
            "teleop_active": True,
            "message": "已下发受限连续遥控速度",
        }

    def stop_motion(self, reason: str = "operator_stop") -> bool:
        with self._lock:
            was_moving = bool(self._motion_active or self._teleop_active or self._teleop_holds_input)
            self._motion_epoch += 1
            self._motion_active = False
            self._teleop_epoch += 1
            self._teleop_active = False
            self._teleop_holds_input = False
            self._teleop_vel = (0.0, 0.0, 0.0)
            self._teleop_deadline_mono = 0.0
            if was_moving:
                self._last_motion_end_mono = time.monotonic()
            self._last_motion_status = f"stopped:{reason}"
            self._motion_cancel.set()
        self._disable_motion_input_source()
        return True

    def _run_motion_sequence(
        self,
        *,
        my_epoch: int,
        steps: List[Tuple[float, float, float, float]],
        release_immediately: bool = False,
    ) -> Dict[str, Any]:
        last_res: Dict[str, Any] = {"success": True, "reason": "completed", "status": "completed"}
        enable_ok, enable_err = self._prepare_for_locomotion(cancel_ev=self._motion_cancel)
        if self._aimdk_bound and not enable_ok:
            last_res = {
                "success": False,
                "reason": enable_err,
                "status": f"aborted:{enable_err}",
            }
            with self._lock:
                if self._motion_epoch == my_epoch:
                    self._motion_active = False
                    self._last_motion_end_mono = time.monotonic()
                    self._last_motion_status = last_res["status"]
            return last_res
        try:
            for dx_m, dy_m, angle_rad, max_dur_s in steps:
                res = self._run_velocity_loop(
                    my_epoch=my_epoch,
                    dx_m=dx_m,
                    dy_m=dy_m,
                    angle_rad=angle_rad,
                    max_duration_s=max_dur_s,
                    manage_lifecycle=False,
                )
                last_res = res
                if not res.get("success"):
                    return res
        finally:
            with self._lock:
                is_owner = self._motion_epoch == my_epoch
            if is_owner:
                if last_res.get("success") and not release_immediately:
                    self._schedule_warm_input_release(my_epoch)
                else:
                    self._disable_motion_input_source()
                with self._lock:
                    if self._motion_epoch == my_epoch:
                        self._motion_active = False
                        self._last_motion_end_mono = time.monotonic()
                        self._last_motion_status = str(last_res.get("status") or "completed")
        return last_res

    def _run_velocity_loop(
        self,
        *,
        my_epoch: int,
        dx_m: float,
        dy_m: float,
        angle_rad: float,
        max_duration_s: float,
        manage_lifecycle: bool = True,
        release_immediately: bool = False,
    ) -> Dict[str, Any]:
        require_fwd = dx_m > 0.02
        require_left = dy_m > 0.02
        require_right = dy_m < -0.02
        require_live_lidar = bool(require_fwd and (abs(dx_m) > MAX_DX_M or self._lidar_sub_bound))
        start_pose = Pose2D(self._current_pose.x, self._current_pose.y, self._current_pose.yaw)
        odom_source = self._odom_source
        odom_fresh = 0 <= time.time() - self._last_odom_ts <= 1.0
        target_dist = math.hypot(dx_m, dy_m)
        est_x = 0.0
        est_y = 0.0
        est_yaw = 0.0
        dt = 0.05
        deadline = time.monotonic() + max_duration_s
        final_reason = "completed"
        success = True
        vel_pub_count = 0

        if self._aimdk_bound and not odom_fresh:
            enable_ok, enable_err = False, 'odometry_unavailable'
        elif manage_lifecycle:
            enable_ok, enable_err = self._prepare_for_locomotion(cancel_ev=self._motion_cancel)
        else:
            enable_ok, enable_err = True, "ok"
        if self.node is not None:
            self.node.get_logger().info(
                f"Micro-motion loop start: epoch={my_epoch} dx={dx_m:.2f}m dy={dy_m:.2f}m "
                f"angle={math.degrees(angle_rad):.1f}deg odom_fresh={odom_fresh} input_enable_ok={enable_ok}"
            )
        if self._aimdk_bound and manage_lifecycle and not enable_ok:
            with self._lock:
                if self._motion_epoch == my_epoch:
                    self._motion_active = False
                    self._last_motion_end_mono = time.monotonic()
                    self._last_motion_status = f"aborted:{enable_err}"
            return {
                "success": False,
                "reason": enable_err,
                "status": f"aborted:{enable_err}",
            }
        try:
            while time.monotonic() < deadline:
                with self._lock:
                    if self._motion_epoch != my_epoch or self._motion_cancel.is_set():
                        final_reason = "preempted"
                        success = False
                        break
                    cur_pose = Pose2D(self._current_pose.x, self._current_pose.y, self._current_pose.yaw)
                    odom_ok_now = self._odom_source == odom_source and 0 <= time.time() - self._last_odom_ts <= 1.0

                safe, safe_reason = self.check_motion_safety(
                    require_forward_clear=require_fwd,
                    require_left_clear=require_left,
                    require_right_clear=require_right,
                    require_live_lidar=require_live_lidar,
                )
                if not safe:
                    final_reason = safe_reason
                    success = False
                    break

                if odom_fresh and odom_ok_now:
                    d_yaw_prog = _wrap_angle_rad(cur_pose.yaw - start_pose.yaw)
                    dx_w = cur_pose.x - start_pose.x
                    dy_w = cur_pose.y - start_pose.y
                    c0, s0 = math.cos(start_pose.yaw), math.sin(start_pose.yaw)
                    prog_x = c0 * dx_w + s0 * dy_w
                    prog_y = -s0 * dx_w + c0 * dy_w
                elif self._aimdk_bound:
                    final_reason, success = 'odometry_lost_or_source_changed', False
                    break
                else:
                    prog_x, prog_y, d_yaw_prog = est_x, est_y, est_yaw

                rem_x = dx_m - prog_x
                rem_y = dy_m - prog_y
                rem_yaw = _wrap_angle_rad(angle_rad - d_yaw_prog) if abs(angle_rad) > 1e-4 else 0.0

                pos_done = abs(target_dist) <= 0.05 or (
                    math.hypot(prog_x, prog_y) >= max(0.0, target_dist - 0.05)
                    and (rem_x * dx_m + rem_y * dy_m) <= 0.02
                )
                yaw_done = abs(angle_rad) <= math.radians(3.0) or abs(rem_yaw) <= math.radians(3.0)
                if pos_done and yaw_done:
                    break

                eff_fwd_max = MAX_LINEAR_MPS
                if require_fwd:
                    with self._lock:
                        f_obs, _ = self._front_reading(time.monotonic())
                    if f_obs is not None and FORWARD_OBSTACLE_BRAKE_M <= f_obs < FORWARD_OBSTACLE_SLOWDOWN_M:
                        ratio = (f_obs - FORWARD_OBSTACLE_BRAKE_M) / max(0.05, FORWARD_OBSTACLE_SLOWDOWN_M - FORWARD_OBSTACLE_BRAKE_M)
                        eff_fwd_max = max(0.08, 0.08 + ratio * (MAX_LINEAR_MPS - 0.08))

                vx = 0.0 if pos_done else max(-MAX_LINEAR_MPS, min(eff_fwd_max, rem_x * 1.6))
                vy = 0.0 if pos_done else max(-MAX_LINEAR_MPS, min(MAX_LINEAR_MPS, rem_y * 1.6))
                vw = 0.0 if yaw_done else max(-MAX_ANGULAR_RAD_S, min(MAX_ANGULAR_RAD_S, rem_yaw * 1.4))
                # Ensure minimum smooth crawl velocity outside deadband
                if abs(vx) < 0.08 and abs(rem_x) > 0.05:
                    vx = math.copysign(0.08, rem_x)
                if abs(vy) < 0.08 and abs(rem_y) > 0.05:
                    vy = math.copysign(0.08, rem_y)
                if abs(vw) < 0.14 and abs(rem_yaw) > math.radians(3.0):
                    vw = math.copysign(0.14, rem_yaw)

                if self._aimdk_bound and "velocity" in self._pubs:
                    vel_pub_count += 1
                    self._publish_velocity_cmd(vx, vy, vw, seq=vel_pub_count)

                if not self._aimdk_bound:
                    est_x += vx * dt
                    est_y += vy * dt
                    est_yaw += vw * dt
                _hal_sleep(dt)
            else:
                final_reason = "watchdog_timeout"
                success = False
        finally:
            if manage_lifecycle:
                with self._lock:
                    is_owner = self._motion_epoch == my_epoch
                if is_owner:
                    if success and not release_immediately:
                        self._schedule_warm_input_release(my_epoch)
                    else:
                        self._disable_motion_input_source()
                    with self._lock:
                        if self._motion_epoch == my_epoch:
                            self._motion_active = False
                            self._last_motion_end_mono = time.monotonic()
                            self._last_motion_status = f"{'completed' if success else 'aborted'}:{final_reason}"
            else:
                self._publish_velocity_zero_burst(1)
            if self.node is not None:
                self.node.get_logger().info(
                    f"Micro-motion loop end: epoch={my_epoch} success={success} reason={final_reason} "
                    f"vel_pub_count={vel_pub_count} est=({est_x:.2f},{est_y:.2f},{math.degrees(est_yaw):.1f}deg)"
                )

        return {
            "success": success,
            "reason": final_reason,
            "status": f"{'completed' if success else 'aborted'}:{final_reason}",
            "task_id": my_epoch,
        }

    def _check_odometry_fresh_for_motion(self) -> Tuple[bool, str]:
        """Require fresh local/SLAM odometry before admitting closed-loop micro-motion on real hardware."""
        if not self._aimdk_bound:
            return True, "ok"
        with self._lock:
            age = time.time() - float(self._last_odom_ts or 0.0)
        if 0.0 <= age <= 1.0:
            return True, "ok"
        return False, "odometry_unavailable"

    def approach_relative(self, angle_deg: float, dx_m: float, blocking: bool = False) -> Dict[str, Any]:
        """Turn toward target bearing first, then translate forward sequentially in one safe epoch."""
        max_turn = UNBOUNDED_MAX_TURN_DEG if self.unbounded_motion else MAX_TURN_DEG
        max_dx = UNBOUNDED_MAX_DX_M if self.unbounded_motion else MAX_DX_M
        clamped_deg = max(-max_turn, min(max_turn, float(angle_deg)))
        dx = max(0.0, min(max_dx, float(dx_m)))
        safe, reason = self.check_motion_safety(
            require_forward_clear=(dx > 0.02),
            require_live_lidar=(dx > 0.02 and (dx > MAX_DX_M or self._lidar_sub_bound)),
        )
        if not safe:
            with self._lock:
                self._last_motion_status = f"rejected:{reason}"
            return {
                "success": False,
                "status": "rejected",
                "reason": reason,
                "angle_deg": round(clamped_deg, 1),
                "dx_m": round(dx, 2),
                "message": f"安全守卫拒绝靠近物体：{reason}",
            }
        odom_ok, odom_reason = self._check_odometry_fresh_for_motion()
        if not odom_ok:
            with self._lock:
                self._last_motion_status = f"rejected:{odom_reason}"
            return {
                "success": False,
                "status": "rejected",
                "reason": odom_reason,
                "angle_deg": round(clamped_deg, 1),
                "dx_m": round(dx, 2),
                "message": "当前里程计未就绪（请先启动局部里程计/定位或检查雷达链路），拒绝靠近。",
            }

        turn_dur = min(30.0, max(MAX_TURN_DURATION_S, abs(clamped_deg) / 14.0 + 2.5))
        move_dur = min(90.0, max(MAX_MOVE_DURATION_S, abs(dx) / 0.16 + 3.0))
        steps: List[Tuple[float, float, float, float]] = []
        if abs(clamped_deg) > 3.0:
            steps.append((0.0, 0.0, math.radians(clamped_deg), turn_dur))
        if dx >= 0.08:
            steps.append((dx, 0.0, 0.0, move_dur))
        if not steps:
            return {"success": True, "angle_deg": round(clamped_deg, 1), "dx_m": 0.0, "message": "已正对目标且位于安全距离内。"}

        with self._lock:
            self._motion_epoch += 1
            my_epoch = self._motion_epoch
            self._motion_active = True
            self._motion_cancel.clear()
            self._last_motion_status = f"running:approach(angle={clamped_deg:+.1f}deg,dx={dx:+.2f}m)"
            self._motion_history.append({"type": "approach_relative", "angle_deg": round(clamped_deg, 1), "dx_m": round(dx, 2)})
            if len(self._motion_history) > MAX_AUDIT_HISTORY:
                self._motion_history = self._motion_history[-MAX_AUDIT_HISTORY:]

        if blocking:
            res = self._run_motion_sequence(my_epoch=my_epoch, steps=steps, release_immediately=True)
            return {**res, "angle_deg": round(clamped_deg, 1), "dx_m": round(dx, 2)}

        t = threading.Thread(
            target=self._run_motion_sequence,
            kwargs={"my_epoch": my_epoch, "steps": steps},
            daemon=True,
        )
        t.start()
        return {
            "success": True,
            "status": "accepted", "task_id": my_epoch,
            "angle_deg": round(clamped_deg, 1),
            "dx_m": round(dx, 2),
            "message": f"正在转向 {round(clamped_deg, 1)} 度并安全靠近 {round(dx, 2)} 米。",
        }

    def turn_body(self, angle_deg: float, blocking: bool = False) -> Dict[str, Any]:
        max_turn = UNBOUNDED_MAX_TURN_DEG if self.unbounded_motion else MAX_TURN_DEG
        clamped_deg = max(-max_turn, min(max_turn, float(angle_deg)))
        safe, reason = self.check_motion_safety(require_forward_clear=False)
        if not safe:
            with self._lock:
                self._last_motion_status = f"rejected:{reason}"
            return {"success": False, "status": "rejected", "reason": reason, "angle_deg": round(clamped_deg, 1), "message": f"安全守卫拒绝转向：{reason}"}
        odom_ok, odom_reason = self._check_odometry_fresh_for_motion()
        if not odom_ok:
            with self._lock:
                self._last_motion_status = f"rejected:{odom_reason}"
            return {"success": False, "status": "rejected", "reason": odom_reason, "angle_deg": round(clamped_deg, 1), "message": "当前里程计未就绪（请先启动局部里程计/定位或检查雷达链路），拒绝转向。"}

        turn_dur = min(30.0, max(MAX_TURN_DURATION_S, abs(clamped_deg) / 14.0 + 2.5))
        with self._lock:
            self._motion_epoch += 1
            my_epoch = self._motion_epoch
            self._motion_active = True
            self._motion_cancel.clear()
            self._last_motion_status = f"running:turn_body({clamped_deg:+.1f}deg)"
            self._motion_history.append({"type": "turn_body", "angle_deg": round(clamped_deg, 1)})
            if len(self._motion_history) > MAX_AUDIT_HISTORY:
                self._motion_history = self._motion_history[-MAX_AUDIT_HISTORY:]

        if blocking:
            res = self._run_velocity_loop(
                my_epoch=my_epoch,
                dx_m=0.0,
                dy_m=0.0,
                angle_rad=math.radians(clamped_deg),
                max_duration_s=turn_dur,
                release_immediately=True,
            )
            return {**res, "angle_deg": round(clamped_deg, 1), "message": f"已原地转向 {round(clamped_deg, 1)} 度。" if res["success"] else f"转向中止：{res['reason']}"}

        t = threading.Thread(
            target=self._run_velocity_loop,
            kwargs={
                "my_epoch": my_epoch,
                "dx_m": 0.0,
                "dy_m": 0.0,
                "angle_rad": math.radians(clamped_deg),
                "max_duration_s": turn_dur,
            },
            daemon=True,
        )
        t.start()
        return {"success": True, "status": "accepted", "task_id": my_epoch, "angle_deg": round(clamped_deg, 1), "message": "转向请求已受理。"}

    def move_relative(self, dx_m: float, dy_m: float = 0.0, blocking: bool = False) -> Dict[str, Any]:
        min_dx = UNBOUNDED_MIN_DX_M if self.unbounded_motion else MIN_DX_M
        max_dx = UNBOUNDED_MAX_DX_M if self.unbounded_motion else MAX_DX_M
        max_dy = UNBOUNDED_MAX_DY_M if self.unbounded_motion else MAX_DY_M
        dx = max(min_dx, min(max_dx, float(dx_m)))
        dy = max(-max_dy, min(max_dy, float(dy_m)))
        safe, reason = self.check_motion_safety(
            require_forward_clear=(dx > 0.02),
            require_left_clear=(dy > 0.02),
            require_right_clear=(dy < -0.02),
            require_live_lidar=(dx > 0.02 and (dx > MAX_DX_M or self._lidar_sub_bound)),
        )
        if not safe:
            with self._lock:
                self._last_motion_status = f"rejected:{reason}"
            return {"success": False, "status": "rejected", "reason": reason, "dx_m": round(dx, 2), "dy_m": round(dy, 2), "message": f"安全守卫拒绝移动：{reason}"}
        odom_ok, odom_reason = self._check_odometry_fresh_for_motion()
        if not odom_ok:
            with self._lock:
                self._last_motion_status = f"rejected:{odom_reason}"
            return {"success": False, "status": "rejected", "reason": odom_reason, "dx_m": round(dx, 2), "dy_m": round(dy, 2), "message": "当前里程计未就绪（请先启动局部里程计/定位或检查雷达链路），拒绝移动。"}

        dist = math.hypot(dx, dy)
        move_dur = min(90.0, max(MAX_MOVE_DURATION_S, dist / 0.16 + 3.0))
        with self._lock:
            self._motion_epoch += 1
            my_epoch = self._motion_epoch
            self._motion_active = True
            self._motion_cancel.clear()
            self._last_motion_status = f"running:move_relative(dx={dx:+.2f},dy={dy:+.2f})"
            self._motion_history.append({"type": "move_relative", "dx_m": round(dx, 2), "dy_m": round(dy, 2), "unbounded": self.unbounded_motion})
            if len(self._motion_history) > MAX_AUDIT_HISTORY:
                self._motion_history = self._motion_history[-MAX_AUDIT_HISTORY:]

        if blocking:
            res = self._run_velocity_loop(
                my_epoch=my_epoch,
                dx_m=dx,
                dy_m=dy,
                angle_rad=0.0,
                max_duration_s=move_dur,
                release_immediately=True,
            )
            return {
                **res,
                "dx_m": round(dx, 2),
                "dy_m": round(dy, 2),
                "unbounded_motion": self.unbounded_motion,
                "message": "已完成安全避障移动。" if res["success"] else f"移动中止：{res['reason']}",
            }

        t = threading.Thread(
            target=self._run_velocity_loop,
            kwargs={
                "my_epoch": my_epoch,
                "dx_m": dx,
                "dy_m": dy,
                "angle_rad": 0.0,
                "max_duration_s": move_dur,
            },
            daemon=True,
        )
        t.start()
        return {
            "success": True,
            "status": "accepted", "task_id": my_epoch,
            "dx_m": round(dx, 2),
            "dy_m": round(dy, 2),
            "unbounded_motion": self.unbounded_motion,
            "message": "微动请求已受理。",
        }
