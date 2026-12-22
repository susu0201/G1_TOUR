"""Upper-body gesture RPC and head facial expression mixin for AimDKX2HAL."""

from __future__ import annotations

import os
import random
import time
from typing import Any, Optional, Tuple

from .gesture_catalog import (
    AUTO_SPEAKING_AREAS,
    _CN_GESTURE_PHRASE_RULES,
    DEFAULT_EMOJI_PRIORITY,
    EXPRESSION_EMOJI_MAP,
    GESTURE_ALIAS_MAP,
    GESTURE_FALLBACK_AREAS,
    GESTURE_PRESET_MAP,
    SHORT_SPEAKING_AREAS,
    SPEAKING_RANDOM_AREAS,
    SPEAKING_RANDOM_MOTION_ID,
    SPEECH_BOUND_GESTURE_IDS,
    resolve_gesture_id,
)
from .hal_constants import (
    _DANGEROUS_MC_ACTION_TOKENS,
    _hal_sleep,
    EXCLUSIVE_BLOCKED_INPUT_SOURCES,
    GESTURE_ALLOWED_MC_ACTION_VALUES,
    GESTURE_ALLOWED_MC_ACTIONS,
    GESTURE_BLOCKED_MC_ACTION_VALUES,
    GESTURE_BLOCKED_MC_ACTIONS,
    GESTURE_STATIONARY_LOCO_ACTIONS,
    GESTURE_STATIONARY_LOCO_VALUES,
    MAX_AUDIT_HISTORY,
)


class AimDKGestureMixin:
    """Preset/custom gesture safety gate, MC settle wait, and head expression control."""

    @staticmethod
    def _extract_task_state_value(resp: Any) -> int:
        """Extract CommonState integer from GetMcPresetMotionState.Response (nested response.state.value)."""
        if resp is None:
            return 0
        inner = getattr(resp, "response", None)
        if inner is not None:
            inner_val = getattr(getattr(inner, "state", None), "value", None)
            if isinstance(inner_val, int):
                return int(inner_val)
        top_val = getattr(getattr(resp, "state", None), "value", None)
        return int(top_val) if isinstance(top_val, int) else 0

    def check_gesture_safety(
        self,
        now_mono: Optional[float] = None,
        *,
        control_area: int = 2,
        force_interrupt: bool = False,
    ) -> Tuple[bool, str]:
        """Enforce AimDK standing/stationary-locomotion whitelist, estop/alert/manual locks, and cooldown."""
        now = float(now_mono) if now_mono is not None else time.monotonic()
        with self._lock:
            if self._estop:
                return False, "estop_active"
            if self._motion_active or self._teleop_active:
                return False, "motion_active"
            if self._alert_count > 0:
                return False, f"hardware_alerts_active({self._alert_count})"
            # Note: Live X2 Ultra STAND_DEFAULT reports fsm_state=4 (McFsmState.SAFE); do NOT reject
            # based on fsm_state=4. Safety is enforced by _estop, _alert_count, manual overrides,
            # and GESTURE_BLOCKED_MC_ACTIONS / MOTION_ALLOWED_MC_ACTIONS / GESTURE_ALLOWED_MC_ACTIONS.
            src_low = self._mc_input_source.strip().lower()
            if src_low in EXCLUSIVE_BLOCKED_INPUT_SOURCES or "vr" in src_low or "linkswarm" in src_low or "manual" in src_low:
                return False, f"mc_manual_input_source({self._mc_input_source})"

            desc_up = self._mc_action_desc.strip().upper() or "UNKNOWN"
            act_val = int(self._mc_action_value)
            if (
                any(tok in desc_up for tok in _DANGEROUS_MC_ACTION_TOKENS)
                or desc_up in GESTURE_BLOCKED_MC_ACTIONS
                or (act_val != 0 and act_val in GESTURE_BLOCKED_MC_ACTION_VALUES)
            ):
                return False, f"blocked_mc_action({desc_up}:{act_val})"

            is_standing = (desc_up in GESTURE_ALLOWED_MC_ACTIONS) or (act_val in GESTURE_ALLOWED_MC_ACTION_VALUES)
            is_stationary_loco = (
                (desc_up in GESTURE_STATIONARY_LOCO_ACTIONS or act_val in GESTURE_STATIONARY_LOCO_VALUES)
                and not self._motion_active
                and not self._teleop_active
                and (now - self._last_external_vel_mono) > 1.5
                and (int(control_area) in (1, 2, 3, 4, 8, 11) or 21 <= int(control_area) <= 48)
            )
            if not is_standing and not is_stationary_loco:
                return False, f"non_standing_mc_action({desc_up}:{act_val})"

            elapsed = now - self._last_gesture_ts
            eff_cooldown = min(self.gesture_cooldown_s, 0.20) if force_interrupt else self.gesture_cooldown_s
            if eff_cooldown > 0.0 and elapsed < eff_cooldown:
                rem = round(eff_cooldown - elapsed, 2)
                return False, f"gesture_cooldown_active(remaining={rem}s)"

            bound = self._aimdk_bound
            last_task_id = self._last_gesture_task_id
            mc_player_busy = self._mc_motion_player_state in (1, 2)

        if not force_interrupt and mc_player_busy:
            return False, f"preset_motion_busy(player_state={self._mc_motion_player_state})"

        if not force_interrupt and bound and last_task_id > 0 and elapsed < 6.0 and "get_preset_motion_state" in self._srvs:
            try:
                srv_cls = self._srv_types.get("GetMcPresetMotionState")
                req_cls = self._msg_types.get("CommonTaskRequest")
                if srv_cls is not None:
                    req = srv_cls.Request()
                    if req_cls is not None and hasattr(req, "request"):
                        req.request = req_cls(header=self._msg_types["RequestHeader"](), task_id=last_task_id)
                    elif hasattr(req, "task_id"):
                        req.task_id = last_task_id
                    resp = self._call_service_sync("get_preset_motion_state", req, timeout_s=0.12, spin_node=False)
                    st_val = self._extract_task_state_value(resp)
                    if st_val == 6:
                        return False, "preset_motion_in_manual(6)"
                    if st_val in (200, 300, 400):
                        return False, f"preset_motion_busy(state={st_val})"
            except Exception:
                pass
        return True, "ok"

    def _settle_to_stand_for_gesture(self, timeout_s: float = 1.6) -> bool:
        """OpenLoong-style pre-gesture settle: drop stationary LOCOMOTION_DEFAULT(300) -> STAND_DEFAULT(200)."""
        with self._lock:
            if not self._aimdk_bound or self._estop or self._motion_active or self._teleop_active:
                return False
            desc_up = self._mc_action_desc.strip().upper() or "UNKNOWN"
            act_val = int(self._mc_action_value)
            in_loco = (desc_up in GESTURE_STATIONARY_LOCO_ACTIONS) or (act_val in GESTURE_STATIONARY_LOCO_VALUES)
            warm_held = bool(self._motion_input_warm)
        if not in_loco:
            return True
        if "set_mc_action" not in self._srvs:
            return False
        if warm_held:
            self._disable_motion_input_source()
        else:
            self._publish_velocity_zero_burst(2)
        try:
            act_srv = self._srv_types["SetMcAction"]
            cmd_cls = self._msg_types["McActionCommand"]
            act_cls = self._msg_types["McAction"]
            hdr_cls = self._msg_types["RequestHeader"]
            req = act_srv.Request(
                header=hdr_cls(stamp=self._now_time_msg()),
                source="interaction",
                command=cmd_cls(action=act_cls(value=200), action_desc="STAND_DEFAULT"),
            )
            resp = self._call_service_sync("set_mc_action", req, timeout_s=0.6, spin_node=False)
            if resp is None:
                self._call_service_async("set_mc_action", req)
        except Exception as exc:
            if self.node is not None:
                self.node.get_logger().warn(f"Pre-gesture settle STAND_DEFAULT(200) call failed: {exc}")
            return False
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        while time.monotonic() < deadline and not self._stop_event.is_set() and not self._estop:
            with self._lock:
                cur_desc = self._mc_action_desc.strip().upper() or "UNKNOWN"
                cur_val = int(self._mc_action_value)
            if (cur_desc in GESTURE_ALLOWED_MC_ACTIONS) or (cur_val in GESTURE_ALLOWED_MC_ACTION_VALUES):
                return True
            _hal_sleep(0.05)
        return False

    def _neutral_dispatch(self, task_id: int, area: int, *, allow_during_motion: bool = False) -> Optional[bool]:
        """Dispatch STAND_DEFAULT(200) (plus optional X2_NEUTRAL_GESTURE_MOTION=3028 interrupt when ending 6001 clips)."""
        if (
            not self._aimdk_bound
            or "set_mc_action" not in self._srvs
            or (self._motion_active and not allow_during_motion)
            or self._teleop_active
            or self._estop
            or (self._nav_status.state in ("NAVIGATING", "RETURNING", "YIELDING_CROWD") and not allow_during_motion)
        ):
            return None
        act_srv = self._srv_types.get("SetMcAction")
        cmd_cls = self._msg_types.get("McActionCommand")
        act_cls = self._msg_types.get("McAction")
        hdr_cls = self._msg_types.get("RequestHeader")
        if not (act_srv and cmd_cls and act_cls and hdr_cls):
            return None
        # Optional live-probed neutral preset (enabled in start_x2_onboard.sh as 3028 to cancel 20s 6001 clips).
        last_motion = int((self._last_gesture_rpc_status or {}).get("motion") or 0)
        neutral_motion_raw = os.environ.get("X2_NEUTRAL_GESTURE_MOTION", "0").strip()
        try:
            neutral_motion = int(neutral_motion_raw) if neutral_motion_raw else 0
        except ValueError:
            neutral_motion = 0
        neutral_area_raw = os.environ.get("X2_NEUTRAL_GESTURE_AREA", "11").strip()
        try:
            neutral_area = int(neutral_area_raw) if neutral_area_raw else 11
        except ValueError:
            neutral_area = 11
        # Only dispatch neutral interrupt when cancelling a non-nod clip (e.g. 6001); never interrupt nod itself
        if neutral_motion > 0 and last_motion != neutral_motion and (int(area) >= 21 or last_motion == 6001):
            preset_cli = self._srvs.get("set_preset_motion")
            preset_cls = self._srv_types.get("SetMcPresetMotion")
            area_cls = self._msg_types.get("McControlArea")
            motion_cls = self._msg_types.get("McPresetMotion")
            if preset_cli and preset_cls and area_cls and motion_cls and preset_cli.service_is_ready():
                try:
                    preset_cli.call_async(
                        preset_cls.Request(
                            header=hdr_cls(),
                            area=area_cls(value=neutral_area),
                            motion=motion_cls(value=neutral_motion),
                            interrupt=True,
                            ani_path="",
                        )
                    )
                except Exception:
                    pass
        req = act_srv.Request(
            header=hdr_cls(stamp=self._now_time_msg()),
            source="interaction",
            command=cmd_cls(action=act_cls(value=200), action_desc="STAND_DEFAULT"),
        )
        self._call_service_async("set_mc_action", req, wait_timeout_s=0.0)
        return True

    def stop_gesture(self, reason: str = "manual") -> bool:
        """Stop any active speech-bound or upper-body preset gesture and request neutral settle."""
        with self._lock:
            self._gesture_generation += 1
            owner = self._auto_owner
            self._auto_owner = None
            self._explicit_gesture_until_mono = 0.0
            if self._estop or self._teleop_active or (self._motion_active and reason != "pre_locomotion"):
                return False
            tid = int((owner or {}).get("task_id") or self._last_gesture_task_id or 0)
            area = int((owner or {}).get("area") or self._mc_motion_area or 11)
            active = bool(
                (owner and (owner.get("in_flight") or tid > 0))
                or self._mc_motion_player_state in (1, 2, 3)
            )
            if not active:
                return True
            self._gesture_finish = {
                "status": "neutral_unverified",
                "reason": reason,
                "ts": time.time(),
                "waiting_idle": True,
            }
            accepted = self._neutral_dispatch(tid, area, allow_during_motion=(reason == "pre_locomotion"))
            if accepted is not None:
                self._gesture_finish["status"] = "neutral_requested" if accepted else "neutral_rejected"
            return bool(accepted) if accepted is not None else False

    def _finish_accompaniment_locked(self, epoch: int, reason: str) -> None:
        owner = self._auto_owner
        if not owner or owner["epoch"] != epoch:
            return
        self._auto_owner = None
        self._gesture_generation += 1
        result = dict(owner, reason=reason, ts=time.time(), waiting_idle=True, status="neutral_unverified")
        self._gesture_finish = result
        mc_fresh = 0 <= time.time() - self._last_mc_ts < 2.0
        still_running = (
            self._mc_motion_player_state in (1, 2, 3)
            or (owner.get("task_id", 0) > 0 and (time.monotonic() - self._last_gesture_ts) < 25.0)
        )
        # Never block for MC while holding the lock. (If task_id==0 in-flight, _on_done neutralizes if accepted.)
        if owner["task_id"] > 0 and not self._estop and (still_running or mc_fresh):
            try:
                accepted = self._neutral_dispatch(int(owner.get("task_id") or 0), int(owner.get("area") or 11))
                if accepted is not None:
                    result["status"] = "neutral_requested" if accepted else "neutral_rejected"
            except Exception as exc:
                result.update(status="neutral_error", error=str(exc))
        if self.node is not None:
            self.node.get_logger().info(f"Accompaniment end {result}")

    def _dispatch_preset_motion_rpc(
        self,
        canonical_id: str,
        area_val: int,
        preset_val: int,
        *,
        interrupt: bool = False,
        allow_fallback: bool = True,
        remaining_areas: Optional[Tuple[int, ...]] = None,
        try_tag_fallback: bool = True,
        generation: Optional[int] = None,
        playback_epoch: Optional[int] = None,
        deadline_mono: Optional[float] = None,
    ) -> bool:
        srv_cls = self._srv_types["SetMcPresetMotion"]
        # Official AimDK spec: header.stamp=0 means execute immediately (avoids soc1<->soc0 clock-skew drops)
        req = srv_cls.Request(
            header=self._msg_types["RequestHeader"](),
            area=self._msg_types["McControlArea"](value=int(area_val)),
            motion=self._msg_types["McPresetMotion"](value=int(preset_val)),
            interrupt=bool(interrupt),
            ani_path="",
        )
        client = self._srvs.get("set_preset_motion")
        if client is None or not (client.service_is_ready() or client.wait_for_service(timeout_sec=0.5)):
            with self._lock:
                self._last_gesture_reject_reason = "preset_motion_service_unavailable"
                self._last_gesture_rpc_status = {
                    "gesture_id": canonical_id,
                    "area": int(area_val),
                    "motion": int(preset_val),
                    "ok": False,
                    "task_id": 0,
                    "code": None,
                    "state": None,
                    "detail": "preset_motion_service_unavailable",
                    "retrying": False,
                    "ts": round(time.time(), 3),
                }
            if self.node is not None:
                self.node.get_logger().warn(
                    f"SetMcPresetMotion('{canonical_id}', area={area_val}, motion={preset_val}) unavailable"
                )
            return False

        if deadline_mono is None:
            deadline_mono = time.monotonic() + (1.2 if playback_epoch is not None else 2.5)
        if time.monotonic() > deadline_mono:
            return False

        if remaining_areas is None:
            if allow_fallback:
                if int(preset_val) == SPEAKING_RANDOM_MOTION_ID:
                    pool = AUTO_SPEAKING_AREAS
                    next_areas = tuple(a for a in pool if a != int(area_val))[:4]
                    eff_try_tag = False
                else:
                    legal_chain = tuple(
                        int(a) for a in GESTURE_FALLBACK_AREAS.get(int(area_val), ()) if int(a) != int(area_val)
                    )
                    if playback_epoch is not None:
                        # Speaking accompaniment keeps a tight fallback cap and skips tag lookup.
                        next_areas = legal_chain[:2]
                        eff_try_tag = False
                    else:
                        # Explicit gestures walk the full verified legal area chain (e.g. 11 -> 3 -> 2 -> 1 -> 8).
                        next_areas = legal_chain
                        eff_try_tag = bool(try_tag_fallback)
            else:
                next_areas = ()
                eff_try_tag = False
        else:
            next_areas = tuple(int(a) for a in remaining_areas)
            eff_try_tag = False if (int(preset_val) == SPEAKING_RANDOM_MOTION_ID or playback_epoch is not None) else bool(try_tag_fallback)

        with self._lock:
            if generation is None:
                generation = self._gesture_generation
            if generation != self._gesture_generation or self._estop:
                return False
            if playback_epoch is not None:
                if (self._playback_epoch != playback_epoch or self._muted or self._motion_active
                        or self._teleop_active):
                    return False
                self._auto_owner = dict(
                    epoch=playback_epoch,
                    area=area_val,
                    motion=preset_val,
                    task_id=0,
                    in_flight=True,
                    seen=False,
                )
            fut = client.call_async(req)

        def _on_done(f: Any) -> None:
            try:
                resp = f.result()
                inner = getattr(resp, "response", resp)
                tid = int(getattr(inner, "task_id", getattr(resp, "task_id", 0)) or 0)
                hdr = getattr(inner, "header", None)
                code = getattr(hdr, "code", None)
                hdr_msg = str(getattr(hdr, "message", "") or "").strip()
                st_obj = getattr(inner, "state", None)
                st_val = getattr(st_obj, "value", st_obj)
                # CommonState errors: 2=FAILURE, 3=ABORTED, 4=TIMEOUT, 5=INVALID, 6=IN_MANUAL, 100=NOT_READY
                is_err = (code not in (None, 0)) or (st_val in (2, 3, 4, 5, 6, 100))
                will_retry = bool(is_err and st_val != 6 and time.monotonic() <= deadline_mono and (next_areas or eff_try_tag))
                need_late_stop = False
                with self._lock:
                    if generation != self._gesture_generation:
                        if playback_epoch is not None and not is_err and not self._estop:
                            need_late_stop = True
                        else:
                            return
                    elif playback_epoch is not None and self._playback_epoch != playback_epoch and not is_err:
                        need_late_stop = True
                    if need_late_stop:
                        self._neutral_dispatch(tid, area_val)
                        return
                    if playback_epoch is not None and self._auto_owner:
                        if is_err:
                            self._auto_owner = None
                        else:
                            self._auto_owner["task_id"] = tid
                            self._auto_owner["in_flight"] = False
                    if tid > 0:
                        self._last_gesture_task_id = tid
                    self._last_gesture_rpc_status = {
                        "gesture_id": canonical_id,
                        "area": int(area_val),
                        "motion": int(preset_val),
                        "ok": not is_err,
                        "task_id": tid,
                        "code": code,
                        "state": st_val,
                        "detail": hdr_msg or ("ok" if not is_err else f"code={code},state={st_val}"),
                        "retrying": will_retry,
                        "ts": round(time.time(), 3),
                    }
                    if not is_err:
                        self._last_gesture_reject_reason = ""
                    elif not will_retry:
                        self._last_gesture_reject_reason = (
                            f"firmware_rejected(area={area_val},motion={preset_val},code={code},state={st_val})"
                        )
                if self.node is not None:
                    if is_err:
                        self.node.get_logger().warn(
                            f"SetMcPresetMotion('{canonical_id}', area={area_val}, motion={preset_val}, interrupt={interrupt}) -> "
                            f"task_id={tid}, code={code}, state={st_val}"
                        )
                    else:
                        self.node.get_logger().info(
                            f"SetMcPresetMotion('{canonical_id}', area={area_val}, motion={preset_val}, interrupt={interrupt}) -> "
                            f"task_id={tid}, code={code}, state={st_val}"
                        )
                if is_err and st_val != 6 and time.monotonic() <= deadline_mono:
                    # Walk full legal fallback area chain (e.g. 11 -> 3 -> 2 -> 1 -> 8), then firmware McMotion tag
                    if next_areas:
                        self._dispatch_preset_motion_rpc(
                            canonical_id,
                            next_areas[0],
                            preset_val,
                            interrupt=interrupt,
                            remaining_areas=next_areas[1:],
                            try_tag_fallback=eff_try_tag,
                            generation=generation,
                            playback_epoch=playback_epoch,
                            deadline_mono=deadline_mono,
                        )
                    elif eff_try_tag and playback_epoch is None and generation == self._gesture_generation:
                        self._try_dispatch_mc_motion_by_tag(canonical_id)
            except Exception as exc:
                with self._lock:
                    if generation != self._gesture_generation:
                        return
                    self._last_gesture_rpc_status = {
                        "gesture_id": canonical_id,
                        "area": int(area_val),
                        "motion": int(preset_val),
                        "ok": False,
                        "task_id": 0,
                        "code": None,
                        "state": None,
                        "detail": f"callback_error:{exc}",
                        "retrying": False,
                        "ts": round(time.time(), 3),
                    }
                if self.node is not None:
                    self.node.get_logger().warn(f"SetMcPresetMotion('{canonical_id}') callback failed: {exc}")

        if hasattr(fut, "add_done_callback"):
            fut.add_done_callback(_on_done)
        return True

    def play_gesture(
        self,
        gesture_id: str,
        *,
        force_interrupt: bool = False,
        explicit: bool = False,
        speech_bound: bool = False,
        playback_epoch: Optional[int] = None,
    ) -> bool:
        if self._estop or not gesture_id:
            self._last_gesture_reject_reason = "estop_or_empty"
            return False
        canonical_id = resolve_gesture_id(gesture_id)
        area_val, preset_val = GESTURE_PRESET_MAP.get(canonical_id, (21, SPEAKING_RANDOM_MOTION_ID))
        is_speech_cue = bool(
            speech_bound
            or playback_epoch is not None
            or canonical_id in SPEECH_BOUND_GESTURE_IDS
            or int(preset_val) == SPEAKING_RANDOM_MOTION_ID
        )
        if int(preset_val) == SPEAKING_RANDOM_MOTION_ID:
            # Never dispatch 15-25s motion=6001 during an active short speech window (<8.5s); use brief nod instead
            now_chk = time.monotonic()
            with self._lock:
                pb_until = float(self._playback_active_until_mono or 0.0)
                rem_speech_s = pb_until - now_chk
            if not explicit and pb_until > now_chk and 0.0 < rem_speech_s < 8.5:
                canonical_id = "nod"
                area_val, preset_val = GESTURE_PRESET_MAP.get("nod", (11, 3028))
            else:
                with self._lock:
                    prev_area = int(getattr(self, "_last_speaking_area", 0))
                pool = SHORT_SPEAKING_AREAS or AUTO_SPEAKING_AREAS
                choices = [a for a in pool if a != prev_area] or list(pool)
                area_val = int(random.choice(choices))
                with self._lock:
                    self._last_speaking_area = area_val
        eff_interrupt = bool(force_interrupt or explicit)
        if not self.enable_gestures:
            if self._aimdk_bound:
                self._last_gesture_reject_reason = "gestures_disabled"
                return False
            self.gesture_history.append(canonical_id)
            self._last_gesture_reject_reason = ""
            return True

        safe, reason = self.check_gesture_safety(control_area=area_val, force_interrupt=eff_interrupt)
        if not safe:
            self._last_gesture_reject_reason = reason
            if self.node is not None:
                self.node.get_logger().warn(f"Rejected gesture '{canonical_id}' (raw='{gesture_id}'): {reason}")
            return False

        now_mono = time.monotonic()
        if not self._aimdk_bound:
            with self._lock:
                self._last_gesture_ts = now_mono
                if explicit:
                    self._explicit_gesture_until_mono = max(self._explicit_gesture_until_mono, now_mono + 4.5)
                self._last_gesture_reject_reason = ""
                self._last_gesture_rpc_status = {
                    "gesture_id": canonical_id,
                    "area": int(area_val),
                    "motion": int(preset_val),
                    "ok": True,
                    "task_id": 0,
                    "code": 0,
                    "state": 0,
                    "detail": "simulated",
                    "retrying": False,
                    "ts": round(time.time(), 3),
                }
                self.gesture_history.append(canonical_id)
                if len(self.gesture_history) > MAX_AUDIT_HISTORY:
                    self.gesture_history = self.gesture_history[-MAX_AUDIT_HISTORY:]
            return True

        # Settle stationary LOCOMOTION_DEFAULT(300) -> STAND_DEFAULT(200) before preset gesture
        if explicit or canonical_id in GESTURE_PRESET_MAP:
            self._settle_to_stand_for_gesture(timeout_s=1.4)

        with self._lock:
            if playback_epoch is not None and (self._playback_epoch != playback_epoch
                    or self._explicit_gesture_until_mono > now_mono
                    or self._playback_active_until_mono - now_mono < 1.8):
                return False
            self._gesture_generation += 1
            generation = self._gesture_generation
            if playback_epoch is None:
                if speech_bound or (not explicit and is_speech_cue):
                    playback_epoch = self._playback_epoch
                elif explicit and is_speech_cue and self._playback_active_until_mono > now_mono:
                    playback_epoch = self._playback_epoch
                else:
                    self._auto_owner = None
            self._last_gesture_ts = now_mono
            if explicit and not speech_bound and not is_speech_cue:
                self._explicit_gesture_until_mono = max(self._explicit_gesture_until_mono, now_mono + 4.5)
            self._last_gesture_reject_reason = ""
            self.gesture_history.append(canonical_id)
            if len(self.gesture_history) > MAX_AUDIT_HISTORY:
                self.gesture_history = self.gesture_history[-MAX_AUDIT_HISTORY:]

        return self._dispatch_preset_motion_rpc(
            canonical_id,
            area_val,
            preset_val,
            interrupt=eff_interrupt,
            allow_fallback=True,
            generation=generation, playback_epoch=playback_epoch,
        )

    def set_head_expression(
        self,
        expression_id: str,
        *,
        mode: int = 1,
        priority: int = DEFAULT_EMOJI_PRIORITY,
    ) -> bool:
        if not expression_id:
            return False
        with self._lock:
            self._last_expression_ts = time.monotonic()
            self.expression_history.append(expression_id)
            if len(self.expression_history) > MAX_AUDIT_HISTORY:
                self.expression_history = self.expression_history[-MAX_AUDIT_HISTORY:]
        if not self._aimdk_bound:
            return True
        emotion_val = EXPRESSION_EMOJI_MAP.get(expression_id.strip().lower(), 1)
        eff_mode = 2 if int(mode) == 2 else 1
        eff_priority = int(priority)
        srv_cls = self._srv_types.get("PlayEmoji")
        client = self._srvs.get("play_emoji")
        if srv_cls is None or client is None or not (client.service_is_ready() or client.wait_for_service(timeout_sec=0.5)):
            if self.node is not None and client is not None:
                self.node.get_logger().warn(
                    f"PlayEmoji('{expression_id}', emotion_id={emotion_val}, mode={eff_mode}, priority={eff_priority}) unavailable"
                )
            return False
        req = srv_cls.Request(
            header=self._make_common_request(),
            emotion_id=emotion_val,
            mode=eff_mode,
            priority=eff_priority,
        )
        fut = client.call_async(req)

        def _on_emoji_done(f: Any) -> None:
            try:
                resp = f.result()
                hdr = getattr(resp, "header", None)
                inner_hdr = getattr(hdr, "header", hdr)
                code = getattr(inner_hdr, "code", None)
                ok = bool(getattr(resp, "success", True))
                msg_txt = str(getattr(resp, "message", "") or "")
                if self.node is not None:
                    if ok:
                        self.node.get_logger().info(
                            f"PlayEmoji('{expression_id}', emotion_id={emotion_val}, mode={eff_mode}, priority={eff_priority}) -> "
                            f"success={ok}, code={code}, msg={msg_txt}"
                        )
                    else:
                        self.node.get_logger().warn(
                            f"PlayEmoji('{expression_id}', emotion_id={emotion_val}, mode={eff_mode}, priority={eff_priority}) -> "
                            f"success={ok}, code={code}, msg={msg_txt}"
                        )
            except Exception as exc:
                if self.node is not None:
                    self.node.get_logger().warn(f"PlayEmoji('{expression_id}') callback failed: {exc}")

        if hasattr(fut, "add_done_callback"):
            fut.add_done_callback(_on_emoji_done)
        return True

    def _query_mc_motions_once(self) -> None:
        """Read-only discovery of installed whole-body/animation McMotion tags on X2 Ultra."""
        client = self._srvs.get("get_mc_motions")
        srv_cls = self._srv_types.get("GetMcMotions")
        hdr_cls = self._msg_types.get("RequestHeader")
        if client is None or srv_cls is None or hdr_cls is None:
            return
        try:
            if not client.wait_for_service(timeout_sec=2.5):
                return
            fut = client.call_async(srv_cls.Request(header=hdr_cls(stamp=self._now_time_msg())))

            def _on_done(f: Any) -> None:
                try:
                    resp = f.result()
                    raw_motions = (
                        getattr(resp, "motion", None)
                        or getattr(resp, "motions", None)
                        or getattr(getattr(resp, "response", None), "motion", None)
                        or getattr(getattr(resp, "response", None), "motions", None)
                        or ()
                    )
                    parsed: List[Dict[str, Any]] = []
                    for m in raw_motions:
                        tag = str(getattr(m, "tag", "") or "").strip()
                        mtype = int(getattr(getattr(m, "type", None), "value", getattr(m, "type", 1)) or 1)
                        if tag:
                            parsed.append({"tag": tag, "type": mtype})
                    with self._lock:
                        self._available_mc_motions = parsed
                    if self.node is not None and parsed:
                        preview = ", ".join(x["tag"] for x in parsed[:12])
                        self.node.get_logger().info(f"Discovered {len(parsed)} AimDK McMotions: {preview}")
                except Exception:
                    pass

            if hasattr(fut, "add_done_callback"):
                fut.add_done_callback(_on_done)
        except Exception:
            pass

    def _try_dispatch_mc_motion_by_tag(self, canonical_id: str) -> bool:
        """Fallback to SetMcMotion if the firmware provides a matching named animation tag."""
        if not self._aimdk_bound or "set_mc_motion" not in self._srvs:
            return False
        with self._lock:
            motions = list(self._available_mc_motions)
        if not motions:
            return False
        key_tokens = [tok for tok in canonical_id.lower().replace("-", "_").split("_") if len(tok) >= 2]
        matched = next(
            (
                m
                for m in motions
                if str(m.get("tag", "")).lower() == canonical_id.lower()
                or all(tok in str(m.get("tag", "")).lower() for tok in key_tokens)
            ),
            None,
        )
        if matched is None:
            return False
        srv_cls = self._srv_types.get("SetMcMotion")
        mot_cls = self._msg_types.get("McMotion")
        mtype_cls = self._msg_types.get("McMotionType")
        hdr_cls = self._msg_types.get("RequestHeader")
        client = self._srvs.get("set_mc_motion")
        if not (srv_cls and mot_cls and mtype_cls and hdr_cls and client):
            return False
        try:
            # stamp=0 tells AimDK MC to execute immediately (avoids soc1<->soc0 wall-clock skew drops)
            req = srv_cls.Request(
                header=hdr_cls(),
                motion=mot_cls(tag=str(matched["tag"]), type=mtype_cls(value=int(matched.get("type", 1)))),
                interrupt=True,
                play_timestamp=0,
            )
            fut = client.call_async(req)

            def _on_mc_motion_done(f: Any) -> None:
                try:
                    resp = f.result()
                    inner = getattr(resp, "response", resp)
                    code = getattr(getattr(inner, "header", None), "code", None)
                    st = getattr(getattr(inner, "status", None), "value", None)
                    if self.node is not None:
                        self.node.get_logger().info(f"SetMcMotion('{matched['tag']}') -> code={code}, status={st}")
                except Exception as exc:
                    if self.node is not None:
                        self.node.get_logger().warn(f"SetMcMotion('{matched['tag']}') callback failed: {exc}")

            if hasattr(fut, "add_done_callback"):
                fut.add_done_callback(_on_mc_motion_done)
            if self.node is not None:
                self.node.get_logger().info(
                    f"SetMcMotion fallback dispatched tag='{matched['tag']}' (type={matched.get('type', 1)}) for '{canonical_id}'"
                )
            return True
        except Exception:
            return False
