"""Audio focus, streaming PCM playback, onboard TTS, and speaker volume mixin for AimDKX2HAL."""

from __future__ import annotations

import base64
import json
import queue
import threading
import time
import urllib.request
from typing import Any, Dict, Optional

from .audio_utils import wav_bytes_to_pcm16k
from .base_hal import SpeechRequest
from .gesture_catalog import SPEAKING_ACCOMPANIMENT_GESTURES, SPEECH_BOUND_GESTURE_IDS
from .hal_constants import (
    _hal_sleep,
    GESTURE_ALLOWED_MC_ACTION_VALUES,
    GESTURE_ALLOWED_MC_ACTIONS,
    HYBRID_FAST_MAX_CHARS,
    POST_MOTION_GESTURE_SETTLE_S,
)


class AimDKAudioMixin:
    """Hardware audio playback thread, CosyVoice HTTP stream, and onboard TTS fallback."""

    def _end_speech_locked(self, epoch: int, reason: str) -> None:
        if self._playback_epoch != epoch:
            return
        self._finish_accompaniment_locked(epoch, reason)
        self._playback_active_until_mono = 0.
        self._playback_est_only = False
        self._active_tts_trace_id = ''
        self._pcm_started_epoch = -1
        self._speaking_cadence_epoch = -1

    def _on_pcm_state(self, msg: Any) -> None:
        # PlayStateChange has no token. Require a paired event, empty queue and PCM deadline.
        if getattr(msg, 'pkg_name', '') != 'tour_guide':
            return
        state = getattr(getattr(msg, 'state', None), 'value', None)
        with self._lock:
            if self._active_tts_trace_id or not self._playback_active_until_mono:
                return
            if state == 1:
                self._pcm_started_epoch = self._playback_epoch
            elif (state == 2 and self._pcm_started_epoch == self._playback_epoch
                  and self._audio_queue.empty() and time.monotonic() >= self._playback_active_until_mono - .10):
                self._end_speech_locked(self._playback_epoch, 'pcm_stopped')

    def _on_tts_state(self, msg: Any) -> None:
        state = getattr(getattr(msg, 'tts_status', None), 'value', None)
        with self._lock:
            if not self._active_tts_trace_id or getattr(msg, 'trace_id', '') != self._active_tts_trace_id:
                return
            if state in (3, 4, 5):
                self._end_speech_locked(self._playback_epoch, f'tts_terminal_{state}')
                if self._onboard_focus_timer:
                    self._onboard_focus_timer.cancel()
                    self._onboard_focus_timer = None
                self._abandon_audio_focus()

    def _request_audio_focus(self) -> None:
        if not self._aimdk_bound or "audio_focus" not in self._srvs:
            return
        srv_cls = self._srv_types["RequestAudioFocus"]
        req = srv_cls.Request(
            request=self._make_common_request(),
            focus_requester=self._msg_types["FocusRequester"](
                pkg_name="tour_guide",
                priority=6,
                priority_weight=10,
            ),
        )
        self._audio_focus_held = True
        self._call_service_async("audio_focus", req)

    def _abandon_audio_focus(self, force: bool = False) -> None:
        if not force and not self._audio_focus_held:
            return
        self._audio_focus_held = False
        if not self._aimdk_bound or "abandon_audio_focus" not in self._srvs:
            return
        srv_cls = self._srv_types["AbandonAudioFocus"]
        req = srv_cls.Request(
            request=self._make_common_request(),
            focus_requester=self._msg_types["FocusRequester"](
                pkg_name="tour_guide",
                priority=6,
                priority_weight=10,
            ),
        )
        self._call_service_async("abandon_audio_focus", req)

    def _drain_audio_queue_locked(self) -> None:
        while True:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break

    def _ensure_audio_worker(self) -> None:
        with self._lock:
            if self._audio_worker_thread is not None and self._audio_worker_thread.is_alive():
                return
            t = threading.Thread(target=self._audio_playback_loop, daemon=True)
            self._audio_worker_thread = t
            t.start()

    def _audio_playback_loop(self) -> None:
        active_epoch = -1
        epoch_start_mono = 0.0
        epoch_bytes_sent = 0
        last_focus_epoch = -1
        while not self._stop_event.is_set():
            try:
                if last_focus_epoch != -1:
                    est_end = epoch_start_mono + (epoch_bytes_sent / float(self.PCM_BYTES_PER_SEC))
                    rem_s = max(0.0, est_end - time.monotonic())
                    wait_s = min(0.5, rem_s + 0.12)
                    try:
                        epoch, _turn_id, pcm_16k = self._audio_queue.get(timeout=wait_s)
                    except queue.Empty:
                        if self._audio_queue.empty() and time.monotonic() >= (
                            epoch_start_mono + (epoch_bytes_sent / float(self.PCM_BYTES_PER_SEC)) + 0.12
                        ):
                            with self._lock:
                                if self._playback_epoch == active_epoch and self._audio_queue.empty():
                                    self._end_speech_locked(active_epoch, 'pcm_drained')
                                    self._active_turn_id = ""
                                    self._abandon_audio_focus()
                            last_focus_epoch = -1
                            active_epoch = -1
                        continue
                else:
                    epoch, _turn_id, pcm_16k = self._audio_queue.get()
                with self._lock:
                    if epoch != self._playback_epoch or self._muted or self._estop:
                        continue

                pub = self._pubs.get("audio_playback")
                msg_cls = self._msg_types.get("AudioPlayback")
                info_cls = self._msg_types.get("AudioInfo")
                data_cls = self._msg_types.get("AudioData")
                if not (pub and msg_cls and info_cls and data_cls):
                    continue

                if epoch != last_focus_epoch:
                    self._request_audio_focus()
                    last_focus_epoch = epoch

                now_mono = time.monotonic()
                est_end_prev = epoch_start_mono + (epoch_bytes_sent / float(self.PCM_BYTES_PER_SEC))
                # Re-baseline clock on new epoch OR after an inter-chunk stall so lead_s never drifts negative
                if epoch != active_epoch or now_mono > est_end_prev:
                    active_epoch = epoch
                    epoch_start_mono = now_mono
                    epoch_bytes_sent = 0

                # Keep token_id constant across all streaming chunks of the same turn/epoch;
                # changing token_id flushes soc2_hal_audio's internal ring buffer immediately.
                token_id = f"tour_{epoch}"
                chunk_bytes = self.PCM_CHUNK_BYTES
                for offset in range(0, len(pcm_16k), chunk_bytes):
                    with self._lock:
                        if self._playback_epoch != epoch or self._muted or self._estop:
                            break
                    chunk = pcm_16k[offset : offset + chunk_bytes]
                    msg = msg_cls(
                        stamps=self._now_time_msg(),
                        info=info_cls(
                            channels=1,
                            sample_rate=16000,
                            size=len(chunk),
                            sample_format="S16_LE",
                            coding_format="pcm",
                        ),
                        data=data_cls(data=bytes(chunk)),
                        pkg_name="tour_guide",
                        token_id=token_id,
                    )
                    pub.publish(msg)
                    epoch_bytes_sent += len(chunk)
                    est_end_now = epoch_start_mono + (epoch_bytes_sent / float(self.PCM_BYTES_PER_SEC))
                    with self._lock:
                        if self._playback_epoch == epoch:
                            self._playback_active_until_mono = max(self._playback_active_until_mono, est_end_now)
                    lead_s = est_end_now - time.monotonic()
                    while lead_s > self.PREBUFFER_LEAD_S:
                        with self._lock:
                            if self._playback_epoch != epoch or self._muted or self._estop:
                                break
                        _hal_sleep(min(0.02, max(0.002, lead_s - self.PREBUFFER_LEAD_S)))
                        lead_s = est_end_now - time.monotonic()
                    else:
                        if self.BURST_SLEEP_S > 0:
                            _hal_sleep(self.BURST_SLEEP_S)
            except Exception as exc:
                if self.node is not None:
                    self.node.get_logger().warn(f"Audio playback worker recovered from error: {exc}")
                with self._lock:
                    if self._playback_epoch == active_epoch:
                        self._end_speech_locked(active_epoch, 'pcm_error')
                        self._abandon_audio_focus(force=True)
                last_focus_epoch = -1
                active_epoch = -1
                _hal_sleep(0.05)

    def _stop_hw_audio_engines(
        self,
        *,
        stop_pcm: bool = True,
        stop_tts: bool = True,
        trace_id_to_stop: str = "",
    ) -> None:
        """Stop onboard hal_audio PCM playback and/or PlayTts trace strictly mutually exclusively."""
        if not self._aimdk_bound:
            return
        if stop_pcm and "stop_audio" in self._srvs:
            srv_cls = self._srv_types["StopAudioPlay"]
            self._call_service_async("stop_audio", srv_cls.Request(request=self._make_common_request()))
        if stop_tts and trace_id_to_stop and "stop_tts" in self._srvs:
            srv_cls = self._srv_types["StopTtsTraceId"]
            self._call_service_async(
                "stop_tts",
                srv_cls.Request(header=self._make_common_request(), trace_id=trace_id_to_stop),
            )

    def _enqueue_pcm16k(self, pcm_16k: bytes, turn_id: str = "", replace: bool = False) -> bool:
        """Internal queue helper used by enqueue_wav_bytes (supports seamless sentence relay & barge-in)."""
        if self._muted or self._estop or not pcm_16k:
            return False
        prev_tts_trace = ""
        with self._lock:
            if replace:
                self._finish_accompaniment_locked(self._playback_epoch, 'pcm_replace')
                self._playback_epoch += 1
                self._playback_active_until_mono = 0.0
                self._playback_est_only = False
                self._active_turn_id = turn_id
                prev_tts_trace = self._active_tts_trace_id
                self._active_tts_trace_id = ""
                self._drain_audio_queue_locked()
                epoch = self._playback_epoch
            else:
                if turn_id and self._active_turn_id and turn_id != self._active_turn_id:
                    return False
                if turn_id and not self._active_turn_id:
                    self._active_turn_id = turn_id
                epoch = self._playback_epoch
            # Replace initial text-length estimate once real PCM bytes start streaming
            now_enq = time.monotonic()
            chunk_dur = len(pcm_16k) / float(self.PCM_BYTES_PER_SEC)
            if getattr(self, "_playback_est_only", False):
                self._playback_active_until_mono = now_enq + chunk_dur
                self._playback_est_only = False
            else:
                self._playback_active_until_mono = max(self._playback_active_until_mono, now_enq) + chunk_dur
            self._audio_queue.put((epoch, turn_id, pcm_16k))
        if replace:
            self._stop_hw_audio_engines(stop_pcm=True, stop_tts=bool(prev_tts_trace), trace_id_to_stop=prev_tts_trace)
        return True

    def _maybe_trigger_speaking_gesture(self, my_epoch: int, *, explicit_gesture_already_set: bool = False) -> bool:
        """Trigger the next natural alternating-arm/head speaking gesture unless motion/settle/explicit gesture holds priority."""
        if explicit_gesture_already_set or not self.auto_speaking_gestures or not self.enable_gestures:
            return False
        now = time.monotonic()
        with self._lock:
            if self._playback_epoch != my_epoch or self._muted or self._estop:
                return False
            rem_s = self._playback_active_until_mono - now
            if rem_s < 3.2:
                return False
            if self._motion_active or self._teleop_active:
                return False
            if (now - self._last_motion_end_mono) < POST_MOTION_GESTURE_SETTLE_S:
                return False
            if self._aimdk_bound and self._last_mc_ts > 0.0:
                desc_up = self._mc_action_desc.strip().upper() or "UNKNOWN"
                act_val = int(self._mc_action_value)
                if desc_up not in GESTURE_ALLOWED_MC_ACTIONS and act_val not in GESTURE_ALLOWED_MC_ACTION_VALUES:
                    return False
            if now < self._explicit_gesture_until_mono:
                return False
            if (now - self._last_gesture_ts) < 1.6:
                return False
            if rem_s < 6.5:
                short_pool = ("nod",)
                gid = short_pool[self._speaking_gesture_idx % len(short_pool)]
            else:
                gid = SPEAKING_ACCOMPANIMENT_GESTURES[self._speaking_gesture_idx % len(SPEAKING_ACCOMPANIMENT_GESTURES)]
            self._speaking_gesture_idx += 1
        return self.play_gesture(gid, force_interrupt=True, explicit=False, playback_epoch=my_epoch)

    def _start_speaking_gesture_cadence(self, my_epoch: int, est_chars: int = 0) -> None:
        """Continuous fluid speaking-gesture cadence (matching official continuous preset motion chaining)."""
        if not self.auto_speaking_gestures or not self.enable_gestures:
            return
        with self._lock:
            if self._motion_active or self._teleop_active:
                return
            if self._speaking_cadence_epoch == my_epoch:
                return
            self._speaking_cadence_epoch = my_epoch
        # Minimum playback window estimate when onboard PlayTts doesn't stream via _audio_queue
        min_window_s = max(2.0, min(45.0, float(est_chars) / 4.8)) if est_chars > 0 else 2.2
        start_mono = time.monotonic()

        def _cadence() -> None:
            last_fire_mono = start_mono
            max_end_mono = start_mono + 60.0
            while time.monotonic() < max_end_mono:
                _hal_sleep(0.35)
                now = time.monotonic()
                with self._lock:
                    if (
                        self._playback_epoch != my_epoch
                        or self._speaking_cadence_epoch != my_epoch
                        or self._muted
                        or self._estop
                        or not self.auto_speaking_gestures
                        or not self.enable_gestures
                    ):
                        return
                    still_playing = (
                        self._audio_focus_held
                        or not self._audio_queue.empty()
                        or now < self._playback_active_until_mono
                        or (bool(self._active_tts_trace_id) and est_chars > 0 and (now - start_mono) < min_window_s)
                    )
                    if not still_playing:
                        return
                    explicit_hold = now < self._explicit_gesture_until_mono
                    last_tid = self._last_gesture_task_id
                    bound = self._aimdk_bound
                    mc_idle_now = self._mc_motion_player_state == 0
                if explicit_hold:
                    continue
                since_fire = now - last_fire_mono
                ready_next = (mc_idle_now and since_fire >= 2.8) or since_fire >= 8.0
                if not ready_next and since_fire >= 2.0 and mc_idle_now and bound and last_tid > 0 and "get_preset_motion_state" in self._srvs:
                    try:
                        srv_cls = self._srv_types.get("GetMcPresetMotionState")
                        req_cls = self._msg_types.get("CommonTaskRequest")
                        if srv_cls is not None:
                            req = srv_cls.Request()
                            if req_cls is not None and hasattr(req, "request"):
                                req.request = req_cls(header=self._msg_types["RequestHeader"](), task_id=last_tid)
                            elif hasattr(req, "task_id"):
                                req.task_id = last_tid
                            resp = self._call_service_sync("get_preset_motion_state", req, timeout_s=0.10, spin_node=False)
                            st_val = self._extract_task_state_value(resp)
                            if st_val == 1:  # CommonState.SUCCESS -> previous gesture finished, flow seamlessly!
                                ready_next = True
                    except Exception:
                        pass
                if ready_next:
                    # Only schedule another speaking accompaniment clip when ample playback remains (>=8.5s).
                    with self._lock:
                        end_mono = self._playback_active_until_mono
                        if self._playback_epoch != my_epoch:
                            return
                    if end_mono - time.monotonic() < 8.5:
                        continue
                    if self._maybe_trigger_speaking_gesture(my_epoch, explicit_gesture_already_set=False):
                        last_fire_mono = time.monotonic()

        threading.Thread(target=_cadence, daemon=True).start()

    def enqueue_wav_bytes(
        self,
        wav_bytes: bytes,
        turn_id: str = "",
        replace: bool = False,
        suppress_gesture: bool = False,
    ) -> bool:
        """Decode WAV and enqueue/replace onto /aima/hal/audio/playback for gapless sentence relay."""
        if self._muted or self._estop or not wav_bytes:
            return False
        if not self._aimdk_bound or "audio_playback" not in self._pubs:
            return False
        try:
            pcm_16k = wav_bytes_to_pcm16k(wav_bytes)
        except Exception as exc:
            if self.node is not None:
                self.node.get_logger().warn(f"WAV->PCM16k conversion failed: {exc}")
            return False
        if not pcm_16k:
            return False
        self._ensure_audio_worker()
        ok = self._enqueue_pcm16k(pcm_16k, turn_id=turn_id, replace=replace)
        if ok:
            now_mono = time.monotonic()
            with self._lock:
                ep = self._playback_epoch
                need_expr = self.auto_speaking_gestures and (now_mono - getattr(self, "_last_expression_ts", -1e9)) > 1.5
            if need_expr:
                self.set_head_expression("warm_smile")
            if not suppress_gesture:
                if replace:
                    self._maybe_trigger_speaking_gesture(ep, explicit_gesture_already_set=False)
                self._start_speaking_gesture_cadence(ep, est_chars=0)
        return ok

    def play_wav_bytes(self, wav_bytes: bytes) -> bool:
        """Stream synthesized WAV bytes onto /aima/hal/audio/playback in 100ms 16kHz PCM frames."""
        return self.enqueue_wav_bytes(wav_bytes, turn_id="", replace=True)

    def _stream_brain_tts_to_queue(self, text: str, turn_id: str, start_epoch: int) -> bool:
        if not self.brain_server_url or not text.strip():
            return False
        payload = json.dumps({"text": text, "stream": True}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.brain_server_url}/v1/tts/stream",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        played_any = False
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            for raw_line in resp:
                with self._lock:
                    if self._playback_epoch != start_epoch or self._muted or self._estop:
                        return played_any
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                item = json.loads(line)
                if item.get("type") in ("done", "error"):
                    continue
                b64 = str(item.get("wav_b64", "") or "")
                if not b64:
                    continue
                wav_bytes = base64.b64decode(b64)
                if self.enqueue_wav_bytes(wav_bytes, turn_id=turn_id, replace=False):
                    played_any = True
        return played_any

    def _fetch_brain_tts_wav(self, text: str) -> bytes:
        if not self.brain_server_url or not text.strip():
            return b""
        payload = json.dumps({"text": text, "stream": True}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.brain_server_url}/v1/tts",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        b64 = str(data.get("tts_audio_b64", "") or "")
        if not b64:
            return b""
        return base64.b64decode(b64)

    def _play_onboard_tts(self, text: str, *, bump_epoch: bool = True) -> None:
        if not self._aimdk_bound or "play_tts" not in self._srvs:
            return
        trace_id = f"tg_{int(time.time() * 1000)}"
        prev_tts_trace = ""
        with self._lock:
            if bump_epoch:
                self._finish_accompaniment_locked(self._playback_epoch, 'tts_replace')
                self._playback_epoch += 1
                self._playback_active_until_mono = 0.0
                self._active_turn_id = ""
                self._drain_audio_queue_locked()
            prev_tts_trace = self._active_tts_trace_id
            self._active_tts_trace_id = trace_id
            my_epoch = self._playback_epoch
            est_dur_s = max(1.8, min(25.0, len(str(text or "")) / 4.2)) + 0.6
            self._playback_active_until_mono = max(
                self._playback_active_until_mono,
                time.monotonic() + est_dur_s,
            )
            old_tmr = self._onboard_focus_timer
            self._onboard_focus_timer = None
        if old_tmr is not None:
            try:
                old_tmr.cancel()
            except Exception:
                pass
        if bump_epoch:
            self._stop_hw_audio_engines(stop_pcm=True, stop_tts=bool(prev_tts_trace), trace_id_to_stop=prev_tts_trace)
        self._request_audio_focus()
        srv_cls = self._srv_types["PlayTts"]
        req_cls = self._msg_types["PlayTtsRequest"]
        prio_cls = self._msg_types["TtsPriorityLevel"]
        req = srv_cls.Request(
            header=self._make_common_request(),
            tts_req=req_cls(
                text=text,
                priority_level=prio_cls(value=6),
                priority_weight=10,
                domain="tour_guide",
                trace_id=trace_id,
                is_interrupted=True,
            ),
        )
        self._call_service_async("play_tts", req)

        def _release_onboard_focus() -> None:
            with self._lock:
                if (self._playback_epoch != my_epoch or not self._audio_queue.empty()
                        or self._active_tts_trace_id != trace_id):
                    return
                self._onboard_focus_timer = None
                self._end_speech_locked(my_epoch, 'tts_deadline')
                self._abandon_audio_focus()

        tmr = threading.Timer(est_dur_s, _release_onboard_focus)
        tmr.daemon = True
        with self._lock:
            self._onboard_focus_timer = tmr
        tmr.start()

    def play_onboard_tts(self, text: str, *, suppress_gesture: bool = False) -> bool:
        """Public wrapper for short direct onboard PlayTts output (used by fsm_node)."""
        clean = str(text or "").strip()
        if self._muted or self._estop or not clean:
            return False
        self._play_onboard_tts(clean, bump_epoch=True)
        if self.auto_speaking_gestures:
            now_mono = time.monotonic()
            with self._lock:
                ep = self._playback_epoch
                need_expr = (now_mono - getattr(self, "_last_expression_ts", -1e9)) > 1.5
            if need_expr:
                self.set_head_expression("warm_smile")
            if not suppress_gesture:
                self._maybe_trigger_speaking_gesture(ep, explicit_gesture_already_set=False)
                self._start_speaking_gesture_cadence(ep, est_chars=len(clean))
        return True

    def trigger_speaking_gesture_once(self) -> bool:
        """Public trigger for one natural speaking accompaniment gesture."""
        with self._lock:
            ep = self._playback_epoch
        return self._maybe_trigger_speaking_gesture(ep, explicit_gesture_already_set=False)

    def speak(self, req: SpeechRequest) -> bool:
        if self._muted or self._estop:
            return False
        with self._lock:
            if time.time() < self._suppress_speak_until:
                self._suppress_speak_until = 0.0
                return True
            self._finish_accompaniment_locked(self._playback_epoch, 'speak_replace')
            self._active_tts_trace_id = ''
            self._playback_epoch += 1
            est_dur_s = max(1.8, min(30.0, len(str(req.text or "").strip()) / 4.2)) + 0.4
            self._playback_active_until_mono = time.monotonic() + est_dur_s
            self._playback_est_only = True
            my_epoch = self._playback_epoch
            turn_id = f"hal_{my_epoch}"
            self._active_turn_id = turn_id
            self._drain_audio_queue_locked()
        self.speech_history.append(req)
        if req.expression_id:
            self.set_head_expression(req.expression_id)
        elif self.auto_speaking_gestures:
            self.set_head_expression("warm_smile")
        if req.gesture_id:
            gid_low = str(req.gesture_id).strip().lower()
            is_sb = gid_low in SPEECH_BOUND_GESTURE_IDS
            self.play_gesture(
                req.gesture_id,
                force_interrupt=True,
                explicit=not is_sb,
                speech_bound=is_sb,
                playback_epoch=my_epoch if is_sb else None,
            )
            self._start_speaking_gesture_cadence(my_epoch, len(req.text or ""))
        else:
            self._maybe_trigger_speaking_gesture(my_epoch, explicit_gesture_already_set=False)
            self._start_speaking_gesture_cadence(my_epoch, len(req.text or ""))

        if not self._aimdk_bound:
            return True

        def _speak_worker() -> None:
            clean_txt = str(req.text or "").strip()
            use_onboard_fast = (
                self.tts_engine_mode == "onboard_tts"
                or (self.tts_engine_mode == "hybrid_fast" and len(clean_txt) <= HYBRID_FAST_MAX_CHARS)
            )
            if use_onboard_fast and "play_tts" in self._srvs:
                with self._lock:
                    if self._playback_epoch != my_epoch or self._muted or self._estop:
                        return
                self._play_onboard_tts(clean_txt, bump_epoch=False)
                return
            if self.brain_server_url:
                try:
                    if self._stream_brain_tts_to_queue(req.text, turn_id=turn_id, start_epoch=my_epoch):
                        return
                except Exception:
                    try:
                        with self._lock:
                            if self._playback_epoch != my_epoch or self._muted or self._estop:
                                return
                        wav_bytes = self._fetch_brain_tts_wav(req.text)
                        with self._lock:
                            if self._playback_epoch != my_epoch or self._muted or self._estop:
                                return
                        if wav_bytes and self.enqueue_wav_bytes(wav_bytes, turn_id=turn_id, replace=False):
                            return
                    except Exception:
                        pass
            with self._lock:
                if self._playback_epoch != my_epoch or self._muted or self._estop:
                    return
            self._play_onboard_tts(req.text, bump_epoch=False)

        threading.Thread(target=_speak_worker, daemon=True).start()
        return True

    def finish_speech_stream(self, turn_id: str = "") -> None:
        """Mark streaming TTS synthesis finished for turn_id so queued PCM drains promptly without waiting."""
        if not self._aimdk_bound:
            return
        with self._lock:
            if (not turn_id or turn_id == self._active_turn_id) and self._audio_queue.empty():
                if time.monotonic() >= self._playback_active_until_mono - 0.15:
                    self._end_speech_locked(self._playback_epoch, "tts_end_sentinel")
                    self._active_turn_id = ""
                    self._abandon_audio_focus()

    def stop_speaking(self) -> None:
        with self._lock:
            self._finish_accompaniment_locked(self._playback_epoch, 'mute' if self._muted else 'stop')
            self._playback_epoch += 1
            self._active_turn_id = ""
            self._playback_active_until_mono = 0.0
            prev_trace = self._active_tts_trace_id
            self._active_tts_trace_id = ""
            self._drain_audio_queue_locked()
        if not self._aimdk_bound:
            return
        self._stop_hw_audio_engines(stop_pcm=True, stop_tts=bool(prev_trace), trace_id_to_stop=prev_trace)
        self._abandon_audio_focus(force=True)

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        if self._muted:
            self.stop_speaking()
        if self._aimdk_bound and "set_mute" in self._srvs:
            srv_cls = self._srv_types["SetMute"]
            self._call_service_async(
                "set_mute",
                srv_cls.Request(request=self._make_common_request(), is_mute=self._muted),
            )

    def get_speaker_volume(self) -> int:
        with self._lock:
            return int(self._speaker_volume)

    def set_speaker_volume(self, volume: int) -> Dict[str, Any]:
        clamped = max(0, min(100, int(round(float(volume)))))
        with self._lock:
            self._speaker_volume = clamped
        applied_hw = False
        if self._aimdk_bound and "set_volume" in self._srvs:
            srv_cls = self._srv_types["SetVolume"]
            req = srv_cls.Request(request=self._make_common_request(), audio_volume=int(clamped))
            resp = self._call_service_sync("set_volume", req, timeout_s=1.2, spin_node=False)
            if resp is not None:
                applied_hw = True
                if hasattr(resp, "audio_volume"):
                    try:
                        with self._lock:
                            self._speaker_volume = max(0, min(100, int(getattr(resp, "audio_volume"))))
                            clamped = self._speaker_volume
                    except (TypeError, ValueError):
                        pass
            else:
                self._call_service_async("set_volume", req)
                applied_hw = True
        return {
            "success": True,
            "volume": clamped,
            "hardware_applied": applied_hw,
            "message": f"扬声器音量已调整至 {clamped}%",
        }
