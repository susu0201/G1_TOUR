"""Dynamic hierarchical vision sampler with 10s RingBuffer and strict FPS guardrail.

Prevents 30fps full streaming to the VLM/Omni backend:
- Baseline stream: 0.5 - 1.0 FPS
- Local ring buffer: retains recent ~10 seconds of keyframes
- Dynamic boost: 2.0 - 4.0 FPS (+ HD frames) during visitor questions, room transitions, or visual alignment
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import Deque, Dict, List, Optional

from .schemas import VisionFrame

CANONICAL_CAMERA_ORDER = ("rgb_front", "rgbd_head", "rgb_rear")

VISUAL_QUERY_KEYWORDS = (
    "看到",
    "看见",
    "眼前",
    "画面",
    "面前",
    "前方",
    "前面",
    "左边",
    "左侧",
    "右边",
    "右侧",
    "旁边",
    "背后",
    "身后",
    "周围",
    "镜头",
    "相机",
    "拍到",
    "手里",
    "拿着",
    "穿着",
    "颜色",
    "外观",
    "长什么样",
    "长得",
    "几个人",
    "有没有人",
    "什么东西",
    "是什么设备",
    "这个设备",
    "那个设备",
    "哪个设备",
    "哪台",
    "图片",
    "图中",
    "照片",
)

MULTIVIEW_QUERY_KEYWORDS = (
    "左右",
    "周围",
    "四周",
    "两边",
    "全景",
    "多视角",
    "背后",
    "身后",
    "左边",
    "左侧",
    "右边",
    "右侧",
)


class DynamicVisionSampler:
    """Enforces baseline/boosted FPS budgets per camera and maintains a 10s RingBuffer + multi-view cache."""

    def __init__(
        self,
        baseline_fps: float = 0.5,
        boost_fps: float = 2.5,
        max_allowed_fps: float = 4.0,
        ring_buffer_seconds: float = 8.0,
        ring_buffer_max_frames: int = 16,
        multiview_mode: str = "all_3",
    ) -> None:
        if baseline_fps <= 0 or baseline_fps > 1.0:
            raise ValueError("baseline_fps must be within (0, 1.0]")
        if max_allowed_fps > 4.0:
            raise ValueError("max_allowed_fps must not exceed 4.0 FPS (30fps full streaming is forbidden)")
        self.baseline_fps = baseline_fps
        self.boost_fps = min(boost_fps, max_allowed_fps)
        self.max_allowed_fps = max_allowed_fps
        self.ring_buffer_seconds = ring_buffer_seconds
        self.ring_buffer: Deque[VisionFrame] = deque(maxlen=ring_buffer_max_frames)
        self.latest_by_camera: Dict[str, VisionFrame] = {}
        self.multiview_mode: str = multiview_mode if multiview_mode in ("all_3", "front_only") else "all_3"

        self._boost_until_ts: float = 0.0
        self._last_accepted_ts: float = -1e9
        self._last_accepted_by_camera: Dict[str, float] = {}
        self.accepted_frames: int = 0
        self.dropped_frames: int = 0

    def set_multiview_mode(self, mode: str) -> str:
        norm = str(mode or "").strip().lower()
        if norm not in ("all_3", "front_only"):
            raise ValueError(f"Unsupported multiview_mode: {mode!r}")
        self.multiview_mode = norm
        return self.multiview_mode

    def trigger_boost(self, now_ts: float, duration_s: float = 8.0, reason: str = "interaction") -> float:
        self._boost_until_ts = max(self._boost_until_ts, now_ts + max(1.0, duration_s))
        return self._boost_until_ts

    def is_boost_active(self, now_ts: float) -> bool:
        return now_ts <= self._boost_until_ts

    def current_target_fps(self, now_ts: float) -> float:
        return self.boost_fps if self.is_boost_active(now_ts) else self.baseline_fps

    def _evict_expired(self, now_ts: float) -> None:
        cutoff = now_ts - self.ring_buffer_seconds
        while self.ring_buffer and self.ring_buffer[0].timestamp_s < cutoff:
            self.ring_buffer.popleft()
        expired_cams = [cid for cid, fr in self.latest_by_camera.items() if fr.timestamp_s < cutoff]
        for cid in expired_cams:
            self.latest_by_camera.pop(cid, None)

    def submit_frame(self, frame: VisionFrame, *, bypass_rate_limit: bool = False) -> bool:
        now_ts = frame.timestamp_s
        self._evict_expired(now_ts)

        cam_id = str(getattr(frame, "camera_id", "") or "rgb_front").strip() or "rgb_front"
        target_fps = self.current_target_fps(now_ts)
        min_interval = 1.0 / min(target_fps, self.max_allowed_fps)
        # Enforce hard cap even during boost (never > max_allowed_fps per camera)
        hard_min_interval = 1.0 / self.max_allowed_fps

        last_cam_ts = self._last_accepted_by_camera.get(cam_id, -1e9)
        elapsed = now_ts - last_cam_ts
        if not bypass_rate_limit and elapsed < max(min_interval, hard_min_interval) - 1e-6:
            self.dropped_frames += 1
            return False

        stored = frame
        if stored.is_hd and not bypass_rate_limit and not self.is_boost_active(now_ts):
            # Down-prioritize unprompted HD outside boost while avoiding in-place caller mutation
            stored = replace(stored, is_hd=False)

        self.ring_buffer.append(stored)
        self.latest_by_camera[cam_id] = stored
        self._last_accepted_by_camera[cam_id] = max(last_cam_ts, now_ts)
        self._last_accepted_ts = max(self._last_accepted_ts, now_ts)
        self.accepted_frames += 1
        return True

    def get_recent_keyframes(self, now_ts: float, limit: int = 5) -> List[VisionFrame]:
        self._evict_expired(now_ts)
        frames = list(self.ring_buffer)
        return frames[-limit:] if limit > 0 else frames

    def get_latest_for_camera(self, now_ts: float, camera_id: str = "") -> Optional[VisionFrame]:
        self._evict_expired(now_ts)
        cid = str(camera_id or "").strip()
        if cid:
            return self.latest_by_camera.get(cid)
        for pref in CANONICAL_CAMERA_ORDER:
            if pref in self.latest_by_camera:
                return self.latest_by_camera[pref]
        return self.ring_buffer[-1] if self.ring_buffer else None

    def get_multiview_keyframes(
        self,
        now_ts: float,
        mode: Optional[str] = None,
        is_visual_query: bool = False,
    ) -> List[VisionFrame]:
        """Return synchronized per-camera frames (up to 3 onboard views + recent browser upload)."""
        self._evict_expired(now_ts)
        eff_mode = mode if mode in ("all_3", "front_only") else self.multiview_mode
        selected: List[VisionFrame] = []
        seen_ids: set[str] = set()

        if eff_mode == "front_only":
            front = self.latest_by_camera.get("rgb_front")
            if front is not None:
                selected.append(front)
                seen_ids.add("rgb_front")
            else:
                # Fall back to newest available view only when front camera isn't present
                for cid in CANONICAL_CAMERA_ORDER:
                    if cid in self.latest_by_camera:
                        selected.append(self.latest_by_camera[cid])
                        seen_ids.add(cid)
                        break
        else:
            for cid in CANONICAL_CAMERA_ORDER:
                fr = self.latest_by_camera.get(cid)
                if fr is not None:
                    selected.append(fr)
                    seen_ids.add(cid)
            if not selected and self.ring_buffer:
                selected = self.get_recent_keyframes(now_ts, limit=2 if is_visual_query else 1)

        # Include any explicit uploaded / browser stream frame while prioritizing rgb_front (never drop front view!)
        uploads: List[VisionFrame] = []
        for cid, fr in self.latest_by_camera.items():
            if cid not in seen_ids and cid in ("browser_upload", "browser_stream", "upload"):
                uploads.append(fr)
                seen_ids.add(cid)
            elif cid not in seen_ids and eff_mode != "front_only" and len(selected) < 3:
                selected.append(fr)
                seen_ids.add(cid)
        if uploads:
            # Keep rgb_front at slot 0 when capping to 3 total views (replace rear view first if needed)
            if len(selected) + len(uploads) > 3 and selected:
                keep_slots = max(1, 3 - len(uploads))
                selected = selected[:keep_slots]
            selected.extend(uploads[: max(1, 3 - len(selected))])
        return selected[:3]

    def stats(self, now_ts: float) -> Dict[str, object]:
        self._evict_expired(now_ts)
        return {
            "accepted_frames": self.accepted_frames,
            "dropped_frames": self.dropped_frames,
            "ring_buffer_len": len(self.ring_buffer),
            "current_target_fps": self.current_target_fps(now_ts),
            "boost_active": self.is_boost_active(now_ts),
            "multiview_mode": self.multiview_mode,
            "cameras_online": [c for c in CANONICAL_CAMERA_ORDER if c in self.latest_by_camera],
        }
