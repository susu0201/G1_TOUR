"""Stage 3 AimDK X2 HAL implementation (aimdk_msgs v0.9.0.7) for real AgiBot Lingxi X2 Ultra hardware."""

from __future__ import annotations

import math
import os
import queue
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from .agent_voice_ctl import read_builtin_voice_status, set_builtin_voice
from .audio_utils import wav_bytes_to_pcm16k
from .base_hal import (
    AgiBotX2HAL,
    AudioFrontEndStatus,
    HalCapabilities,
    NavStatus,
    Pose2D,
    SpeechRequest,
)
from .gesture_catalog import (
    DEFAULT_EMOJI_PRIORITY,
    EXPRESSION_EMOJI_MAP,
    GESTURE_ALIAS_MAP,
    GESTURE_FALLBACK_AREAS,
    GESTURE_PRESET_MAP,
    PRESET_EXPRESSIONS,
    PRESET_GESTURES,
    SPEAKING_ACCOMPANIMENT_GESTURES,
    SPEAKING_RANDOM_AREAS,
    SPEAKING_RANDOM_MOTION_ID,
    _CN_GESTURE_PHRASE_RULES,
    get_preset_gestures,
    resolve_gesture_id,
)
from .lidar_safety import (
    HEAD_DEPTH_INTRINSICS,
    SafetyObservation,
    compute_directional_obstacles_from_xyz,
    compute_front_obstacle_from_xyz,
    compute_head_depth_front_obstacle_m,
    extract_pointcloud2_xyz as _extract_pointcloud2_xyz,
    fuse_front_obstacle_m,
    parse_camera_info_intrinsics,
    transform_chest_lidar_to_base,
)


from .hal_audio_mixin import AimDKAudioMixin
from .hal_constants import (
    _DANGEROUS_MC_ACTION_TOKENS,
    _wrap_angle_rad,
    _yaw_from_quat,
    EXCLUSIVE_BLOCKED_INPUT_SOURCES,
    FORWARD_OBSTACLE_BRAKE_M,
    FORWARD_OBSTACLE_SLOWDOWN_M,
    GESTURE_ALLOWED_MC_ACTION_VALUES,
    GESTURE_ALLOWED_MC_ACTIONS,
    GESTURE_BLOCKED_MC_ACTION_VALUES,
    GESTURE_BLOCKED_MC_ACTIONS,
    GESTURE_COOLDOWN_S,
    GESTURE_STATIONARY_LOCO_ACTIONS,
    GESTURE_STATIONARY_LOCO_VALUES,
    HYBRID_FAST_MAX_CHARS,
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
    POST_MOTION_GESTURE_SETTLE_S,
    PRE_MOTION_WAIST_IDLE_TIMEOUT_S,
    UNBOUNDED_MAX_DX_M,
    UNBOUNDED_MAX_DY_M,
    UNBOUNDED_MAX_TURN_DEG,
    UNBOUNDED_MIN_DX_M,
    VALID_TTS_ENGINE_MODES,
)
from .hal_gesture_mixin import AimDKGestureMixin
from .hal_motion_mixin import AimDKMotionMixin


class AimDKX2HAL(AimDKMotionMixin, AimDKGestureMixin, AimDKAudioMixin, AgiBotX2HAL):
    """Real Lingxi X2 Ultra AimDK HAL adapter (runs natively onboard Orin 16GB)."""

    PCM_CHUNK_BYTES = 14400  # 450ms @ 16kHz 16-bit mono (matches native hal_audio push cadence)
    PCM_BYTES_PER_SEC = 32000
    PREBUFFER_LEAD_S = 1.2
    BURST_SLEEP_S = 0.002

    def __init__(
        self,
        node: Any = None,
        prefer_official_nav: bool = True,
        disable_builtin_cloud: bool = True,
        enable_locomotion: bool = False,
        enable_gestures: bool = False,
        max_speed_mps: float = 0.5,
        brain_server_url: str = "",
        gesture_cooldown_s: float = GESTURE_COOLDOWN_S,
    ) -> None:
        self.node = node
        self.prefer_official_nav = prefer_official_nav
        self.disable_builtin_cloud = disable_builtin_cloud
        self.enable_locomotion = enable_locomotion
        self.enable_gestures = enable_gestures
        self.unbounded_motion: bool = False
        self.auto_speaking_gestures: bool = True
        self.tts_engine_mode: str = "cosyvoice_stream"
        self.max_speed_mps = min(float(max_speed_mps), 0.5)
        self.brain_server_url = brain_server_url.rstrip("/")
        self.gesture_cooldown_s = max(0.0, float(gesture_cooldown_s))

        self._lock = threading.Lock()
        self._muted = False
        self._estop = False
        self._door_blocked = False
        self._crowd_blocked = False

        # Compatibility audit logs for fsm_node._flush_speech_history & tests
        self.speech_history: List[SpeechRequest] = []
        self.gesture_history: List[str] = []
        self.expression_history: List[str] = []

        self._nav_status = NavStatus()
        self._current_pose = Pose2D()
        self._target_pose: Optional[Pose2D] = None
        self._task_seq = int(time.time() * 100) & 0xFFFFFFFF

        # Live hardware telemetry state
        self._ros_connected = False
        self._battery_pct: Optional[int] = None
        self._battery_voltage: Optional[float] = None
        self._battery_current: Optional[float] = None
        self._chassis_temp_c: Optional[float] = None
        self._bms_status_bits: int = 0
        self._mc_action_desc: str = "UNKNOWN"
        self._mc_action_value: int = 0
        self._mc_fsm_state: int = 0
        self._mc_input_source: str = ""
        self._mc_max_forward: float = 0.0
        self._mc_motion_player_state: int = 0  # 0=IDLE,1=PRE_PLAYING,2=PLAYING,3=INTERRUPTING,4=ERROR
        self._mc_motion_area: int = 0
        self._mc_motion_name: str = ""
        self._stop_event = threading.Event()
        self._onboard_focus_timer: Optional[threading.Timer] = None
        self._alert_count: int = 0
        self._head_yaw_rad: float = 0.0
        self._last_gesture_ts: float = -1e9
        self._last_gesture_task_id: int = 0
        self._last_gesture_reject_reason: str = ""
        self._last_gesture_rpc_status: Dict[str, Any] = {}
        self._gesture_generation = 0
        self._auto_owner = None
        self._gesture_finish: Dict[str, Any] = {}
        self._pcm_started_epoch = -1
        self._last_pmu_ts: float = 0.0
        self._last_mc_ts: float = 0.0
        self._last_odom_ts: float = 0.0
        self._last_slam_odom_ts: float = 0.0
        self._last_prior_reloc_odom_ts: float = 0.0
        self._last_pnc_ts: float = 0.0
        self._pnc_task_id = None
        self._verified_official_map_id = None  # No PNC until working map + relocalization are verified.
        self._odom_stamps = {}
        self._odom_source = ''
        self._official_pose_ts = 0.0
        self._local_vqe_active: bool = False
        self._audio_frontend_source: str = "unknown"
        self._audio_vqe_stream_id: int = 0
        self._audio_vqe_rx_count: int = 0
        self._audio_capture_layout: str = ""
        self._audio_noise_floor: float = 0.0
        self._mic_source: Optional[int] = None
        self._last_head_joint_mono: float = 0.0
        self._sensors = {s: SafetyObservation(s) for s in ("lidar", "rgbd")}
        self._last_safety_rejection: Dict[str, Any] = {}
        self._last_lidar_mono: float = 0.0
        self._last_full_lidar_mono: float = -1e9
        self._last_downsampled_lidar_mono: float = -1e9
        self._last_head_depth_mono: float = -1e9
        self._head_depth_intrinsics = HEAD_DEPTH_INTRINSICS
        self._enable_head_depth_safety = os.getenv("X2_ENABLE_HEAD_DEPTH_SAFETY", "1").strip().lower() not in {
            "0", "false", "off", "no",
        }
        self._lidar_sub_bound: bool = False
        self._full_lidar_sub: Any = None
        self._head_depth_sub: Any = None
        self._safety_sub_qos: Any = None
        self._safety_msg_types: Optional[tuple[Any, Any]] = None
        self._safety_sub_lock = threading.Lock()
        self._last_motion_end_mono: float = -1e9
        self._motion_epoch: int = 0
        self._motion_active: bool = False
        self._motion_cancel = threading.Event()
        self._motion_input_warm: bool = False
        self._motion_warm_timer: Optional[threading.Timer] = None
        self._last_motion_status: str = "idle"
        self._motion_history: List[Dict[str, Any]] = []
        self._speaking_gesture_idx: int = 0
        self._last_speaking_area: int = 0
        self._last_expression_ts: float = -1e9
        self._speaking_cadence_epoch: int = -1
        self._explicit_gesture_until_mono: float = 0.0
        self._available_mc_motions: List[Dict[str, Any]] = []
        self._nav_epoch: int = 0
        self._nav_cancel = threading.Event()
        self._nav_thread: Optional[threading.Thread] = None
        self._teleop_epoch: int = 0
        self._teleop_active: bool = False
        self._teleop_holds_input: bool = False
        self._teleop_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._teleop_deadline_mono: float = 0.0
        self._teleop_thread: Optional[threading.Thread] = None
        self._last_external_vel_mono: float = -1e9
        self._last_external_vel_source: str = ""

        # Audio playback / barge-in / agent cloud mode tracking
        self._playback_epoch: int = 0
        self._speaker_volume: int = 70
        self._active_turn_id: str = ""
        self._audio_focus_held: bool = False
        self._playback_active_until_mono: float = 0.0
        self._audio_queue: "queue.Queue[Tuple[int, str, bytes]]" = queue.Queue()
        self._audio_worker_thread: Optional[threading.Thread] = None
        self._active_tts_trace_id: str = ""
        self._suppress_speak_until: float = 0.0
        self._initial_agent_mode: str = "normal"
        self._current_agent_mode: str = "normal"
        self._effective_agent_mode: str = "unknown"
        self._agent_pid: Optional[int] = None
        self._cloud_mode_switched: bool = False

        # Lazy ROS 2 handles (None when instantiated on host without ROS)
        self._aimdk_bound = False
        raw_nav_pref = os.getenv("X2_NAV_BACKEND", "").strip().lower()
        self._nav_backend_explicit = raw_nav_pref in {"nav2", "official_pnc", "astar", "auto"}
        self._nav_backend_pref = raw_nav_pref if self._nav_backend_explicit else "nav2"
        self._allow_astar_fallback = os.getenv("X2_NAV_ALLOW_ASTAR_FALLBACK", "0").strip().lower() in {"1", "true", "yes", "on"}
        self._active_nav_task_id: str = ""
        self._active_nav_backend: str = ""
        self._nav2_client: Any = None
        self._nav2_goal_handle: Any = None
        self._pubs: Dict[str, Any] = {}
        self._srvs: Dict[str, Any] = {}
        self._msg_types: Dict[str, Any] = {}
        self._srv_types: Dict[str, Any] = {}

        if self.node is not None:
            self.attach_node(self.node)

    def attach_node(self, node: Any) -> None:
        """Bind ROS 2 publishers, subscribers, and AimDK service clients onto an existing rclpy Node."""
        self.node = node
        try:
            from geometry_msgs.msg import PoseStamped  # type: ignore
            from nav_msgs.msg import Odometry  # type: ignore
            from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # type: ignore
            from sensor_msgs.msg import CameraInfo, Image, PointCloud2  # type: ignore

            from aimdk_msgs.msg import (  # type: ignore
                AgentProperties,
                AgentPropertiesValue,
                AgentPropertyIdType,
                AlertCodeArray,
                AudioData,
                AudioInfo,
                AudioPlayback,
                CommonRequest,
                CommonTaskRequest,
                FocusRequester,
                McAction,
                McActionCommand,
                McCommonState,
                McControlArea,
                McLocomotionVelocity,
                McPresetMotion,
                MessageHeader,
                PlayTtsRequest,
                PmuState,
                PncTaskRequest,
                PncTaskResponse,
                RequestHeader,
                TtsPriorityLevel,
            )
            from aimdk_msgs.srv import (  # type: ignore
                AbandonAudioFocus,
                GetMcPresetMotionState,
                PlayEmoji,
                PlayTts,
                RequestAudioFocus,
                SetAgentPropertiesRequest,
                SetMcAction,
                SetMcPresetMotion,
                SetMute,
                StopAudioPlay,
                StopTtsTraceId,
            )
        except Exception as exc:
            self.node.get_logger().error(f"AimDKX2HAL failed to import ROS 2 / aimdk_msgs types: {exc}")
            return

        self._msg_types = {
            "PoseStamped": PoseStamped,
            "AgentProperties": AgentProperties,
            "AgentPropertiesValue": AgentPropertiesValue,
            "AgentPropertyIdType": AgentPropertyIdType,
            "AudioData": AudioData,
            "AudioInfo": AudioInfo,
            "AudioPlayback": AudioPlayback,
            "CommonRequest": CommonRequest,
            "CommonTaskRequest": CommonTaskRequest,
            "FocusRequester": FocusRequester,
            "McAction": McAction,
            "McActionCommand": McActionCommand,
            "McControlArea": McControlArea,
            "McLocomotionVelocity": McLocomotionVelocity,
            "McPresetMotion": McPresetMotion,
            "MessageHeader": MessageHeader,
            "PlayTtsRequest": PlayTtsRequest,
            "PncTaskRequest": PncTaskRequest,
            "RequestHeader": RequestHeader,
            "TtsPriorityLevel": TtsPriorityLevel,
        }
        self._srv_types = {
            "AbandonAudioFocus": AbandonAudioFocus,
            "GetMcPresetMotionState": GetMcPresetMotionState,
            "PlayEmoji": PlayEmoji,
            "PlayTts": PlayTts,
            "RequestAudioFocus": RequestAudioFocus,
            "SetAgentPropertiesRequest": SetAgentPropertiesRequest,
            "SetMcAction": SetMcAction,
            "SetMcPresetMotion": SetMcPresetMotion,
            "SetMute": SetMute,
            "StopAudioPlay": StopAudioPlay,
            "StopTtsTraceId": StopTtsTraceId,
        }

        be_volatile_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        be_latest_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        reliable_volatile_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=20,
        )

        cb_group = getattr(self.node, "_cb_group", None)
        # Telemetry & navigation subscriptions
        self.node.create_subscription(PmuState, "/aima/hal/pmu/state", self._on_pmu_state, be_volatile_qos)
        self.node.create_subscription(McCommonState, "/aima/mc/common/state", self._on_mc_state, be_volatile_qos)
        for name, topic, callback in (
            ('PlayStateChange', '/aima/hal/audio/play_state', self._on_pcm_state),
            ('TtsStatus', '/interaction/tts_status', self._on_tts_state),
        ):
            try:
                from aimdk_msgs import msg as messages
                self.node.create_subscription(getattr(messages, name), topic, callback, be_volatile_qos)
            except (ImportError, AttributeError) as exc:
                self.node.get_logger().warn(f'{name} unavailable; using audio deadline: {exc}')
        self.node.create_subscription(AlertCodeArray, "/aima/hds/alert_code_list", self._on_alert_list, be_volatile_qos)
        for odom_topic, odom_source in (
            ("/slam/localized_odom", "prior_reloc"),
            ("/slam/localization/odometry", "official"),
            ("/slam/lidar_loc", "official"),
            ("/slam/mapping/odometry", "official_mapping"),
            ("/Odometry", "slam"),
            ("/odometry", "slam"),
            ("/odom", "odom"),
        ):
            self.node.create_subscription(
                Odometry,
                odom_topic,
                lambda msg, src=odom_source: self._on_odom(msg, source=src),
                be_volatile_qos,
            )
        # Subscribe to both chest E1R LiDAR streams (preferring 10 Hz full-res over 2 Hz downsampled)
        # and fuse head Orbbec RGB-D depth to cover the low-height / near-field blind zone.
        self._lidar_sub_bound = True
        self._safety_sub_qos = be_latest_qos
        self._safety_msg_types = (PointCloud2, Image)
        self.node.create_subscription(
            PointCloud2,
            "/aima/hal/sensor/lidar_chest_front/lidar_pointcloud_down_sampling",
            lambda msg: self._on_chest_lidar(msg, downsampled=True),
            be_latest_qos,
        )
        if self._enable_head_depth_safety:
            self.node.create_subscription(
                CameraInfo,
                "/aima/hal/sensor/rgbd_head_front/depth_camera_info",
                self._on_head_depth_info,
                be_latest_qos,
            )
        self._sync_high_rate_safety_subs()
        self.node.create_subscription(
            PncTaskResponse, "/aima/pnc/pnc_task_response", self._on_pnc_response, be_volatile_qos
        )
        self.node.create_subscription(
            McLocomotionVelocity,
            "/aima/mc/locomotion/velocity",
            self._on_external_velocity,
            be_volatile_qos,
        )
        try:
            from aimdk_msgs.msg import JointStateArray  # type: ignore

            self.node.create_subscription(
                JointStateArray, "/aima/hal/joint/head/state", self._on_head_joint_state, be_latest_qos
            )
        except Exception:
            pass

        # Actuation & audio playback publishers
        self._pubs["audio_playback"] = self.node.create_publisher(
            AudioPlayback, "/aima/hal/audio/playback", reliable_volatile_qos
        )
        self._pubs["velocity"] = self.node.create_publisher(
            McLocomotionVelocity, "/aima/mc/locomotion/velocity", be_volatile_qos
        )
        self._pubs["pnc_request"] = self.node.create_publisher(
            PncTaskRequest, "/aima/te/pnc_task_request", be_volatile_qos
        )
        try:
            from nav2_msgs.action import NavigateToPose  # type: ignore
            from rclpy.action import ActionClient  # type: ignore
            from std_msgs.msg import String as RosString  # type: ignore

            self._msg_types["RosString"] = RosString
            self._msg_types["NavigateToPose"] = NavigateToPose
            # VOLATILE prevents replaying latched enable_locomotion=True across bridge restarts.
            volatile_reliable_qos = QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
                history=HistoryPolicy.KEEP_LAST,
                depth=5,
            )
            self._pubs["safety_gate"] = self.node.create_publisher(
                RosString, "/x2/safety_gate_state", volatile_reliable_qos
            )
            self._nav2_client = (
                ActionClient(self.node, NavigateToPose, "/navigate_to_pose", callback_group=cb_group)
                if cb_group is not None
                else ActionClient(self.node, NavigateToPose, "/navigate_to_pose")
            )
            self.node.create_timer(1.0, self._publish_safety_gate_state)
        except Exception:
            pass

        # AimDK RPC service clients
        srv_endpoints = {
            "play_emoji": (PlayEmoji, "/face_ui_proxy/play_emoji"),
            "set_preset_motion": (SetMcPresetMotion, "/aimdk_5Fmsgs/srv/SetMcPresetMotion"),
            "get_preset_motion_state": (GetMcPresetMotionState, "/aimdk_5Fmsgs/srv/GetMcPresetMotionState"),
            "set_mc_action": (SetMcAction, "/aimdk_5Fmsgs/srv/SetMcAction"),
            "play_tts": (PlayTts, "/aimdk_5Fmsgs/srv/PlayTts"),
            "stop_audio": (StopAudioPlay, "/aimdk_5Fmsgs/srv/StopAudioPlay"),
            "stop_tts": (StopTtsTraceId, "/aimdk_5Fmsgs/srv/StopTtsTraceId"),
            "audio_focus": (RequestAudioFocus, "/aimdk_5Fmsgs/srv/RequestAudioFocus"),
            "abandon_audio_focus": (AbandonAudioFocus, "/aimdk_5Fmsgs/srv/AbandonAudioFocus"),
            "set_mute": (SetMute, "/aimdk_5Fmsgs/srv/SetMute"),
            "set_agent_props": (SetAgentPropertiesRequest, "/aimdk_5Fmsgs/srv/SetAgentPropertiesRequest"),
        }
        for key, (srv_cls, srv_name) in srv_endpoints.items():
            self._srvs[key] = (
                self.node.create_client(srv_cls, srv_name, callback_group=cb_group)
                if cb_group is not None
                else self.node.create_client(srv_cls, srv_name)
            )

        def _bind_opt_clients(specs: tuple) -> None:
            import importlib
            try:
                msg_mod = importlib.import_module("aimdk_msgs.msg")
                srv_mod = importlib.import_module("aimdk_msgs.srv")
                for attr, is_srv in specs:
                    cls = getattr(srv_mod if is_srv else msg_mod, attr)
                    (self._srv_types if is_srv else self._msg_types)[attr] = cls
                for attr, key, endpoint in specs_srv:
                    cls = self._srv_types[attr]
                    self._srvs[key] = (
                        self.node.create_client(cls, endpoint, callback_group=cb_group)
                        if cb_group is not None
                        else self.node.create_client(cls, endpoint)
                    )
            except Exception:
                pass

        try:
            from aimdk_msgs.msg import VolumeChange  # type: ignore

            self.node.create_subscription(
                VolumeChange, "/aima/hal/audio/volume", self._on_volume_change, be_volatile_qos
            )
        except Exception:
            pass

        opt_groups = (
            (
                (("GetVolume", True), ("SetVolume", True)),
                (("GetVolume", "get_volume", "/aimdk_5Fmsgs/srv/GetVolume"), ("SetVolume", "set_volume", "/aimdk_5Fmsgs/srv/SetVolume")),
            ),
            (
                (("GetMicSourceRequest", True),),
                (("GetMicSourceRequest", "get_mic_source", "/aimdk_5Fmsgs/srv/GetMicSourceRequest"),),
            ),
            (
                (("McInputAction", False), ("McInputSource", False), ("SetMcInputSource", True)),
                (("SetMcInputSource", "set_mc_input_source", "/aimdk_5Fmsgs/srv/SetMcInputSource"),),
            ),
            (
                (("McMotion", False), ("McMotionType", False), ("GetMcMotions", True), ("SetMcMotion", True)),
                (("GetMcMotions", "get_mc_motions", "/aimdk_5Fmsgs/srv/GetMcMotions"), ("SetMcMotion", "set_mc_motion", "/aimdk_5Fmsgs/srv/SetMcMotion")),
            ),
        )
        for specs, specs_srv in opt_groups:
            _bind_opt_clients(specs)

        self._aimdk_bound = True
        self._ros_connected = True
        if hasattr(self, "_publish_safety_gate_state"):
            self._publish_safety_gate_state()
        if "set_mute" in self._srvs:
            srv_cls = self._srv_types["SetMute"]
            self._call_service_async(
                "set_mute",
                srv_cls.Request(request=self._make_common_request(), is_mute=False),
            )
        self.node.get_logger().info(
            f"AimDKX2HAL bound (locomotion={self.enable_locomotion}, gestures={self.enable_gestures}, "
            f"disable_builtin_cloud={self.disable_builtin_cloud})"
        )

        if self.disable_builtin_cloud:
            threading.Thread(target=self._init_builtin_cloud_switch, daemon=True).start()
        if "get_mic_source" in self._srvs:
            threading.Thread(target=self._query_mic_source_once, daemon=True).start()
        if "get_volume" in self._srvs:
            threading.Thread(target=self._query_volume_once, daemon=True).start()
        if "get_mc_motions" in self._srvs:
            threading.Thread(target=self._query_mc_motions_once, daemon=True).start()

    def _sync_high_rate_safety_subs(self) -> None:
        """Create/destroy high-rate full pointcloud & depth subs only while locomotion or motion is active."""
        if not getattr(self, "_lidar_sub_bound", False) or self.node is None:
            return
        qos = getattr(self, "_safety_sub_qos", None)
        msg_types = getattr(self, "_safety_msg_types", None)
        if qos is None or msg_types is None:
            return
        pc2_type, img_type = msg_types
        need_safety = bool(
            getattr(self, "enable_locomotion", False)
            or getattr(self, "_motion_active", False)
            or getattr(self, "_teleop_active", False)
        )
        lock = getattr(self, "_safety_sub_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._safety_sub_lock = lock
        with lock:
            if need_safety:
                if self._full_lidar_sub is None:
                    self._full_lidar_sub = self._safe_create_sub(
                        pc2_type, "/aima/hal/sensor/lidar_chest_front/lidar_pointcloud",
                        lambda msg: self._on_chest_lidar(msg, downsampled=False), qos,
                    )
                if self._enable_head_depth_safety and self._head_depth_sub is None:
                    self._head_depth_sub = self._safe_create_sub(
                        img_type, "/aima/hal/sensor/rgbd_head_front/depth_image", self._on_head_depth, qos,
                    )
            else:
                for attr in ("_full_lidar_sub", "_head_depth_sub"):
                    sub = getattr(self, attr, None)
                    if sub is not None:
                        try:
                            self.node.destroy_subscription(sub)
                        except Exception:
                            pass
                        setattr(self, attr, None)

    def _safe_create_sub(self, msg_type: Any, topic: str, cb: Any, qos: Any) -> Any:
        try:
            return self.node.create_subscription(msg_type, topic, cb, qos)
        except Exception:
            return None

    # --- Telemetry Callbacks ---

    def _on_pmu_state(self, msg: Any) -> None:
        with self._lock:
            self._last_pmu_ts = time.time()
            self._battery_pct = int(getattr(msg, "battery_remaining_capacity_percentage", 0))
            self._battery_voltage = round(float(getattr(msg, "battery_pack_voltage", 0.0)), 2)
            self._battery_current = round(float(getattr(msg, "battery_current", 0.0)), 2)
            self._chassis_temp_c = round(float(getattr(msg, "battery_temperature", 0.0)), 1)
            self._bms_status_bits = int(getattr(msg, "bms_status_bits", 0))

    def _on_mc_state(self, msg: Any) -> None:
        with self._lock:
            self._last_mc_ts = time.time()
            action_info = getattr(msg, "action_info", None)
            if action_info is not None:
                desc = str(getattr(action_info, "action_desc", "") or "UNKNOWN")
                self._mc_action_desc = desc
                cur_act = getattr(action_info, "current_action", None)
                if cur_act is not None:
                    self._mc_action_value = int(getattr(cur_act, "value", 0))
            fsm_state = getattr(msg, "fsm_state", None)
            if fsm_state is not None:
                self._mc_fsm_state = int(getattr(fsm_state, "current_state", 0))
            in_src = getattr(msg, "input_source", None)
            if in_src is not None:
                self._mc_input_source = str(getattr(in_src, "name", "") or "")
            spd = getattr(msg, "speed_status", None)
            if spd is not None:
                fb = getattr(spd, "forward_bounds", None)
                if fb is not None:
                    self._mc_max_forward = float(getattr(fb, "max_value", 0.0))
            mstat = getattr(msg, "motion_status", None)
            if mstat is not None:
                ps = getattr(mstat, "player_state", None)
                self._mc_motion_player_state = int(getattr(ps, "value", ps) or 0) if ps is not None else 0
                ca = getattr(mstat, "control_area", None)
                self._mc_motion_area = int(getattr(ca, "value", ca) or 0) if ca is not None else 0
                self._mc_motion_name = str(getattr(mstat, "motion", "") or "")
                if self._auto_owner:
                    if self._mc_motion_player_state in (1, 2, 3):
                        self._auto_owner['seen'] = True
                    elif self._mc_motion_player_state == 0 and self._auto_owner['seen']:
                        self._auto_owner = None
                        self._gesture_finish = {'status': 'natural_idle', 'ts': time.time()}
                if self._mc_motion_player_state == 0 and self._gesture_finish.get('waiting_idle'):
                    self._gesture_finish.update(waiting_idle=False, idle_ts=time.time())

    def _on_head_joint_state(self, msg: Any) -> None:
        now_mono = time.monotonic()
        if (now_mono - self._last_head_joint_mono) < 0.2:
            return
        self._last_head_joint_mono = now_mono
        joints = getattr(msg, "joints", None)
        if joints is None:
            return
        for idx, j in enumerate(joints):
            name = str(getattr(j, "name", "") or "").lower()
            if "yaw" in name or "pan" in name or (idx == 0 and not name):
                with self._lock:
                    self._head_yaw_rad = float(getattr(j, "position", 0.0))
                    self._last_head_joint_ts = time.time()
                return

    def _on_alert_list(self, msg: Any) -> None:
        codes = getattr(msg, "alert_code_list", None) or getattr(msg, "codes", None) or []
        with self._lock:
            self._alert_count = len(codes)

    def _on_external_velocity(self, msg: Any) -> None:
        src = str(getattr(msg, "source", "") or "").strip()
        if not src or src.lower() == MC_INPUT_SOURCE_NAME:
            return
        vx = abs(float(getattr(msg, "forward_velocity", 0.0) or 0.0))
        vy = abs(float(getattr(msg, "lateral_velocity", 0.0) or 0.0))
        wz = abs(float(getattr(msg, "angular_velocity", 0.0) or 0.0))
        if vx > 0.02 or vy > 0.02 or wz > 0.02:
            with self._lock:
                self._last_external_vel_mono = time.monotonic()
                self._last_external_vel_source = src

    def _record_sensor(self, obs: SafetyObservation, msg: Any, mono: float) -> None:
        obs.received = time.time()
        stamp = getattr(getattr(msg, 'header', None), 'stamp', None)
        if stamp is not None:
            obs.stamp = stamp.sec + stamp.nanosec * 1e-9
            if obs.stamp and abs(obs.received - obs.stamp) > 2.0:
                obs.error = 'stale_frame'
        with self._lock:
            previous = self._sensors[obs.source]
            if obs.error:
                obs.valid_at, obs.valid_mono = previous.valid_at, previous.valid_mono
            else:
                obs.valid_at, obs.valid_mono = obs.received, mono
            self._sensors[obs.source] = obs
        if obs.error and obs.error != previous.error and self.node is not None:
            self.node.get_logger().warn(f'safety source={obs.source} invalid={obs.error}')

    def _front_reading(self, now: float) -> Tuple[Optional[float], str]:
        return min(((s.distance, s.source) for s in self._sensors.values()
                    if s.fresh(now) and s.distance is not None), default=(None, ''))

    def _on_chest_lidar(self, msg: Any, *, downsampled: bool = False) -> None:
        now_mono = time.monotonic()
        if downsampled:
            self._last_downsampled_lidar_mono = now_mono
            if (now_mono - self._last_full_lidar_mono) < 1.5:
                return  # Prefer 10 Hz full-res chest E1R over 2 Hz sparse downsampled stream
        # 10 Hz when actively moving/teleoperating, ~3.3 Hz unlocked-idle, 2 Hz when locked to save CPU
        min_period = 0.10 if (self._motion_active or self._teleop_active) else (0.30 if self.enable_locomotion else 0.50)
        if (now_mono - self._last_lidar_mono) < min_period:
            return
        obs = SafetyObservation('lidar', error='')
        try:
            import numpy as np
            raw_pts = _extract_pointcloud2_xyz(msg)
            if len(raw_pts) < 6 or np.count_nonzero(np.isfinite(raw_pts).all(axis=1) & (np.asarray(raw_pts)[:, 0] > 0)) < 6:
                raise ValueError('no_valid_returns')
            pts = transform_chest_lidar_to_base(raw_pts)
            obs.distance, obs.left, obs.right = compute_directional_obstacles_from_xyz(pts, evidence=obs.evidence)
            obs.evidence['downsampled'] = downsampled
        except Exception as exc:
            obs.error = f'decode:{exc}'
        self._record_sensor(obs, msg, now_mono)
        if not obs.error:
            self._last_lidar_mono = now_mono
            if not downsampled:
                self._last_full_lidar_mono = now_mono
        elif not downsampled:
            self._last_full_lidar_mono = -1e9

    def _on_head_depth_info(self, msg: Any) -> None:
        intr, reason = parse_camera_info_intrinsics(msg)
        if intr is not None:
            with self._lock:
                self._head_depth_intrinsics = intr
                self._head_depth_info_valid = True
        else:
            with self._lock:
                self._head_depth_info_valid = False
            if self.node is not None:
                now_m = time.monotonic()
                if (now_m - getattr(self, "_last_depth_info_warn_mono", -1e9)) >= 5.0:
                    self._last_depth_info_warn_mono = now_m
                    self.node.get_logger().warn(f"Ignored invalid head CameraInfo: {reason}")

    def _on_head_depth(self, msg: Any) -> None:
        if not self._enable_head_depth_safety:
            return
        now_mono = time.monotonic()
        min_period = 0.10 if (self._motion_active or self._teleop_active) else (0.30 if self.enable_locomotion else 0.50)
        if (now_mono - self._last_head_depth_mono) < min_period:
            return
        obs = SafetyObservation('rgbd', error='')
        try:
            import numpy as np  # type: ignore

            h = int(getattr(msg, "height", 0))
            w = int(getattr(msg, "width", 0))
            step = int(getattr(msg, "step", 0))
            enc = str(getattr(msg, "encoding", "16UC1") or "16UC1").lower()
            raw = bytes(getattr(msg, "data", b"") or b"")
            if h <= 0 or w <= 0 or not raw or enc not in ('16uc1', 'mono16', '32fc1'):
                raise ValueError('invalid_depth_frame')
            if "32fc1" in enc:
                row_elems = max(w, step // 4) if step else w
                dt = '>f4' if getattr(msg, 'is_bigendian', False) else '<f4'
                arr = np.frombuffer(raw, dtype=dt, count=h * row_elems).reshape(h, row_elems)[:, :w]
                u16 = np.clip(np.rint(np.where(np.isfinite(arr) & (arr > 0.0), arr * 1000.0, 0.0)), 0, 65535).astype(
                    np.uint16
                )
            else:
                dt = ">u2" if getattr(msg, "is_bigendian", 0) else "<u2"
                row_elems = max(w, step // 2) if step else w
                u16 = np.frombuffer(raw, dtype=dt, count=h * row_elems).reshape(h, row_elems)[:, :w]
            with self._lock:
                info_ok = bool(getattr(self, "_head_depth_info_valid", True))
                fx, fy, cx, cy, iw, ih = self._head_depth_intrinsics
                hyaw = self._head_yaw_rad
            if not info_ok:
                obs.error = 'invalid_camera_info'
            else:
                obs.distance = compute_head_depth_front_obstacle_m(
                    u16, fx=fx, fy=fy, cx=cx, cy=cy, intrinsics_size=(iw, ih), head_yaw_rad=hyaw, evidence=obs.evidence
                )
                if not obs.evidence.get('valid_depth', obs.evidence.get('valid_points')):
                    obs.error = str(obs.evidence.get('error') or 'no_valid_depth')
        except Exception as exc:
            obs.error = f'decode:{exc}'
        self._record_sensor(obs, msg, now_mono)
        if not obs.error:
            self._last_head_depth_mono = now_mono

    def _on_odom(self, msg: Any, source: str = "slam") -> None:
        pose = msg.pose.pose
        yaw = _yaw_from_quat(pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w)
        now = time.time()
        stamp = getattr(getattr(msg, 'header', None), 'stamp', None)
        if stamp and abs(now - stamp.sec - stamp.nanosec * 1e-9) > 1.0:
            return
        if not all(math.isfinite(v) for v in (pose.position.x, pose.position.y, yaw)):
            return
        with self._lock:
            if stamp:
                ns = stamp.sec * 10**9 + stamp.nanosec
                if ns <= self._odom_stamps.get(source, 0):
                    return
                self._odom_stamps[source] = ns
            prior_ts = float(getattr(self, "_last_prior_reloc_odom_ts", 0.0) or 0.0)
            if source == "prior_reloc":
                self._last_prior_reloc_odom_ts = now
                self._last_slam_odom_ts = now
            elif source in ('official', 'official_mapping', 'slam'):
                if source == 'official':
                    self._official_pose_ts = now
                if (now - prior_ts) <= 2.0 or (source == 'slam' and now - self._official_pose_ts <= 1.):
                    return
                self._last_slam_odom_ts = now
            elif (now - prior_ts) <= 2.0 or (now - self._last_slam_odom_ts) <= 2.0:
                return
            self._last_odom_ts = now
            self._odom_source = source
            self._current_pose = Pose2D(x=float(pose.position.x), y=float(pose.position.y), yaw=yaw)
            self._nav_status.current_pose = self._current_pose
            if self._target_pose is not None:
                dx = self._target_pose.x - self._current_pose.x
                dy = self._target_pose.y - self._current_pose.y
                self._nav_status.distance_remaining_m = round(math.hypot(dx, dy), 3)

    def _on_pnc_response(self, msg: Any) -> None:
        st = int(getattr(msg, "task_status", 0))
        with self._lock:
            if self._pnc_task_id is None or getattr(msg, 'task_id', None) != self._pnc_task_id:
                return
            if getattr(msg, 'map_id', None) != self._verified_official_map_id or getattr(msg, 'task_type', 1) != 1:
                return
            self._last_pnc_ts = time.time()
            terminal = st in (4, 2, 17, 18, 22, 31)
            if terminal:
                self._pnc_task_id = None
                self._active_nav_task_id = ""
                self._active_nav_backend = ""
                self._active_nav_max_speed_mps = 0.0
            if st == 4:  # TASK_STATUS_FINISHED
                self._nav_status.state = "ARRIVED"
                self._nav_status.lifecycle_state = "Succeeded"
                self._nav_status.distance_remaining_m = 0.0
                self._nav_status.crowd_blocked = False
                self._nav_status.reason = "official_pnc_finished"
            elif st in (14, 15, 16):  # *_WITH_HUMAN
                self._nav_status.state = "BLOCKED_CROWD"
                self._nav_status.lifecycle_state = "Running"
                self._nav_status.crowd_blocked = True
                self._nav_status.reason = f"pnc_human_block_{st}"
            elif st in (2, 17, 18, 22, 31):  # FAILED / ABORT
                self._nav_status.state = "FAILED"
                self._nav_status.lifecycle_state = "Failed"
                self._nav_status.reason = f"pnc_failed_{st}"
            elif st == 1:
                self._nav_status.state = "NAVIGATING"
                self._nav_status.lifecycle_state = "Running"
                self._nav_status.crowd_blocked = False
                self._nav_status.reason = "official_pnc_running"
        if terminal and hasattr(self, "_publish_safety_gate_state"):
            self._publish_safety_gate_state()

    def mark_local_vqe_active(
        self,
        active: bool = True,
        *,
        source: str = "",
        stream_id: int = 0,
        vqe_rx_count: int = 0,
        capture_layout: str = "",
        noise_floor: float = 0.0,
    ) -> None:
        with self._lock:
            self._local_vqe_active = bool(active)
            if source:
                self._audio_frontend_source = str(source)
            elif active:
                self._audio_frontend_source = "vqe_primary"
            if stream_id or source == "vqe_primary":
                self._audio_vqe_stream_id = int(stream_id)
            if vqe_rx_count:
                self._audio_vqe_rx_count = int(vqe_rx_count)
            if capture_layout:
                self._audio_capture_layout = str(capture_layout)
            if noise_floor > 0.0:
                self._audio_noise_floor = float(noise_floor)

    def suppress_next_speak(self, window_s: float = 4.0) -> None:
        with self._lock:
            self._suppress_speak_until = time.time() + max(0.0, window_s)

    # --- Internal ROS 2 Helpers ---

    def _now_time_msg(self) -> Any:
        if self.node is None:
            return None
        return self.node.get_clock().now().to_msg()

    def _make_common_request(self) -> Any:
        req_hdr = self._msg_types["RequestHeader"](stamp=self._now_time_msg())
        return self._msg_types["CommonRequest"](header=req_hdr)

    def _call_service_async(self, client_key: str, request: Any, wait_timeout_s: float = 0.5) -> None:
        client = self._srvs.get(client_key)
        if client is None:
            return
        if not client.service_is_ready():
            if wait_timeout_s <= 0.0 or not client.wait_for_service(timeout_sec=wait_timeout_s):
                return
        client.call_async(request)

    def _call_service_sync(
        self,
        client_key: str,
        request: Any,
        timeout_s: float = 2.0,
        spin_node: bool = False,
    ) -> Any:
        client = self._srvs.get(client_key)
        if client is None or not client.wait_for_service(timeout_sec=min(timeout_s, 1.0)):
            return None
        fut = client.call_async(request)
        deadline = time.monotonic() + timeout_s
        while not fut.done() and time.monotonic() < deadline:
            if spin_node and self.node is not None:
                try:
                    import rclpy  # type: ignore

                    if rclpy.ok():
                        rclpy.spin_once(self.node, timeout_sec=0.02)
                        continue
                except Exception:
                    pass
            time.sleep(0.02)
        return fut.result() if fut.done() else None

    def _on_volume_change(self, msg: Any) -> None:
        val = getattr(msg, "audio_volume", getattr(msg, "volume", None))
        if val is not None:
            try:
                with self._lock:
                    self._speaker_volume = max(0, min(100, int(val)))
            except (TypeError, ValueError):
                pass

    def _query_audio_config_once(
        self, srv_key: str, cls_key: str, *, with_common_req: bool, field_name: str, on_value: Any
    ) -> None:
        client = self._srvs.get(srv_key)
        srv_cls = self._srv_types.get(cls_key)
        if client is None or srv_cls is None:
            return
        try:
            if not client.service_is_ready() and not client.wait_for_service(timeout_sec=2.0):
                return
            req = srv_cls.Request(request=self._make_common_request()) if with_common_req else srv_cls.Request()
            fut = client.call_async(req)

            def _on_done(f: Any) -> None:
                try:
                    resp = f.result()
                    if resp is not None and hasattr(resp, field_name):
                        on_value(getattr(resp, field_name))
                except Exception:
                    pass

            if hasattr(fut, "add_done_callback"):
                fut.add_done_callback(_on_done)
        except Exception:
            pass

    def _query_volume_once(self) -> None:
        def _set_vol(v: Any) -> None:
            with self._lock:
                self._speaker_volume = max(0, min(100, int(v)))

        self._query_audio_config_once(
            "get_volume", "GetVolume", with_common_req=True, field_name="audio_volume", on_value=_set_vol
        )

    def _query_mic_source_once(self) -> None:
        def _set_mic(v: Any) -> None:
            with self._lock:
                self._mic_source = int(v)

        self._query_audio_config_once(
            "get_mic_source", "GetMicSourceRequest", with_common_req=False, field_name="mic_source", on_value=_set_mic
        )

    def _init_builtin_cloud_switch(self) -> None:
        try:
            st_before = read_builtin_voice_status()
            if st_before.get("configured_mode") in ("normal", "only_voice"):
                self._initial_agent_mode = str(st_before["configured_mode"])
            elif st_before.get("effective_mode") in ("normal", "only_voice"):
                self._initial_agent_mode = str(st_before["effective_mode"])
            res = set_builtin_voice(
                enabled=False,
                set_property_fn=lambda mode: self._apply_agent_run_mode(mode, sync=False),
            )
            self._current_agent_mode = str(res.get("configured_mode") or "only_voice")
            self._effective_agent_mode = str(res.get("effective_mode") or self._current_agent_mode)
            self._agent_pid = res.get("agent_pid")
            self._cloud_mode_switched = True
            if self.node is not None:
                self.node.get_logger().info(f"Built-in cloud switch init: {res.get('message')}")
        except Exception as exc:
            if self.node is not None:
                self.node.get_logger().warn(f"Failed initial agent run_mode switch: {exc}")

    def _apply_agent_run_mode(self, mode: str, sync: bool = False) -> bool:
        if not self._aimdk_bound:
            return False
        set_cls = self._srv_types["SetAgentPropertiesRequest"]
        props_cls = self._msg_types["AgentProperties"]
        val_cls = self._msg_types["AgentPropertiesValue"]
        id_cls = self._msg_types["AgentPropertyIdType"]
        req = set_cls.Request(
            header=self._make_common_request(),
            contents=props_cls(properties=[val_cls(key=id_cls(value=2), value=mode)]),
        )
        if sync:
            resp = self._call_service_sync("set_agent_props", req, timeout_s=2.0, spin_node=True)
            ok = resp is not None
        else:
            self._call_service_async("set_agent_props", req)
            ok = True
        if ok:
            self._current_agent_mode = mode
        return ok

    # --- AgiBotX2HAL Contract ---

    def get_capabilities(self) -> HalCapabilities:
        now = time.time()
        official_nav = 0 <= now - self._official_pose_ts < 1.0
        return HalCapabilities(
            backend_name="aimdk_x2_hal",
            supports_official_slam=self.prefer_official_nav and official_nav,
            supports_linkcraft_gestures=True,
            supports_head_expression_screen=True,
            supports_local_vqe=True,
        )

    def get_audio_frontend_status(self) -> AudioFrontEndStatus:
        return AudioFrontEndStatus(
            builtin_cloud_disabled=self.disable_builtin_cloud and (not self._aimdk_bound or self._current_agent_mode == "only_voice"),
            local_vqe_active=self._local_vqe_active,
            aec_enabled=self._local_vqe_active,
            noise_suppression_enabled=self._local_vqe_active,
            notes=f"agent_run_mode={self._current_agent_mode}",
        )

    def set_builtin_cloud_interaction(self, enabled: bool) -> AudioFrontEndStatus:
        self.disable_builtin_cloud = not enabled
        target_mode = "normal" if enabled else "only_voice"
        if enabled:
            self.stop_speaking()
        if self._aimdk_bound:
            try:
                res = set_builtin_voice(
                    enabled=bool(enabled),
                    set_property_fn=lambda mode: self._apply_agent_run_mode(mode, sync=False),
                )
                self._current_agent_mode = str(res.get("configured_mode") or target_mode)
                self._effective_agent_mode = str(res.get("effective_mode") or self._current_agent_mode)
                self._agent_pid = res.get("agent_pid")
            except Exception as exc:
                if self.node is not None:
                    self.node.get_logger().warn(f"set_builtin_cloud_interaction failed: {exc}")
                self._apply_agent_run_mode(target_mode, sync=False)
        else:
            self._current_agent_mode = target_mode
            self._effective_agent_mode = target_mode
        return self.get_audio_frontend_status()

    def shutdown(self) -> None:
        """Stop active playback/motion, signal worker threads, and restore agent run_mode."""
        self._stop_event.set()
        self.stop_speaking()
        self.stop_motion(reason="hal_shutdown")
        with self._lock:
            old_tmr = self._onboard_focus_timer
            self._onboard_focus_timer = None
            warm_tmr = self._motion_warm_timer
            self._motion_warm_timer = None
            nav_t = self._nav_thread
            tel_t = self._teleop_thread
        for tmr in (old_tmr, warm_tmr):
            if tmr is not None:
                try:
                    tmr.cancel()
                except Exception:
                    pass
        for t in (nav_t, tel_t):
            if t is not None and t.is_alive():
                t.join(timeout=0.5)
        if self._aimdk_bound and self._cloud_mode_switched:
            restore_mode = self._initial_agent_mode or "normal"
            self._apply_agent_run_mode(restore_mode, sync=True)
            self._cloud_mode_switched = False
            if self.node is not None:
                self.node.get_logger().info(f"Restored AimDK AGENT_PROPERTY_RUN_MODE='{restore_mode}'.")

    def get_telemetry(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            mono = time.monotonic()
            sensors = {key: obs.snapshot(mono) for key, obs in self._sensors.items()}
            lidar = self._sensors['lidar']
            front, source = self._front_reading(mono)
            eff_mode = (
                self._effective_agent_mode
                if self._effective_agent_mode in ("normal", "only_voice")
                else self._current_agent_mode
            )
            return {
                "backend": "aimdk_x2_hal",
                "connected": self._ros_connected and ((now - self._last_pmu_ts) < 10.0 or (now - self._last_mc_ts) < 10.0),
                "muted": self._muted,
                "speaker_volume": self._speaker_volume,
                "estop": self._estop,
                "estop_active": self._estop,
                "nav_state": self._nav_status.state,
                "nav_task_id": getattr(self._nav_status, "nav_task_id", ""),
                "nav_backend": getattr(self._nav_status, "nav_backend", ""),
                "nav_backend_pref": getattr(self, "_nav_backend_pref", "nav2"),
                "nav_lifecycle_state": getattr(self._nav_status, "lifecycle_state", "IDLE"),
                "target_pose": (
                    {"x": round(self._target_pose.x, 3), "y": round(self._target_pose.y, 3), "yaw": round(self._target_pose.yaw, 3)}
                    if self._target_pose is not None
                    else None
                ),
                "distance_remaining_m": round(float(self._nav_status.distance_remaining_m), 3),
                "teleop_active": self._teleop_active,
                "speaking": bool(
                    not self._muted
                    and not self._estop
                    and (
                        self._audio_focus_held
                        or not self._audio_queue.empty()
                        or time.monotonic() < self._playback_active_until_mono
                    )
                ),
                "battery_pct": self._battery_pct,
                "battery_voltage": self._battery_voltage,
                "battery_current": self._battery_current,
                "chassis_temp_c": self._chassis_temp_c,
                "bms_status_bits": self._bms_status_bits,
                "mc_action": self._mc_action_desc,
                "mc_action_value": self._mc_action_value,
                "mc_fsm_state": self._mc_fsm_state,
                "mc_motion_player_state": self._mc_motion_player_state,
                "mc_motion_area": self._mc_motion_area,
                "mc_motion_name": self._mc_motion_name,
                "motion_posture_ready": self._check_standing_posture_locked()[0],
                "motion_block_reason": "" if self._check_standing_posture_locked()[0] else self._check_standing_posture_locked()[1],
                "mc_input_source": self._mc_input_source,
                "mc_max_forward": self._mc_max_forward,
                "alert_count": self._alert_count,
                "official_nav_active": self._pnc_task_id is not None,
                "planner_online": self._pnc_connected(),
                "official_map_verified": self._verified_official_map_id is not None,
                "pnc_task_id": self._pnc_task_id,
                "motion_task_id": self._motion_epoch,
                "odom_source": self._odom_source,
                "odom_valid": 0 <= now - self._last_odom_ts <= 1.,
                "localization_valid": (self._odom_source == 'prior_reloc' or (self._odom_source == 'official' and self._verified_official_map_id is not None)) and 0 <= now - self._last_odom_ts <= 1.,
                "locomotion_enabled": self.enable_locomotion,
                "mc_ready": self._aimdk_bound and 0 <= now - self._last_mc_ts <= 1.0
                    and not (self._estop or self._alert_count or self._mc_motion_player_state)
                    and self._check_standing_posture_locked()[0],
                "prefer_official_nav": self.prefer_official_nav,
                "enable_locomotion": self.enable_locomotion,
                "enable_gestures": self.enable_gestures,
                "unbounded_motion": self.unbounded_motion,
                "motion_max_dx_m": UNBOUNDED_MAX_DX_M if self.unbounded_motion else MAX_DX_M,
                "auto_speaking_gestures": self.auto_speaking_gestures,
                "tts_engine_mode": self.tts_engine_mode,
                "motion_input_warm": self._motion_input_warm,
                "gesture_cooldown_s": self.gesture_cooldown_s,
                "last_gesture_id": self.gesture_history[-1] if self.gesture_history else "",
                "last_expression_id": self.expression_history[-1] if self.expression_history else "",
                "last_gesture_reject_reason": self._last_gesture_reject_reason,
                "last_gesture_rpc_status": dict(self._last_gesture_rpc_status) if self._last_gesture_rpc_status else None,
                "gesture_finish": dict(self._gesture_finish),
                "auto_gesture": dict(self._auto_owner) if self._auto_owner else None,
                "available_mc_motions_count": len(self._available_mc_motions),
                "front_obstacle_m": front,
                "front_obstacle_source": source,
                "safety_sensors": sensors,
                "last_safety_rejection": self._last_safety_rejection.copy(),
                "safety_ready": lidar.fresh(mono) and (front is None or front >= FORWARD_OBSTACLE_BRAKE_M),
                "lidar_front_obstacle_m": sensors['lidar']['distance_m'],
                "head_depth_obstacle_m": sensors['rgbd']['distance_m'],
                "left_obstacle_m": lidar.left if lidar.fresh(mono) else None,
                "right_obstacle_m": lidar.right if lidar.fresh(mono) else None,
                "motion_active": self._motion_active,
                "external_vel_active": (mono - self._last_external_vel_mono) <= 2.5,
                "last_motion_status": self._last_motion_status,
                "head_yaw_rad": round(self._head_yaw_rad, 4),
                "head_yaw_deg": round(math.degrees(self._head_yaw_rad), 1),
                "disable_builtin_cloud": self.disable_builtin_cloud,
                "agent_run_mode": self._current_agent_mode,
                "agent_effective_run_mode": self._effective_agent_mode,
                "builtin_voice_enabled": eff_mode == "normal",
                "agent_pid": self._agent_pid,
                "local_vqe_active": self._local_vqe_active,
                "audio_frontend_source": self._audio_frontend_source,
                "audio_vqe_stream_id": self._audio_vqe_stream_id,
                "audio_vqe_rx_count": self._audio_vqe_rx_count,
                "audio_capture_layout": self._audio_capture_layout,
                "audio_noise_floor": round(self._audio_noise_floor, 1),
                "mic_source": self._mic_source,
                "robot_pose": {
                    "x": round(self._current_pose.x, 3),
                    "y": round(self._current_pose.y, 3),
                    "yaw": round(self._current_pose.yaw, 3),
                },
            }
