"""Data schemas and Function Calling catalog for OmniBrainAdapter."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from .action_catalog import TOOL_EXPRESSION_IDS, TOOL_GESTURE_IDS

_GESTURE_ENUM_STR = "|".join(TOOL_GESTURE_IDS) or "wave_welcome|present_right_open|nod"
_EXPRESSION_ENUM_STR = "|".join(TOOL_EXPRESSION_IDS) or "happy|warm_smile|thinking|blink"


TOUR_FUNCTION_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "navigate_to_room",
        "description": "Navigate the robot to a target lab room in the active scene when the visitor asks to go to, visit, or move to a room.",
        "parameters": {"room_id": "string", "poi_id": "string (optional)"},
    },
    {
        "name": "explain_device",
        "description": (
            "Trigger synchronized formal presentation (speech + gesture + expression) for a specific device POI "
            "when the visitor explicitly requests a formal device explanation (e.g., 正式讲解/开始讲解某设备), "
            "even if currently in another room. Do NOT use for general knowledge or visual Q&A."
        ),
        "parameters": {"poi_id": "string", "audience_level": "brief|standard|expert (optional)"},
    },
    {
        "name": "pause_tour",
        "description": "Pause current navigation and speech immediately.",
        "parameters": {},
    },
    {
        "name": "resume_tour",
        "description": "Resume paused tour or proceed to the pending room.",
        "parameters": {},
    },
    {
        "name": "return_to_standby",
        "description": "Finish tour and return to the hall standby_point.",
        "parameters": {},
    },
    {
        "name": "play_gesture",
        "description": (
            "Trigger an upper-body, waist, or head preset gesture on the robot when the user asks to wave, welcome, nod, "
            "shake head, clap, bow, salute, cheer, thumbs-up, peace sign, handshake, heart, hug, fist bump, high five, "
            "flying kiss, cross arms, photo pose, dance, or switch to another gesture."
        ),
        "parameters": {"gesture_id": _GESTURE_ENUM_STR},
    },
    {
        "name": "set_expression",
        "description": (
            "Switch the robot head screen facial expression when the user asks to change expression, "
            "smile, look happy/excited/cute/thinking/confused/serious/shocked/adoring, or reset to default blink."
        ),
        "parameters": {"expression_id": _EXPRESSION_ENUM_STR},
    },
    {
        "name": "switch_audience_level",
        "description": "Switch explanation depth between brief, standard, and expert.",
        "parameters": {"audience_level": "brief|standard|expert"},
    },
    {
        "name": "get_robot_status",
        "description": "Read-only query of live X2 hardware telemetry (battery, voltage, temp, MC state, alerts, mute/estop locks).",
        "parameters": {},
    },
    {
        "name": "locate_object",
        "description": (
            "Detect a requested physical object in the robot's head camera view and measure its "
            "body-relative distance (m) and bearing angle (deg, head-yaw compensated) using aligned RGB-D."
        ),
        "parameters": {
            "object_name": "string",
            "prompt_en": "string (optional): Optional concise English noun phrase for open-vocabulary detector.",
        },
    },
    {
        "name": "get_weather",
        "description": (
            "Read-only live weather query (no API key). Use when visitor asks about current weather or temperature "
            "for a city. Defaults to 珠海 when city is omitted."
        ),
        "parameters": {"city": "string (optional): Target Chinese or international city name, default 珠海."},
    },
    {
        "name": "web_search",
        "description": (
            "Read-only public web search returning top 3 concise snippets ONLY for public news, general encyclopedia, "
            "or real-time public facts unrelated to this lab. Keep query concise (e.g. 2 keywords). STRICTLY FORBIDDEN "
            "for active lab scene rooms, internal lab equipment specs, power, models, or experimental data."
        ),
        "parameters": {"query": "string: Concise 2-keyword public web search query (avoid long sentences)."},
    },
    {
        "name": "turn_body",
        "description": (
            "Rotate the robot body in place safely when the user explicitly asks to turn left/right/around "
            "(+angle_deg left, -angle_deg right; default clamped [-90, 90] deg, up to [-360, 360] deg when unbounded_motion is enabled). "
            "Subject to locomotion unlock & hardware safety."
        ),
        "parameters": {"angle_deg": "number: Relative yaw angle in degrees (+left, -right)."},
    },
    {
        "name": "move_relative",
        "description": (
            "Execute body-frame translation (+dx_m forward, -dx_m back, +dy_m left) when the user explicitly asks to move forward, "
            "back up, or sidestep. Default safe clamp is dx in [-0.6, 1.0]m, dy in [-0.4, 0.4]m; when telemetry unbounded_motion=true, "
            "supports dx in [-5.0, 15.0]m and dy in [-5.0, 5.0]m with continuous LiDAR obstacle avoidance."
        ),
        "parameters": {
            "dx_m": "number: Forward/back distance in meters (+forward / -back).",
            "dy_m": "number (optional): Lateral distance in meters (+left / -right).",
        },
    },
    {
        "name": "approach_object",
        "description": (
            "Navigate to any described physical object or fixture (e.g. '橙色柜子', '绿色幕布', '灭火器', '机械臂') "
            "by checking calibrated scene POIs / the 3D SLAM semantic object map for A* path navigation first, "
            "and falling back to live YOLOE + head RGB-D 3D detection and visual approach when needed."
        ),
        "parameters": {
            "object_name": "string: Target object name in Chinese or English.",
            "stop_distance_m": "number (optional): Desired stopping standoff distance in meters (min 0.70, default 1.0).",
            "prompt_en": "string (optional): Concise English noun phrase (including color/attribute, e.g. 'orange cabinet', 'green curtain') for open-vocabulary detector.",
        },
    },
    {
        "name": "stop_motion",
        "description": "Immediately stop any active body rotation or relative movement.",
        "parameters": {},
    },
    {
        "name": "set_volume",
        "description": (
            "Adjust the robot's onboard speaker playback volume (0-100) when the user asks to turn volume up/down "
            "or set a specific volume percentage."
        ),
        "parameters": {
            "volume": "number (optional): Absolute speaker volume percentage in [0, 100].",
            "delta": "number (optional): Relative volume change (e.g. +15 for louder, -15 for quieter).",
        },
    },
]


@dataclass
class PrivacyPolicy:
    mode: str = "text_only"  # text_only | blur_faces | full_multimodal
    require_explicit_opt_in_for_raw_video: bool = True
    explicit_raw_video_opt_in: bool = False


@dataclass
class VisionFrame:
    timestamp_s: float
    frame_id: str
    width: int = 640
    height: int = 480
    is_hd: bool = False
    faces_blurred: bool = False
    image_b64: str = ""
    room_id: str = ""
    reason: str = "baseline"
    camera_id: str = "rgb_front"
    batch_id: str = ""


@dataclass
class ToolCall:
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BrainRequest:
    query_text: str
    room_id: str = ""
    poi_id: str = ""
    audience_level: str = "standard"
    session_id: str = "default"
    attach_recent_frames: bool = False
    privacy_policy: Optional[PrivacyPolicy] = None
    robot_telemetry: Dict[str, Any] = field(default_factory=dict)
    conversation_history: List[Dict[str, str]] = field(default_factory=list)


@dataclass
class BrainResponse:
    reply_text: str
    backend_name: str
    grounded: bool
    confidence: float
    latency_ms: float
    citations: List[str] = field(default_factory=list)
    tool_calls: List[ToolCall] = field(default_factory=list)
    offline_audio_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        return data


@dataclass
class BackendHealth:
    backend_name: str
    healthy: bool
    mode: str
    detail: str = ""
    active_profile: str = ""
    ttft_target_ms: float = 1200.0
    live_ready: bool = False
    degraded: bool = False
    degraded_reason: str = ""
    model_loaded: bool = False
    loaded_model: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
