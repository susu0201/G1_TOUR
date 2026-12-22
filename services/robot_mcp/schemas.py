"""Standardized schemas, autonomy levels, and tool catalog for Embodied Skill MCP."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet


class AutonomyLevel(str, Enum):
    """Graduated autonomy tiers governing embodied robot skill execution."""

    L0_QA_ONLY = "L0_QA_ONLY"
    L1_VISUAL_APPROACH = "L1_VISUAL_APPROACH"
    L2_AUTONOMOUS_EXPLORE = "L2_AUTONOMOUS_EXPLORE"

    def rank(self) -> int:
        """Return integer privilege rank (higher means more autonomous)."""
        return _AUTONOMY_RANKS[self]

    def allows(self, required: "AutonomyLevel") -> bool:
        """Return True if this autonomy level satisfies the required tier."""
        req = required if isinstance(required, AutonomyLevel) else parse_autonomy_level(required)
        return self.rank() >= req.rank()


_AUTONOMY_RANKS: Dict[AutonomyLevel, int] = {
    AutonomyLevel.L0_QA_ONLY: 0,
    AutonomyLevel.L1_VISUAL_APPROACH: 1,
    AutonomyLevel.L2_AUTONOMOUS_EXPLORE: 2,
}

_AUTONOMY_ALIASES: Dict[str, AutonomyLevel] = {
    "l0": AutonomyLevel.L0_QA_ONLY,
    "l0_qa_only": AutonomyLevel.L0_QA_ONLY,
    "0": AutonomyLevel.L0_QA_ONLY,
    "qa_only": AutonomyLevel.L0_QA_ONLY,
    "l1": AutonomyLevel.L1_VISUAL_APPROACH,
    "l1_visual_approach": AutonomyLevel.L1_VISUAL_APPROACH,
    "1": AutonomyLevel.L1_VISUAL_APPROACH,
    "visual_approach": AutonomyLevel.L1_VISUAL_APPROACH,
    "l2": AutonomyLevel.L2_AUTONOMOUS_EXPLORE,
    "l2_autonomous_explore": AutonomyLevel.L2_AUTONOMOUS_EXPLORE,
    "2": AutonomyLevel.L2_AUTONOMOUS_EXPLORE,
    "autonomous_explore": AutonomyLevel.L2_AUTONOMOUS_EXPLORE,
}


def parse_autonomy_level(
    val: Any,
    default: AutonomyLevel = AutonomyLevel.L1_VISUAL_APPROACH,
) -> AutonomyLevel:
    """Parse an AutonomyLevel from an enum, string, or integer alias."""
    if isinstance(val, AutonomyLevel):
        return val
    if val is None:
        return default
    raw = str(val).strip()
    if not raw:
        return default
    lowered = raw.lower()
    if lowered in _AUTONOMY_ALIASES:
        return _AUTONOMY_ALIASES[lowered]
    try:
        return AutonomyLevel(raw.upper())
    except ValueError:
        return default


VALID_RESULT_CODES: FrozenSet[str] = frozenset(
    {
        "OK",
        "POLICY_DENIED",
        "SAFETY_BLOCKED",
        "NOT_FOUND",
        "TIMEOUT",
        "CANCELLED",
        "ERROR",
    }
)


@dataclass(frozen=True)
class McpToolSpec:
    """Declarative specification for a canonical embodied robot MCP tool."""

    name: str
    description: str
    input_schema: Dict[str, Any]
    min_autonomy: AutonomyLevel
    requires_locomotion: bool = False
    requires_gestures: bool = False

    def to_mcp_dict(self) -> Dict[str, Any]:
        """Serialize to standard MCP `tools/list` entry."""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }

    def to_openai_tool(self) -> Dict[str, Any]:
        """Serialize to OpenAI function-calling tool schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }


@dataclass
class McpToolResult:
    """Standardized execution outcome returned by all embodied robot skills."""

    ok: bool
    code: str
    data: Dict[str, Any] = field(default_factory=dict)
    human_summary: str = ""
    latency_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.code not in VALID_RESULT_CODES:
            raise ValueError(f"Unsupported McpToolResult code: {self.code!r}")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize result to JSON-safe dictionary."""
        return {
            "ok": bool(self.ok),
            "code": str(self.code),
            "data": dict(self.data),
            "human_summary": str(self.human_summary),
            "latency_ms": round(float(self.latency_ms), 2),
        }


def _obj_schema(
    properties: Dict[str, Dict[str, Any]],
    required: list[str] | None = None,
) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(required or []),
        "additionalProperties": False,
    }


STANDARD_EMBODIED_TOOLS: Dict[str, McpToolSpec] = {
    "telemetry.get_state": McpToolSpec(
        name="telemetry.get_state",
        description="Read live robot hardware, pose, safety lock, and navigation telemetry state.",
        input_schema=_obj_schema({}),
        min_autonomy=AutonomyLevel.L0_QA_ONLY,
    ),
    "scene_graph.query": McpToolSpec(
        name="scene_graph.query",
        description="Query semantic rooms, calibrated POIs, 3D discovered objects, and knowledge nodes.",
        input_schema=_obj_schema(
            {
                "query": {"type": "string", "description": "Natural language or keyword search query."},
                "room_id": {"type": "string", "description": "Optional room ID filter."},
                "node_kind": {
                    "type": "string",
                    "description": "Optional node kind filter (e.g. room, device, object, knowledge).",
                },
                "top_k": {"type": "integer", "minimum": 1, "maximum": 50, "default": 5},
            },
            required=["query"],
        ),
        min_autonomy=AutonomyLevel.L0_QA_ONLY,
    ),
    "vision.observe_and_locate": McpToolSpec(
        name="vision.observe_and_locate",
        description="Detect a target object in the current camera view and estimate its 3D coordinates.",
        input_schema=_obj_schema(
            {
                "query": {"type": "string", "description": "Target object label or description."},
                "prompt_en": {"type": "string", "description": "Optional English open-vocabulary prompt."},
                "camera": {"type": "string", "default": "head_rgbd", "description": "Camera stream identifier."},
                "conf_thresh": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.25},
            },
            required=["query"],
        ),
        min_autonomy=AutonomyLevel.L0_QA_ONLY,
    ),
    "skill.active_visual_search": McpToolSpec(
        name="skill.active_visual_search",
        description="Actively rotate in bounded increments and run visual detection until target is found or sweep completes.",
        input_schema=_obj_schema(
            {
                "query": {"type": "string", "description": "Target object label or description."},
                "prompt_en": {"type": "string", "description": "Optional English open-vocabulary prompt."},
                "max_sweep_deg": {"type": "number", "minimum": 1.0, "maximum": 720.0, "default": 360.0},
                "step_deg": {"type": "number", "default": 45.0},
            },
            required=["query"],
        ),
        min_autonomy=AutonomyLevel.L1_VISUAL_APPROACH,
        requires_locomotion=True,
    ),
    "motion.turn_and_approach": McpToolSpec(
        name="motion.turn_and_approach",
        description="Turn toward a visually located object or 3D target point and approach to a safe standoff distance.",
        input_schema=_obj_schema(
            {
                "query": {"type": "string", "description": "Optional target object name to locate and approach."},
                "target_xyz": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "Optional [x, y, z] target coordinates in body or map frame.",
                },
                "stop_distance_m": {"type": "number", "minimum": 0.3, "default": 0.85},
                "prompt_en": {"type": "string", "description": "Optional English open-vocabulary prompt."},
            },
            required=[],
        ),
        min_autonomy=AutonomyLevel.L1_VISUAL_APPROACH,
        requires_locomotion=True,
    ),
    "motion.move_relative": McpToolSpec(
        name="motion.move_relative",
        description="Execute bounded body-frame translation (+dx_m forward, +dy_m left).",
        input_schema=_obj_schema(
            {
                "dx_m": {"type": "number", "description": "Forward/backward distance in meters."},
                "dy_m": {"type": "number", "default": 0.0, "description": "Left/right lateral distance in meters."},
            },
            required=["dx_m"],
        ),
        min_autonomy=AutonomyLevel.L1_VISUAL_APPROACH,
        requires_locomotion=True,
    ),
    "motion.turn_body": McpToolSpec(
        name="motion.turn_body",
        description="Rotate the robot body in place by relative angle_deg (+left, -right).",
        input_schema=_obj_schema(
            {
                "angle_deg": {"type": "number", "description": "Relative yaw angle in degrees."},
            },
            required=["angle_deg"],
        ),
        min_autonomy=AutonomyLevel.L1_VISUAL_APPROACH,
        requires_locomotion=True,
    ),
    "nav.navigate_to_node": McpToolSpec(
        name="nav.navigate_to_node",
        description="Plan and execute autonomous navigation to a semantic node_id, room_id, or explicit map pose.",
        input_schema=_obj_schema(
            {
                "node_id": {"type": "string", "description": "Target POI or scene node identifier."},
                "room_id": {"type": "string", "description": "Target room identifier."},
                "pose": {
                    "type": "object",
                    "properties": {
                        "x": {"type": "number"},
                        "y": {"type": "number"},
                        "yaw": {"type": "number", "default": 0.0},
                    },
                    "required": ["x", "y"],
                    "description": "Optional explicit map pose {x, y, yaw}.",
                },
                "allow_detour": {"type": "boolean", "default": True},
            },
            required=[],
        ),
        min_autonomy=AutonomyLevel.L2_AUTONOMOUS_EXPLORE,
        requires_locomotion=True,
    ),
    "nav.explore_room_for_object": McpToolSpec(
        name="nav.explore_room_for_object",
        description="Navigate to a room and execute active visual search inside it for the requested object.",
        input_schema=_obj_schema(
            {
                "room_id": {"type": "string", "description": "Target room ID to enter and search."},
                "query": {"type": "string", "description": "Target object label or description."},
                "prompt_en": {"type": "string", "description": "Optional English open-vocabulary prompt."},
            },
            required=["room_id", "query"],
        ),
        min_autonomy=AutonomyLevel.L2_AUTONOMOUS_EXPLORE,
        requires_locomotion=True,
    ),
    "body.play_gesture": McpToolSpec(
        name="body.play_gesture",
        description="Trigger an upper-body or head preset gesture on the robot.",
        input_schema=_obj_schema(
            {
                "gesture_id": {"type": "string", "description": "Preset gesture identifier."},
                "speech_bound": {"type": "boolean", "default": False},
            },
            required=["gesture_id"],
        ),
        min_autonomy=AutonomyLevel.L0_QA_ONLY,
        requires_gestures=True,
    ),
    "body.stop_gesture": McpToolSpec(
        name="body.stop_gesture",
        description="Stop any currently active gesture immediately.",
        input_schema=_obj_schema(
            {
                "reason": {"type": "string", "default": "", "description": "Optional stop reason."},
            },
            required=[],
        ),
        min_autonomy=AutonomyLevel.L0_QA_ONLY,
    ),
    "body.set_expression": McpToolSpec(
        name="body.set_expression",
        description="Set the robot head display facial expression preset.",
        input_schema=_obj_schema(
            {
                "expression_id": {"type": "string", "description": "Preset facial expression identifier."},
            },
            required=["expression_id"],
        ),
        min_autonomy=AutonomyLevel.L0_QA_ONLY,
    ),
    "speech.explain_node": McpToolSpec(
        name="speech.explain_node",
        description="Deliver a formal guided explanation for a scene graph node or device POI.",
        input_schema=_obj_schema(
            {
                "node_id": {"type": "string", "description": "Scene graph node or POI ID."},
                "audience_level": {
                    "type": "string",
                    "enum": ["brief", "standard", "expert"],
                    "default": "standard",
                },
            },
            required=["node_id"],
        ),
        min_autonomy=AutonomyLevel.L0_QA_ONLY,
    ),
    "safety.stop_all": McpToolSpec(
        name="safety.stop_all",
        description="Emergency-level software stop cancelling navigation, chassis motion, speech, and gestures.",
        input_schema=_obj_schema(
            {
                "reason": {"type": "string", "default": "mcp_stop_all", "description": "Stop trigger reason."},
            },
            required=[],
        ),
        min_autonomy=AutonomyLevel.L0_QA_ONLY,
    ),
}
