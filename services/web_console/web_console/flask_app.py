"""Unified Flask Web Rescue Console entrypoint for onboard Orin & 4090 local simulation."""

from __future__ import annotations

import atexit
import hashlib
import os
from pathlib import Path
import signal
import threading
from typing import Any, Dict, Iterator, Optional, Tuple

from flask import Flask, Response, jsonify, request, send_file, send_from_directory, stream_with_context

try:
    from flask_cors import CORS  # type: ignore
except ImportError:  # pragma: no cover - optional on minimal Orin images
    CORS = None

from .http_client import http_get_raw, http_post_json
from .request_helpers import (
    parse_bool_flag,
    parse_float_field,
    parse_int_field,
    parse_locate_payload,
    parse_pose_payload,
    parse_teleop_payload,
)
from .state_bridge import TourConsoleBridge

STATIC_DIR = Path(__file__).resolve().parent / "static"

flask_app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
if CORS is not None:
    CORS(flask_app)
else:

    @flask_app.after_request
    def _add_cors_headers(resp: Response) -> Response:
        resp.headers.setdefault("Access-Control-Allow-Origin", "*")
        resp.headers.setdefault("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        resp.headers.setdefault("Access-Control-Allow-Headers", "Content-Type, Authorization")
        return resp

bridge = TourConsoleBridge()
_DEFAULT_BRIDGE = bridge

MAX_CONCURRENT_MJPEG = max(1, int(os.environ.get("WEB_CONSOLE_MAX_MJPEG", "4")))
_MJPEG_SEMAPHORE = threading.BoundedSemaphore(value=MAX_CONCURRENT_MJPEG)
_BUILD_ID_CACHE: Tuple[int, str] = (-1, "dev")


def _get_console_build_id() -> str:
    """Return a short content hash of static/index.html so browsers detect UI updates."""
    global _BUILD_ID_CACHE
    index_path = STATIC_DIR / "index.html"
    try:
        st = index_path.stat()
        mtime_ns = int(st.st_mtime_ns)
        if _BUILD_ID_CACHE[0] == mtime_ns and _BUILD_ID_CACHE[1]:
            return _BUILD_ID_CACHE[1]
        digest = hashlib.sha256(index_path.read_bytes()).hexdigest()[:12]
        _BUILD_ID_CACHE = (mtime_ns, digest)
        return digest
    except Exception:
        return "dev"


def _error(status: int, detail: str) -> tuple[Response, int]:
    return jsonify({"detail": detail}), status


@flask_app.route("/", methods=["GET"])
def index() -> Response:
    resp = send_from_directory(str(STATIC_DIR), "index.html", max_age=0)
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    resp.headers["Expires"] = "0"
    return resp


@flask_app.route("/health", methods=["GET"])
def console_health() -> Response:
    sim_mode = os.environ.get("X2_SIM_MODE", "0").strip().lower() in ("1", "true", "yes", "on")
    return jsonify(
        {
            "ok": True,
            "service": "agibot_web_console",
            "gateway_mode": "direct_console",
            "bridge_mode": bridge.bridge_mode,
            "sim_mode": sim_mode,
        }
    )


@flask_app.route("/api/gateway/info", methods=["GET"])
def console_gateway_info() -> Response:
    sim_mode = os.environ.get("X2_SIM_MODE", "0").strip().lower() in ("1", "true", "yes", "on")
    return jsonify(
        {
            "ok": True,
            "service": "agibot_web_console",
            "gateway_mode": "direct_console",
            "bridge_mode": bridge.bridge_mode,
            "sim_mode": sim_mode,
            "listen_port": int(os.environ.get("WEB_CONSOLE_PORT", "8090")),
            "robot_online": True,
            "brain_url": bridge.brain_server_url,
        }
    )


@flask_app.route("/api/status", methods=["GET"])
def get_status() -> Response:
    probe_brain = bool(parse_bool_flag(request.args.get("probe_brain"), default=False))
    if probe_brain:
        bridge.probe_brain_health()
    st = dict(bridge.get_status())
    st["console_build_id"] = _get_console_build_id()
    return jsonify(st)


@flask_app.route("/api/rooms", methods=["GET"])
def get_rooms() -> Response:
    return jsonify(bridge.list_rooms_and_pois())


@flask_app.route("/api/dialogue", methods=["GET"])
def get_dialogue() -> Any:
    date_str = str(request.args.get("date", "") or "").strip()
    try:
        since_seq = parse_int_field(request.args.get("since_seq"), default=0, field_name="since_seq")
        return jsonify(bridge.get_dialogue(since_seq=since_seq, date_str=date_str))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/dialogue/dates", methods=["GET"])
def get_dialogue_dates() -> Response:
    return jsonify(bridge.list_dialogue_dates())


@flask_app.route("/api/dialogue", methods=["DELETE"])
def delete_dialogue() -> Any:
    date_str = str(request.args.get("date", "") or "").strip()
    try:
        delete_all = bool(parse_bool_flag(request.args.get("all"), default=False, strict=True, field_name="all"))
        return jsonify(bridge.clear_dialogue(date_str=date_str, delete_all=delete_all))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/command", methods=["POST"])
def post_command() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        enabled = parse_bool_flag(payload.get("enabled"), default=None, strict=True, field_name="enabled")
    except ValueError as exc:
        return _error(400, str(exc))
    return jsonify(
        bridge.execute_command(
            command=str(payload.get("command", "")),
            room_id=str(payload.get("room_id", "")),
            poi_id=str(payload.get("poi_id", "")),
            audience_level=str(payload.get("audience_level", "")),
            interrupt_mode=str(payload.get("interrupt_mode", "")),
            enabled=enabled,
        )
    )


@flask_app.route("/api/tts", methods=["POST"])
def post_tts() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if not text:
        return _error(400, "text must not be empty")
    try:
        stream = bool(parse_bool_flag(payload.get("stream"), default=True, strict=True, field_name="stream"))
        speed = parse_float_field(payload.get("speed"), default=None, field_name="speed")
    except ValueError as exc:
        return _error(400, str(exc))
    try:
        return jsonify(
            bridge.synthesize_tts(
                text=text,
                stream=stream,
                speed=speed,
                mode=str(payload.get("mode", "") or ""),
                instruct_text=str(payload.get("instruct_text", "") or ""),
                prompt_wav=str(payload.get("prompt_wav", "") or ""),
            )
        )
    except Exception as exc:
        return _error(502, str(exc))


@flask_app.route("/api/tts/stream", methods=["POST"])
def post_tts_stream() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if not text:
        return _error(400, "text must not be empty")
    try:
        stream = bool(parse_bool_flag(payload.get("stream"), default=True, strict=True, field_name="stream"))
        speak_on_robot = parse_bool_flag(
            payload.get("speak_on_robot"), default=None, strict=True, field_name="speak_on_robot"
        )
        speed = parse_float_field(payload.get("speed"), default=None, field_name="speed")
    except ValueError as exc:
        return _error(400, str(exc))
    gen = bridge.stream_tts_ndjson(
        text=text,
        stream=stream,
        speak_on_robot=speak_on_robot,
        speed=speed,
        mode=str(payload.get("mode", "") or ""),
        instruct_text=str(payload.get("instruct_text", "") or ""),
        prompt_wav=str(payload.get("prompt_wav", "") or ""),
    )
    return Response(
        stream_with_context(gen),
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@flask_app.route("/api/tts/config", methods=["GET"])
def get_tts_config() -> Any:
    try:
        return jsonify(bridge.get_tts_config())
    except Exception as exc:
        return _error(502, str(exc))


@flask_app.route("/api/tts/config", methods=["POST"])
def post_tts_config() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        return jsonify(bridge.update_tts_config(payload))
    except ValueError as exc:
        return _error(400, str(exc))
    except Exception as exc:
        return _error(502, str(exc))


@flask_app.route("/api/interact", methods=["POST"])
def post_interact() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        attach_recent_frames = parse_bool_flag(
            payload.get("attach_recent_frames"), default=None, strict=True, field_name="attach_recent_frames"
        )
        enable_tts = bool(
            parse_bool_flag(payload.get("enable_tts"), default=False, strict=True, field_name="enable_tts")
        )
    except ValueError as exc:
        return _error(400, str(exc))
    try:
        return jsonify(
            bridge.interact_text(
                query_text=str(payload.get("query_text", "")),
                attach_recent_frames=attach_recent_frames,
                image_b64=str(payload.get("image_b64", "")),
                enable_tts=enable_tts,
            )
        )
    except Exception as exc:
        return _error(502, str(exc))


@flask_app.route("/api/interact/stream", methods=["POST"])
def post_interact_stream() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        attach_recent_frames = parse_bool_flag(
            payload.get("attach_recent_frames"), default=None, strict=True, field_name="attach_recent_frames"
        )
        enable_tts = bool(
            parse_bool_flag(payload.get("enable_tts"), default=True, strict=True, field_name="enable_tts")
        )
    except ValueError as exc:
        return _error(400, str(exc))
    gen = bridge.stream_interact_text_ndjson(
        query_text=str(payload.get("query_text", "")),
        attach_recent_frames=attach_recent_frames,
        image_b64=str(payload.get("image_b64", "")),
        enable_tts=enable_tts,
        session_id=str(payload.get("session_id", "default") or "default"),
        enable_agent_loop=bool(payload.get("enable_agent_loop", False)),
    )
    return Response(
        stream_with_context(gen),
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@flask_app.route("/api/audio/interact", methods=["POST"])
def post_audio_interact() -> Any:
    audio_file = request.files.get("audio")
    if audio_file is None:
        return _error(400, "missing audio file")
    audio_bytes = audio_file.read()
    try:
        raw_attach = request.form.get("attach_recent_frames")
        if str(raw_attach or "").strip().lower() in ("auto", ""):
            attach_recent_frames = None
        else:
            attach_recent_frames = parse_bool_flag(
                raw_attach, default=None, strict=True, field_name="attach_recent_frames"
            )
        enable_tts = bool(
            parse_bool_flag(request.form.get("enable_tts"), default=True, strict=True, field_name="enable_tts")
        )
    except ValueError as exc:
        return _error(400, str(exc))
    image_b64 = request.form.get("image_b64", "")
    audio_source = str(request.form.get("audio_source", "web_upload") or "web_upload").strip()
    try:
        return jsonify(
            bridge.interact_audio(
                audio_bytes=audio_bytes,
                filename=audio_file.filename or "input.wav",
                content_type=audio_file.mimetype or "audio/wav",
                attach_recent_frames=attach_recent_frames,
                image_b64=image_b64,
                enable_tts=enable_tts,
                audio_source=audio_source,
            )
        )
    except ValueError as exc:
        return _error(403, str(exc))
    except Exception as exc:
        return _error(502, str(exc))


@flask_app.route("/api/vision/frame", methods=["POST"])
def post_vision_frame() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        is_hd = bool(parse_bool_flag(payload.get("is_hd"), default=False, strict=True, field_name="is_hd"))
        trigger_boost = bool(
            parse_bool_flag(payload.get("trigger_boost"), default=False, strict=True, field_name="trigger_boost")
        )
    except ValueError as exc:
        return _error(400, str(exc))
    try:
        return jsonify(
            bridge.submit_vision_frame(
                image_b64=str(payload.get("image_b64", "")),
                is_hd=is_hd,
                trigger_boost=trigger_boost,
                reason=str(payload.get("reason", "browser_stream")),
            )
        )
    except Exception as exc:
        return _error(502, str(exc))


@flask_app.route("/api/vision/latest", methods=["GET"])
def get_vision_latest() -> Response:
    source = str(request.args.get("source", "rgb_front") or "rgb_front").strip()
    resp = jsonify(bridge.get_latest_vision_frame(source=source))
    resp.headers["Cache-Control"] = "no-store"
    return resp


@flask_app.route("/api/vision/yolo_boxes", methods=["GET"])
def get_vision_yolo_boxes() -> Response:
    source = str(request.args.get("source", "rgb_front") or "rgb_front").strip()
    try:
        conf_thresh = float(request.args.get("conf_thresh", 0.28) or 0.28)
    except (TypeError, ValueError):
        conf_thresh = 0.28
    resp = jsonify(bridge.detect_vision_yolo_boxes(source=source, conf_thresh=conf_thresh))
    resp.headers["Cache-Control"] = "no-store"
    return resp


@flask_app.route("/api/vision/config", methods=["GET"])
def get_vision_config() -> Response:
    return jsonify(bridge.get_vision_config())


@flask_app.route("/api/vision/config", methods=["POST"])
def post_vision_config() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        return jsonify(bridge.update_vision_config(str(payload.get("multiview_mode", "all_3"))))
    except ValueError as exc:
        return _error(400, str(exc))
    except Exception as exc:
        return _error(502, str(exc))


@flask_app.route("/api/vision/locate", methods=["POST"])
def post_vision_locate() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        obj_name, conf_thresh, image_b64, prompt_en = parse_locate_payload(payload)
    except ValueError as exc:
        return _error(400, str(exc))
    try:
        return jsonify(
            bridge.locate_object(
                object_name=obj_name,
                conf_thresh=conf_thresh,
                image_b64=image_b64,
                prompt_en=prompt_en,
            )
        )
    except Exception as exc:
        return _error(502, str(exc))


@flask_app.route("/api/brain/switch", methods=["POST"])
def post_brain_switch() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        return jsonify(
            bridge.switch_brain_profile(
                backend=str(payload.get("backend", "local_omni")),
                profile=str(payload.get("profile", "")),
            )
        )
    except Exception as exc:
        return _error(502, str(exc))


@flask_app.route("/api/rag/reload", methods=["POST"])
def post_rag_reload() -> Any:
    try:
        return jsonify(bridge.reload_rag())
    except Exception as exc:
        return _error(502, str(exc))


@flask_app.route("/api/prompt/config", methods=["GET", "POST"])
def system_prompt_config() -> Any:
    url = f"{bridge.brain_server_url}/v1/prompt/config"
    try:
        if request.method == "GET":
            code, data = http_get_raw(url, timeout_s=3.0)
            return jsonify(data), code
        if request.content_length is not None and request.content_length > 100_000:
            return _error(413, "Prompt 配置超限。")
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or set(payload) != {"sections"}:
            return _error(400, "只接受 sections；工具协议只读。")
        return jsonify(http_post_json(url, payload=payload, timeout_s=5.0))
    except Exception as exc:
        response = getattr(exc, "response", None)
        if getattr(response, "status_code", None) in {400, 422}:
            return jsonify(response.json()), response.status_code
        return _error(502, "4090 Brain 提示词配置服务不可用。")


@flask_app.route("/api/prompt/reset", methods=["POST"])
def reset_system_prompt() -> Any:
    try:
        return jsonify(http_post_json(f"{bridge.brain_server_url}/v1/prompt/reset", timeout_s=5.0))
    except Exception:
        return _error(502, "4090 Brain 提示词配置服务不可用。")


@flask_app.route("/api/brain/cloud_llm", methods=["GET", "POST"])
def proxy_brain_cloud_llm() -> Any:
    url = f"{bridge.brain_server_url}/v1/cloud_llm/config"
    try:
        if request.method == "GET":
            code, data = http_get_raw(url, timeout_s=4.0)
            return jsonify(data), code
        payload: Dict[str, Any] = request.get_json(silent=True) or {}
        return jsonify(http_post_json(url, payload=payload, timeout_s=5.0))
    except Exception as exc:
        response = getattr(exc, "response", None)
        if getattr(response, "status_code", None) in {400, 422}:
            return jsonify(response.json()), response.status_code
        return _error(502, f"4090 Brain 云端大模型配置不可用: {exc}")


@flask_app.route("/api/brain/cloud_llm/test", methods=["POST"])
def proxy_brain_cloud_llm_test() -> Any:
    url = f"{bridge.brain_server_url}/v1/cloud_llm/test"
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        return jsonify(http_post_json(url, payload=payload, timeout_s=18.0))
    except Exception as exc:
        return _error(502, f"云端大模型连通性测试失败: {exc}")


@flask_app.route("/api/web_search/config", methods=["GET"])
def get_web_search_config() -> Any:
    try:
        return jsonify(bridge.get_web_search_config())
    except Exception as exc:
        return _error(502, str(exc))


@flask_app.route("/api/web_search/config", methods=["POST"])
def post_web_search_config() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        enabled = parse_bool_flag(payload.get("enabled"), default=None, strict=True, field_name="enabled")
    except ValueError as exc:
        return _error(400, str(exc))
    try:
        return jsonify(
            bridge.update_web_search_config(
                enabled=enabled,
                default_city=payload.get("default_city"),
            )
        )
    except Exception as exc:
        return _error(502, str(exc))


@flask_app.route("/api/builtin_voice", methods=["GET"])
def get_builtin_voice() -> Any:
    try:
        return jsonify(bridge.get_builtin_voice_status())
    except Exception as exc:
        return _error(500, str(exc))


@flask_app.route("/api/builtin_voice", methods=["POST"])
def post_builtin_voice() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    if "enabled" not in payload or payload.get("enabled") is None:
        return _error(400, "missing 'enabled' boolean field")
    try:
        enabled = parse_bool_flag(payload.get("enabled"), default=None, strict=True, field_name="enabled")
        if enabled is None:
            return _error(400, "missing 'enabled' boolean field")
        force = bool(parse_bool_flag(payload.get("force"), default=False, strict=True, field_name="force"))
    except ValueError as exc:
        return _error(400, str(exc))
    try:
        return jsonify(
            bridge.set_builtin_voice(
                enabled=enabled,
                force=force,
            )
        )
    except Exception as exc:
        return _error(500, str(exc))


@flask_app.route("/api/poi/calibrate", methods=["POST"])
def post_poi_calibrate() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        dx = parse_float_field(payload.get("x_offset"), default=0.0, field_name="x_offset")
        dy = parse_float_field(payload.get("y_offset"), default=0.0, field_name="y_offset")
        return jsonify(
            bridge.calibrate_poi(
                poi_id=str(payload.get("poi_id", "")),
                dx=0.0 if dx is None else dx,
                dy=0.0 if dy is None else dy,
            )
        )
    except (KeyError, ValueError) as exc:
        return _error(400, str(exc))
    except Exception as exc:
        return _error(500, str(exc))


@flask_app.route("/api/slam/pointcloud.bin", methods=["GET"])
def get_slam_pointcloud_bin() -> Any:
    mode = str(request.args.get("mode", "map") or "map")
    try:
        epoch = parse_int_field(request.args.get("epoch"), default=-1, field_name="epoch")
        offset = parse_int_field(request.args.get("offset"), default=0, field_name="offset")
        max_points = parse_int_field(request.args.get("max_points"), default=500_000, field_name="max_points")
    except ValueError as exc:
        return _error(400, str(exc))
    blob = bridge.get_pointcloud_bin(mode=mode, epoch=epoch, offset=offset, max_points=max_points)
    resp = Response(blob, mimetype="application/octet-stream")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@flask_app.route("/api/slam/pointcloud/clear", methods=["POST"])
def post_slam_pointcloud_clear() -> Response:
    return jsonify(bridge.clear_pointcloud())


@flask_app.route("/api/slam/grid", methods=["GET"])
def get_slam_grid_meta() -> Response:
    resp = jsonify(bridge.get_slam_grid_meta())
    resp.headers["Cache-Control"] = "no-store"
    return resp


@flask_app.route("/api/slam/grid.png", methods=["GET"])
def get_slam_grid_png() -> Response:
    resp = Response(bridge.get_slam_grid_png(), mimetype="image/png")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@flask_app.route("/api/slam/monitor", methods=["GET"])
def get_slam_monitor() -> Response:
    resp = jsonify(bridge.get_slam_monitor_snapshot())
    resp.headers["Cache-Control"] = "no-store"
    return resp


@flask_app.route("/api/vision/mjpeg", methods=["GET"])
def get_vision_mjpeg() -> Any:
    source = str(request.args.get("source", "rgb_front") or "rgb_front")
    try:
        fps = parse_float_field(request.args.get("fps"), default=8.0, field_name="fps") or 8.0
    except ValueError:
        fps = 8.0
    max_frames_val = request.args.get("max_frames")
    try:
        max_frames = parse_int_field(max_frames_val, default=0, field_name="max_frames") if max_frames_val is not None else None
    except ValueError as exc:
        return _error(400, str(exc))
    if max_frames is not None and max_frames <= 0:
        max_frames = 1
    if not _MJPEG_SEMAPHORE.acquire(blocking=False):
        return _error(429, f"Too many concurrent MJPEG video streams (limit={MAX_CONCURRENT_MJPEG})")

    def _guarded_stream() -> Iterator[bytes]:
        try:
            yield from bridge.iter_vision_mjpeg(source=source, fps=fps, max_frames=max_frames)
        finally:
            _MJPEG_SEMAPHORE.release()

    return Response(
        stream_with_context(_guarded_stream()),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@flask_app.route("/api/nav/goal", methods=["POST"])
def post_nav_goal() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        x, y, yaw, label = parse_pose_payload(payload)
    except ValueError as exc:
        return _error(400, str(exc))
    return jsonify(bridge.navigate_to_pose(x=x, y=y, yaw=yaw, label=label))


@flask_app.route("/api/nav/waypoints", methods=["POST"])
def post_nav_waypoints() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    action = str(payload.get("action", "start") or "start").strip().lower()
    waypoints = payload.get("waypoints") or []
    if not isinstance(waypoints, list):
        return _error(400, "waypoints must be a list")
    return jsonify(bridge.start_waypoint_mission(waypoints=waypoints, action=action))


@flask_app.route("/api/nav/cancel", methods=["POST"])
def post_nav_cancel() -> Response:
    return jsonify(bridge.cancel_navigation())


@flask_app.route("/api/teleop/vel", methods=["POST"])
def post_teleop_vel() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        vx, vy, wz, tout = parse_teleop_payload(payload)
    except ValueError as exc:
        return _error(400, str(exc))
    return jsonify(bridge.send_teleop_velocity(vx=vx, vy=vy, wz=wz, timeout_s=tout))


@flask_app.route("/api/teleop/stop", methods=["POST"])
def post_teleop_stop() -> Response:
    return jsonify(bridge.stop_teleop())


@flask_app.route("/api/mapping/bag", methods=["POST"])
def post_mapping_bag() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        inc_cam = bool(parse_bool_flag(payload.get("include_cameras"), default=False, strict=True, field_name="include_cameras"))
        topics = payload.get("topics")
        if topics is not None and not isinstance(topics, list):
            return _error(400, "topics must be a list")
        return jsonify(
            bridge.control_bag_recording(
                action=str(payload.get("action", "status") or "status"),
                prefix=str(payload.get("prefix", "floor18_mapping") or "floor18_mapping"),
                mode=str(payload.get("mode", "all") or "all"),
                topics=[str(t) for t in topics] if isinstance(topics, list) else None,
                include_cameras=inc_cam,
            )
        )
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/mapping/bag/topics", methods=["GET"])
def get_mapping_bag_topics() -> Response:
    return jsonify(bridge.list_bag_topics())


@flask_app.route("/api/slam/costmap.png", methods=["GET"])
def get_slam_costmap_png() -> Response:
    layer = str(request.args.get("layer", "global") or "global").strip()
    meta, png = bridge.get_slam_costmap_with_meta(layer=layer)
    resp = Response(png, mimetype="image/png")
    resp.headers["Cache-Control"] = "no-store"
    if meta:
        ori = meta.get("origin") or [0.0, 0.0, 0.0]
        resp.headers["X-Origin"] = f"{ori[0]},{ori[1]},{ori[2] if len(ori) > 2 else 0.0}"
        resp.headers["X-Resolution"] = str(meta.get("resolution", 0.18))
        resp.headers["X-Size"] = f"{meta.get('width', 0)},{meta.get('height', 0)}"
        resp.headers["X-Version"] = str(meta.get("version", 0))
        resp.headers["X-Source"] = str(meta.get("source", ""))
    return resp


@flask_app.route("/api/mapping/start", methods=["POST"])
def post_mapping_start() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        rec = bool(parse_bool_flag(payload.get("record_bag"), default=False, strict=True, field_name="record_bag"))
        inc_cam = bool(parse_bool_flag(payload.get("include_cameras"), default=False, strict=True, field_name="include_cameras"))
        enable_ov = bool(
            parse_bool_flag(payload.get("enable_open_vocab"), default=False, strict=True, field_name="enable_open_vocab")
        )
        ov_interval = (
            parse_float_field(payload.get("open_vocab_interval_s"), default=None, field_name="open_vocab_interval_s")
            if payload.get("open_vocab_interval_s") is not None
            else None
        )
        topics = payload.get("topics")
        return jsonify(
            bridge.start_slam_mapping(
                slam_engine=str(payload.get("slam_engine", "fast_lio") or "fast_lio"),
                record_bag=rec,
                bag_mode=str(payload.get("bag_mode", "all") or "all"),
                bag_topics=[str(t) for t in topics] if isinstance(topics, list) else None,
                include_cameras=inc_cam,
                prefix=str(payload.get("prefix", "mapping") or "mapping"),
                enable_open_vocab=enable_ov,
                open_vocab_prompts=payload.get("open_vocab_prompts"),
                open_vocab_interval_s=ov_interval,
            )
        )
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/mapping/open_vocab", methods=["POST"])
def post_mapping_open_vocab() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        enabled = (
            parse_bool_flag(payload.get("enabled"), default=None, strict=True, field_name="enabled")
            if "enabled" in payload
            else None
        )
        scan_now = bool(parse_bool_flag(payload.get("scan_now"), default=False, strict=True, field_name="scan_now"))
        interval_s = (
            parse_float_field(payload.get("interval_s"), default=None, field_name="interval_s")
            if payload.get("interval_s") is not None
            else None
        )
        conf_thresh = (
            parse_float_field(payload.get("conf_thresh"), default=None, field_name="conf_thresh")
            if payload.get("conf_thresh") is not None
            else None
        )
        return jsonify(
            bridge.configure_mapping_open_vocab(
                enabled=enabled,
                prompts=payload.get("prompts"),
                interval_s=interval_s,
                conf_thresh=conf_thresh,
                scan_now=scan_now,
            )
        )
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/mapping/discovered_objects", methods=["GET"])
def get_mapping_discovered_objects() -> Response:
    return jsonify(bridge.list_discovered_objects())


@flask_app.route("/api/mapping/discovered_objects/<obj_id>/thumbnail.jpg", methods=["GET"])
def get_mapping_discovered_object_thumbnail(obj_id: str) -> Any:
    jpeg = bridge.get_discovered_object_thumbnail(obj_id)
    if not jpeg:
        return _error(404, f"Thumbnail not found for {obj_id}")
    return Response(
        jpeg,
        mimetype="image/jpeg",
        headers={"Cache-Control": "public, max-age=300"},
    )


@flask_app.route("/api/mapping/discovered_objects/clear", methods=["POST"])
def post_mapping_discovered_objects_clear() -> Response:
    return jsonify(bridge.clear_discovered_objects())


@flask_app.route("/api/mapping/discovered_objects/<obj_id>", methods=["DELETE"])
def delete_mapping_discovered_object(obj_id: str) -> Any:
    try:
        return jsonify(bridge.delete_discovered_object(obj_id))
    except KeyError as exc:
        return _error(404, str(exc))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/mapping/discovered_objects/<obj_id>/promote_poi", methods=["POST"])
def post_mapping_discovered_object_promote(obj_id: str) -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        standoff = parse_float_field(payload.get("standoff_distance_m"), default=1.0, field_name="standoff_distance_m")
        return jsonify(
            bridge.promote_discovered_object_to_poi(
                obj_id,
                name=str(payload.get("name", "") or ""),
                room_id=str(payload.get("room_id", "") or ""),
                poi_id=str(payload.get("poi_id", "") or ""),
                standoff_distance_m=1.0 if standoff is None else standoff,
            )
        )
    except KeyError as exc:
        return _error(404, str(exc))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/mapping/engines", methods=["GET"])
def get_mapping_engines() -> Response:
    return jsonify(bridge.get_slam_engines())


@flask_app.route("/api/mapping/engine", methods=["POST"])
def post_mapping_engine() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        start_now = bool(parse_bool_flag(payload.get("start_now"), default=False, strict=True, field_name="start_now"))
        return jsonify(bridge.select_slam_engine(str(payload.get("engine", "fast_lio") or "fast_lio"), start_now=start_now))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/mapping/stop", methods=["POST"])
def post_mapping_stop() -> Response:
    return jsonify(bridge.stop_slam_mapping())


@flask_app.route('/api/navigation/device_path', methods=['GET'])
def device_path() -> Any:
    if request.remote_addr not in ('127.0.0.1', '::1'):
        return _error(403, 'local planner only')
    gx = parse_float_field(request.args.get('x'), default=None, field_name='x')
    gy = parse_float_field(request.args.get('y'), default=None, field_name='y')
    return jsonify(
        bridge.plan_device_path(
            request.args.get('poi_id', ''),
            request.args.get('map_version', ''),
            x=gx,
            y=gy,
        )
    )


@flask_app.route('/api/navigation/replan', methods=['POST'])
def navigation_replan() -> Any:
    if request.remote_addr not in ('127.0.0.1', '::1'):
        return _error(403, 'local planner only')
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        gx = float(payload['goal_x'])
        gy = float(payload['goal_y'])
    except (KeyError, TypeError, ValueError):
        return _error(400, 'goal_x and goal_y are required')
    start_pose = None
    if payload.get('start_x') is not None and payload.get('start_y') is not None:
        start_pose = (float(payload['start_x']), float(payload['start_y']))
    obs_pts = payload.get('obstacle_points_xy')
    if not isinstance(obs_pts, list):
        obs_pts = None
    return jsonify(
        bridge.slam_monitor.replan_path_with_obstacle(
            gx,
            gy,
            start_pose=start_pose,
            obstacle_points_xy=obs_pts,
        )
    )


@flask_app.route("/api/slam/localization", methods=["POST"])
def post_slam_localization() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        return jsonify(
            bridge.control_localization(
                action=str(payload.get("action", "start") or "start"),
                slam_engine=str(payload.get('slam_engine', 'fast_lio')),
                map_name=str(payload.get("map_name", "") or ""),
            )
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/mapping/save_map", methods=["POST"])
def post_mapping_save_map() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        set_default = parse_bool_flag(payload.get("set_as_default"), default=False, strict=False, field_name="set_as_default")
        return jsonify(
            bridge.save_slam_map(
                map_name=str(payload.get("map_name", "") or ""),
                set_as_default=bool(set_default),
            )
        )
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/mapping/maps", methods=["GET"])
def get_mapping_maps() -> Response:
    return jsonify(bridge.list_slam_maps())


@flask_app.route("/api/mapping/maps/activate", methods=["POST"])
def post_mapping_maps_activate() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        return jsonify(bridge.activate_slam_map(map_name=str(payload.get("map_name", "") or "")))
    except (FileNotFoundError, ValueError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/mapping/maps/deactivate", methods=["POST"])
def post_mapping_maps_deactivate() -> Any:
    try:
        return jsonify(bridge.deactivate_slam_map())
    except Exception as exc:
        return _error(400, str(exc))


@flask_app.route("/api/slam/official_maps", methods=["GET"])
def get_slam_official_maps() -> Response:
    return jsonify({"maps": bridge.slam_monitor.list_official_maps()})


@flask_app.route("/api/slam/official_maps/import", methods=["POST"])
def post_slam_official_maps_import() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    map_id = str(payload.get("map_id") or payload.get("map_name") or "").strip()
    target_name = str(payload.get("target_name") or "").strip()
    if not map_id:
        return _error(400, "map_id or map_name is required")
    try:
        sid = bridge.scene_manager.get_active_scene_id()
        maps_dir = bridge.scene_manager.get_scene_maps_dir(sid)
        res = bridge.slam_monitor.import_official_map(map_id, maps_dir, save_name=target_name)
        return jsonify(res)
    except Exception as exc:
        return _error(400, str(exc))


@flask_app.route("/api/mapping/maps/import_archive", methods=["POST"])
def post_mapping_maps_import_archive() -> Any:
    from .external_map_importer import import_external_map_archive

    up = request.files.get("file")
    if up is None or not getattr(up, "filename", ""):
        return _error(400, "请上传 .zip 或 .pcd 地图文件")
    try:
        map_name = str(request.form.get("map_name", "") or "").strip()
        humanoid_regrid = parse_bool_flag(
            request.form.get("humanoid_regrid", "true"),
            default=True,
            strict=False,
            field_name="humanoid_regrid",
        )
        raw_z = request.form.get("z_offset_m", "")
        z_offset = float(raw_z) if str(raw_z).strip() else None
        raw_res = request.form.get("resolution", "0.10")
        resolution = float(raw_res) if str(raw_res).strip() else 0.10
        sid = bridge.scene_manager.get_active_scene_id()
        maps_dir = bridge.scene_manager.get_scene_maps_dir(sid)
        res = import_external_map_archive(
            up.read(),
            up.filename,
            maps_dir,
            map_name=map_name,
            humanoid_regrid=bool(humanoid_regrid),
            z_offset_m=z_offset,
            resolution=resolution,
        )
        return jsonify(res)
    except (ValueError, RuntimeError) as exc:
        return _error(400, str(exc))
    except Exception as exc:
        return _error(500, f"导入外部地图失败: {exc}")


@flask_app.route("/api/mapping/relocalize", methods=["POST"])
def post_mapping_relocalize() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        xo = parse_float_field(payload.get("x"), default=None, field_name="x")
        yo = parse_float_field(payload.get("y"), default=None, field_name="y")
        yawo = parse_float_field(payload.get("yaw"), default=None, field_name="yaw")
        return jsonify(
            bridge.trigger_relocalization(
                mode=str(payload.get("mode", "global") or "global"),
                x=xo,
                y=yo,
                yaw=yawo,
            )
        )
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/actions/presets", methods=["GET"])
def get_actions_presets() -> Response:
    return jsonify(bridge.list_action_presets())


@flask_app.route("/api/routes", methods=["GET"])
def get_custom_routes() -> Response:
    return jsonify(bridge.list_custom_routes())


@flask_app.route("/api/routes", methods=["POST"])
def post_custom_route() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    room_ids = payload.get("room_ids")
    stops = payload.get("stops")
    if room_ids is not None and not isinstance(room_ids, list):
        return _error(400, "room_ids must be a list")
    if stops is not None and not isinstance(stops, list):
        return _error(400, "stops must be a list")
    if room_ids is None and stops is None:
        return _error(400, "room_ids or stops is required")
    try:
        ret_sb = bool(
            parse_bool_flag(payload.get("return_to_standby"), default=True, strict=True, field_name="return_to_standby")
        )
        return jsonify(
            bridge.save_custom_route(
                route_id=str(payload.get("route_id", "") or ""),
                name=str(payload.get("name", "") or ""),
                room_ids=[str(r) for r in room_ids] if isinstance(room_ids, list) else None,
                stops=stops if isinstance(stops, list) else None,
                return_to_standby=ret_sb,
                description=str(payload.get("description", "") or ""),
            )
        )
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/routes/<route_id>/preview_path", methods=["GET"])
def get_route_preview_path(route_id: str) -> Any:
    try:
        return jsonify(bridge.preview_route_path(route_id=route_id))
    except KeyError as exc:
        return _error(404, str(exc))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/routes/preview_path", methods=["POST"])
def post_route_preview_path() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        ret_sb = parse_bool_flag(
            payload.get("return_to_standby"), default=None, strict=True, field_name="return_to_standby"
        )
        return jsonify(
            bridge.preview_route_path(
                route_id=str(payload.get("route_id", "") or ""),
                stops=payload.get("stops") if isinstance(payload.get("stops"), list) else None,
                room_ids=[str(r) for r in payload["room_ids"]] if isinstance(payload.get("room_ids"), list) else None,
                return_to_standby=ret_sb,
            )
        )
    except KeyError as exc:
        return _error(404, str(exc))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/routes/<route_id>", methods=["DELETE"])
def delete_custom_route(route_id: str) -> Any:
    try:
        return jsonify(bridge.delete_custom_route(route_id))
    except (KeyError, ValueError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/scenes", methods=["GET"])
def get_scenes() -> Response:
    return jsonify(bridge.list_scenes())


@flask_app.route("/api/scenes", methods=["POST"])
def post_scenes() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        activate = bool(parse_bool_flag(payload.get("activate"), default=True, strict=True, field_name="activate"))
        return jsonify(
            bridge.create_scene(
                scene_id=str(payload.get("scene_id", "") or ""),
                floor_name=str(payload.get("floor_name", "") or ""),
                description=str(payload.get("description", "") or ""),
                map_source=str(payload.get("map_source", "slam_grid") or "slam_grid"),
                clone_from=str(payload.get("clone_from", "") or ""),
                activate=activate,
            )
        )
    except (KeyError, ValueError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/scenes/activate", methods=["POST"])
def post_scenes_activate() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        return jsonify(bridge.activate_scene(str(payload.get("scene_id", "") or "")))
    except (KeyError, ValueError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/scenes/<scene_id>", methods=["DELETE"])
def delete_scene(scene_id: str) -> Any:
    try:
        return jsonify(bridge.delete_scene(scene_id))
    except (KeyError, ValueError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/scenes/<scene_id>/export", methods=["GET"])
def get_scene_export(scene_id: str) -> Any:
    try:
        filename, blob = bridge.export_scene_bundle(scene_id=scene_id)
        resp = Response(blob, mimetype="application/zip")
        resp.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
        resp.headers["Cache-Control"] = "no-store"
        return resp
    except (KeyError, ValueError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/scenes/import", methods=["POST"])
def post_scenes_import() -> Any:
    bundle = request.files.get("bundle")
    if bundle is None:
        return _error(400, "missing bundle file")
    try:
        activate = bool(parse_bool_flag(request.form.get("activate"), default=False, strict=True, field_name="activate"))
        new_id = str(request.form.get("scene_id", "") or "").strip()
        return jsonify(bridge.import_scene_bundle(bundle.read(), new_scene_id=new_id, activate=activate))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/scene/rooms", methods=["POST"])
def post_scene_rooms() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        return jsonify(bridge.upsert_scene_room(payload))
    except (KeyError, ValueError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/scene/rooms/<room_id>", methods=["DELETE"])
def delete_scene_room(room_id: str) -> Any:
    try:
        return jsonify(bridge.delete_scene_room(room_id))
    except (KeyError, ValueError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/scene/pois", methods=["POST"])
def post_scene_pois() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        return jsonify(bridge.upsert_scene_poi(payload))
    except (KeyError, ValueError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/scene/pois/<poi_id>", methods=["DELETE"])
def delete_scene_poi(poi_id: str) -> Any:
    try:
        return jsonify(bridge.delete_scene_poi(poi_id))
    except (KeyError, ValueError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/scene/pois/<poi_id>/photos", methods=["POST"])
def post_poi_photo(poi_id: str) -> Any:
    try:
        up_file = request.files.get("file")
        if up_file is not None:
            auto_desc = str(request.form.get("auto_describe", "true")).strip().lower() not in ("0", "false", "no")
            return jsonify(
                bridge.upload_poi_photo(
                    poi_id,
                    image_bytes=up_file.read(),
                    auto_describe=auto_desc,
                )
            )
        payload: Dict[str, Any] = request.get_json(silent=True) or {}
        return jsonify(
            bridge.upload_poi_photo(
                poi_id,
                image_b64=str(payload.get("image_b64") or ""),
                capture_live=bool(payload.get("capture_live", False)),
                auto_describe=bool(payload.get("auto_describe", True)),
            )
        )
    except (KeyError, ValueError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/scene/pois/<poi_id>/photos/<filename>", methods=["GET"])
def get_poi_photo(poi_id: str, filename: str) -> Any:
    try:
        path = bridge.get_poi_photo_path(poi_id, filename)
    except ValueError as exc:
        return _error(400, str(exc))
    if not path.is_file():
        return _error(404, "photo not found")
    return send_file(path, mimetype="image/jpeg")


@flask_app.route("/api/scene/pois/<poi_id>/photos/<filename>", methods=["DELETE"])
def delete_poi_photo_route(poi_id: str, filename: str) -> Any:
    try:
        return jsonify(bridge.delete_poi_photo(poi_id, filename))
    except (KeyError, ValueError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/scene/anchor", methods=["POST"])
def post_scene_anchor() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        use_live = bool(parse_bool_flag(payload.get("use_live"), default=False, strict=True, field_name="use_live"))
        xo = parse_float_field(payload.get("x"), default=None, field_name="x")
        yo = parse_float_field(payload.get("y"), default=None, field_name="y")
        yawo = parse_float_field(payload.get("yaw"), default=None, field_name="yaw")
        return jsonify(
            bridge.set_scene_anchor(
                target_id=str(payload.get("target_id", "standby_point") or "standby_point"),
                use_live=use_live,
                x=xo,
                y=yo,
                yaw=yawo,
            )
        )
    except (KeyError, ValueError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/mapping/poi/targets", methods=["GET"])
def get_mapping_poi_targets() -> Response:
    return jsonify(bridge.list_capturable_poi_targets())


@flask_app.route("/api/mapping/poi/capture", methods=["POST"])
def post_mapping_poi_capture() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        dry_run = bool(parse_bool_flag(payload.get("dry_run"), default=False, strict=True, field_name="dry_run"))
        xo = parse_float_field(payload.get("x"), default=None, field_name="x")
        yo = parse_float_field(payload.get("y"), default=None, field_name="y")
        yawo = parse_float_field(payload.get("yaw"), default=None, field_name="yaw")
        return jsonify(
            bridge.capture_poi_from_live_pose(
                poi_id=str(payload.get("poi_id", "")),
                dry_run=dry_run,
                x_override=xo,
                y_override=yo,
                yaw_override=yawo,
            )
        )
    except (KeyError, ValueError) as exc:
        return _error(400, str(exc))
    except Exception as exc:
        return _error(500, str(exc))


@flask_app.route("/api/slam/accumulate", methods=["POST"])
def post_slam_accumulate() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        enabled = bool(parse_bool_flag(payload.get("enabled"), default=True, strict=True, field_name="enabled"))
        return jsonify(bridge.set_slam_accumulate(enabled))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/slam/cloud_config", methods=["GET"])
def get_slam_cloud_config() -> Response:
    return jsonify(bridge.get_slam_cloud_config())


@flask_app.route("/api/slam/engines/stop", methods=["POST"])
def post_slam_engines_stop() -> Response:
    return jsonify(bridge.stop_slam_engine())


@flask_app.route("/api/slam/cloud_config", methods=["POST"])
def post_slam_cloud_config() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        dyn = (
            parse_bool_flag(payload.get("dynamic_filter"), default=None, strict=True, field_name="dynamic_filter")
            if "dynamic_filter" in payload
            else None
        )
        hits = (
            parse_int_field(payload.get("min_static_hits"), default=3, field_name="min_static_hits")
            if "min_static_hits" in payload
            else None
        )
        level_z = (
            parse_bool_flag(payload.get("level_single_floor_z"), default=None, strict=True, field_name="level_single_floor_z")
            if "level_single_floor_z" in payload
            else None
        )
        return jsonify(bridge.update_slam_cloud_config(dynamic_filter=dyn, min_static_hits=hits, level_single_floor_z=level_z))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/mapping/bags", methods=["GET"])
def get_mapping_bags() -> Response:
    return jsonify(bridge.list_recorded_bags())


@flask_app.route("/api/mapping/bag/play/status", methods=["GET"])
def get_mapping_bag_play_status() -> Response:
    return jsonify(bridge.get_bag_playback_status())


@flask_app.route("/api/mapping/bag/play/start", methods=["POST"])
def post_mapping_bag_play_start() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        bag_name = str(payload.get("bag_name", "") or "").strip()
        rate = float(parse_float_field(payload.get("rate"), default=1.0, field_name="rate") or 1.0)
        loop = bool(parse_bool_flag(payload.get("loop"), default=False, strict=True, field_name="loop"))
        clear_cloud = bool(parse_bool_flag(payload.get("clear_cloud"), default=True, strict=True, field_name="clear_cloud"))
        return jsonify(bridge.start_bag_playback(bag_name, rate=rate, loop=loop, clear_cloud=clear_cloud))
    except (FileNotFoundError, ValueError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/mapping/bag/play/pause", methods=["POST"])
def post_mapping_bag_play_pause() -> Response:
    return jsonify(bridge.toggle_bag_playback_pause())


@flask_app.route("/api/mapping/bag/play/seek", methods=["POST"])
def post_mapping_bag_play_seek() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        pos_s = float(parse_float_field(payload.get("position_s"), default=0.0, field_name="position_s") or 0.0)
        rate = (
            float(parse_float_field(payload.get("rate"), default=1.0, field_name="rate") or 1.0)
            if payload.get("rate") is not None
            else None
        )
        return jsonify(bridge.seek_bag_playback(pos_s, rate=rate))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/mapping/bag/play/stop", methods=["POST"])
def post_mapping_bag_play_stop() -> Response:
    return jsonify(bridge.stop_bag_playback())


@flask_app.route("/api/kb/sources", methods=["GET"])
def get_kb_sources() -> Response:
    return jsonify(bridge.list_kb_sources())


@flask_app.route("/api/kb/sources/<filename>", methods=["DELETE"])
def delete_kb_source(filename: str) -> Any:
    try:
        return jsonify(bridge.delete_kb_source(filename))
    except (FileNotFoundError, ValueError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/kb/extract_file", methods=["POST"])
def post_kb_extract_file() -> Any:
    up = request.files.get("file")
    if up is None:
        return _error(400, "missing file upload")
    try:
        return jsonify(bridge.extract_kb_file(up.filename or "material.txt", up.read()))
    except (ValueError, RuntimeError) as exc:
        return _error(400, str(exc))
    except Exception as exc:
        return _error(500, str(exc))


@flask_app.route("/api/kb/ai_parse", methods=["POST"])
def post_kb_ai_parse() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        raw_text = str(payload.get("raw_text") or payload.get("text") or "")
        return jsonify(bridge.ai_parse_kb_material(raw_text))
    except ValueError as exc:
        return _error(400, str(exc))
    except Exception as exc:
        return _error(500, str(exc))


@flask_app.route("/api/kb/apply_binding", methods=["POST"])
def post_kb_apply_binding() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        bindings = payload.get("bindings") if isinstance(payload.get("bindings"), dict) else payload
        source_name = str(payload.get("source_name") or "real_lab_material").strip()
        return jsonify(bridge.apply_kb_binding(bindings, source_name=source_name))
    except ValueError as exc:
        return _error(400, str(exc))
    except Exception as exc:
        return _error(500, str(exc))


@flask_app.route("/api/audio/volume", methods=["GET"])
def get_audio_volume() -> Response:
    return jsonify(bridge.get_speaker_volume())


@flask_app.route("/api/audio/volume", methods=["POST"])
def post_audio_volume() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        vol = parse_float_field(payload.get("volume"), default=None, field_name="volume")
        if vol is None:
            raise ValueError("volume (0..100) is required")
        return jsonify(bridge.set_speaker_volume(int(round(vol))))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/motion/range_limit", methods=["POST"])
def post_motion_range_limit() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        unbounded = parse_bool_flag(payload.get("unbounded"), default=None, strict=True, field_name="unbounded")
        if unbounded is None:
            raise ValueError("unbounded boolean field is required")
        return jsonify(bridge.set_unbounded_motion(bool(unbounded)))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/audio/fluency", methods=["GET"])
def get_audio_fluency() -> Response:
    return jsonify(bridge.get_audio_fluency_config())


@flask_app.route("/api/asr/debug/recent", methods=["GET"])
def get_asr_debug_recent() -> Any:
    raw_lim = request.args.get("limit", "30")
    try:
        lim = max(1, min(100, int(raw_lim)))
    except ValueError:
        lim = 30
    return jsonify(bridge.get_asr_debug_recent(limit=lim))


@flask_app.route("/api/asr/debug/file/<path:filename>", methods=["GET"])
def get_asr_debug_file(filename: str) -> Any:
    try:
        status_code, data, ctype = bridge.get_asr_debug_file(filename)
        if status_code != 200:
            return _error(status_code if status_code >= 400 else 502, "ASR debug clip unavailable")
        return Response(data, mimetype=ctype, headers={"Cache-Control": "no-store"})
    except ValueError as exc:
        return _error(400, str(exc))
    except Exception as exc:
        return _error(502, str(exc))


@flask_app.route("/api/audio/fluency", methods=["POST"])
def post_audio_fluency() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        allow_barge = (
            parse_bool_flag(payload.get("allow_barge_in"), default=None, strict=True, field_name="allow_barge_in")
            if "allow_barge_in" in payload
            else None
        )
        barge_rms = (
            parse_float_field(payload.get("barge_in_min_rms"), default=None, field_name="barge_in_min_rms")
            if "barge_in_min_rms" in payload
            else None
        )
        auto_gest = (
            parse_bool_flag(
                payload.get("auto_speaking_gestures"),
                default=None,
                strict=True,
                field_name="auto_speaking_gestures",
            )
            if "auto_speaking_gestures" in payload
            else None
        )
        unbounded = (
            parse_bool_flag(payload.get("unbounded_motion"), default=None, strict=True, field_name="unbounded_motion")
            if "unbounded_motion" in payload
            else None
        )
        wake_req = (
            parse_bool_flag(payload.get("wake_word_required"), default=None, strict=True, field_name="wake_word_required")
            if "wake_word_required" in payload
            else None
        )
        wake_word = str(payload.get("wake_word")) if payload.get("wake_word") is not None else None
        tts_mode = str(payload.get("tts_engine_mode")) if payload.get("tts_engine_mode") is not None else None
        return jsonify(
            bridge.update_audio_fluency_config(
                allow_barge_in=allow_barge,
                barge_in_min_rms=barge_rms,
                auto_speaking_gestures=auto_gest,
                tts_engine_mode=tts_mode,
                unbounded_motion=unbounded,
                wake_word_required=wake_req,
                wake_word=wake_word,
            )
        )
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/voice/wake_config", methods=["GET", "POST"])
def voice_wake_config() -> Any:
    if request.method == "GET":
        return jsonify({"success": True, "voice_session": bridge.voice_session.status()})
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        wake_req = (
            parse_bool_flag(payload.get("wake_word_required"), default=None, strict=True, field_name="wake_word_required")
            if "wake_word_required" in payload
            else None
        )
        wake_word = str(payload.get("wake_word")) if payload.get("wake_word") is not None else None
        return jsonify(bridge.configure_voice_wake(wake_word_required=wake_req, wake_word=wake_word))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/task/mode", methods=["POST"])
def post_task_mode() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        return jsonify(bridge.set_task_mode(str(payload.get("mode") or payload.get("task_mode") or "tour")))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/maps/<map_name>", methods=["GET"])
def get_saved_map_detail(map_name: str) -> Any:
    try:
        return jsonify(bridge.get_map_detail(map_name))
    except FileNotFoundError as exc:
        return _error(404, str(exc))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/maps/<map_name>/grid.png", methods=["GET"])
def get_saved_map_grid_png(map_name: str) -> Any:
    try:
        detail, png = bridge.get_map_grid_png(map_name)
        ori = detail.get("origin") or [0.0, 0.0, 0.0]
        resp = Response(png, mimetype="image/png")
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Grid-Width"] = str(detail.get("width", 0))
        resp.headers["X-Grid-Height"] = str(detail.get("height", 0))
        resp.headers["X-Grid-Resolution"] = str(detail.get("resolution", 0.15))
        resp.headers["X-Grid-Origin"] = f"{ori[0]},{ori[1]},{ori[2] if len(ori) > 2 else 0.0}"
        return resp
    except FileNotFoundError as exc:
        return _error(404, str(exc))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/maps/<map_name>/cloud.bin", methods=["GET"])
def get_saved_map_cloud_bin(map_name: str) -> Any:
    try:
        data = bridge.get_map_cloud_bin(map_name)
        resp = Response(data, mimetype="application/octet-stream")
        resp.headers["Cache-Control"] = "no-store"
        return resp
    except FileNotFoundError as exc:
        return _error(404, str(exc))
    except (ValueError, RuntimeError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/maps/<map_name>/edit/grid", methods=["GET"])
def get_saved_map_edit_grid(map_name: str) -> Any:
    try:
        data, w, h, res, origin = bridge.get_map_edit_grid(map_name)
        resp = Response(data, mimetype="application/octet-stream")
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Grid-Width"] = str(w)
        resp.headers["X-Grid-Height"] = str(h)
        resp.headers["X-Grid-Resolution"] = str(res)
        resp.headers["X-Grid-Origin"] = f"{origin[0]},{origin[1]},{origin[2]}"
        return resp
    except FileNotFoundError as exc:
        return _error(404, str(exc))
    except (ValueError, RuntimeError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/maps/<map_name>/edit/save", methods=["POST"])
def post_saved_map_edit_save(map_name: str) -> Any:
    body = request.get_data() or b""
    target_name = str(request.args.get("new_name") or request.headers.get("X-New-Map-Name") or "").strip()
    raw_overwrite = request.args.get("overwrite")
    if raw_overwrite is None:
        raw_overwrite = request.headers.get("X-Overwrite-Map")
    try:
        overwrite = bool(parse_bool_flag(raw_overwrite, default=False, strict=False, field_name="overwrite"))
        return jsonify(bridge.save_edited_map(map_name, target_name, body, overwrite=overwrite))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/maps/<map_name>/regrid", methods=["POST"])
def post_saved_map_regrid(map_name: str) -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        return jsonify(
            bridge.regrid_map(
                map_name,
                str(payload.get("new_name") or ""),
                res=float(parse_float_field(payload.get("res"), default=0.12, field_name="res") or 0.12),
                obs_min=float(parse_float_field(payload.get("obs_min"), default=0.15, field_name="obs_min") or 0.15),
                obs_max=float(parse_float_field(payload.get("obs_max"), default=2.1, field_name="obs_max") or 2.1),
                ground_tol=float(parse_float_field(payload.get("ground_tol"), default=0.15, field_name="ground_tol") or 0.15),
                inflate_m=float(parse_float_field(payload.get("inflate_m"), default=0.0, field_name="inflate_m") or 0.0),
                min_points=int(float(payload.get("min_points", 1) or 1)),
            )
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        return _error(400, str(exc))


@flask_app.route("/api/maps/<map_name>", methods=["DELETE"])
def delete_saved_map(map_name: str) -> Any:
    try:
        return jsonify(bridge.delete_map(map_name))
    except FileNotFoundError as exc:
        return _error(404, str(exc))
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/map/calibration", methods=["POST"])
def post_map_calibration() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        if "calibrated" in payload:
            cal = parse_bool_flag(payload.get("calibrated"), default=None, strict=True, field_name="calibrated")
            payload = {**payload, "calibrated": cal}
        return jsonify(bridge.update_map_calibration(payload))
    except ValueError as exc:
        return _error(400, str(exc))
    except Exception as exc:
        return _error(500, str(exc))


@flask_app.route("/api/map/calibrate/two_point", methods=["POST"])
def post_map_calibrate_two_point() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        return jsonify(bridge.calibrate_map_two_point(payload))
    except ValueError as exc:
        return _error(400, str(exc))
    except Exception as exc:
        return _error(500, str(exc))


@flask_app.route("/api/maps/<map_name>/floor_plan_calibration", methods=["POST"])
def post_map_floor_plan_calibration(map_name: str) -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        merged = {**payload, "map_name": map_name}
        if "calibrated" in merged and merged.get("calibrated") is not None:
            merged["calibrated"] = parse_bool_flag(
                merged.get("calibrated"), default=None, strict=True, field_name="calibrated"
            )
        if "slam_p1" in merged and "svg_p1" in merged:
            return jsonify(bridge.calibrate_map_two_point(merged))
        return jsonify(bridge.update_map_calibration(merged))
    except FileNotFoundError as exc:
        return _error(404, str(exc))
    except ValueError as exc:
        return _error(400, str(exc))
    except Exception as exc:
        return _error(500, str(exc))


@flask_app.route("/api/maps/<map_name>/auto_align_floorplan", methods=["POST"])
def post_map_auto_align_floorplan(map_name: str) -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        return jsonify(bridge.auto_align_floorplan_18f(map_name, payload))
    except FileNotFoundError as exc:
        return _error(404, str(exc))
    except (ValueError, RuntimeError) as exc:
        return _error(400, str(exc))
    except Exception as exc:
        return _error(500, str(exc))


def create_app(custom_bridge: Optional[TourConsoleBridge] = None) -> Flask:
    """Return the unified Flask app, optionally binding a custom TourConsoleBridge (for tests)."""
    global bridge
    if custom_bridge is not None:
        bridge = custom_bridge
    return flask_app


_SHUTDOWN_REGISTERED = False


def _register_shutdown_hooks() -> None:
    global _SHUTDOWN_REGISTERED
    if _SHUTDOWN_REGISTERED:
        return
    _SHUTDOWN_REGISTERED = True

    def _cleanup(*_args: Any) -> None:
        try:
            bridge.shutdown()
        except Exception:
            pass

    atexit.register(_cleanup)
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            prev = signal.getsignal(sig)

            def _handler(signum: int, frame: Any, _prev: Any = prev) -> None:
                _cleanup()
                if callable(_prev):
                    _prev(signum, frame)
                elif _prev == signal.SIG_DFL:
                    raise SystemExit(0)

            signal.signal(sig, _handler)
        except Exception:
            pass


@flask_app.route("/api/agent/policy", methods=["GET", "POST"])
def agent_policy_route() -> Any:
    if request.method == "GET":
        return jsonify(bridge.get_agent_policy())
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    try:
        return jsonify(
            bridge.set_agent_policy(
                autonomy_level=payload.get("autonomy_level"),
                require_confirm_for_nav=payload.get("require_confirm_for_nav"),
                reason=str(payload.get("reason") or "operator"),
            )
        )
    except ValueError as exc:
        return _error(400, str(exc))


@flask_app.route("/api/agent/cancel", methods=["POST"])
def agent_cancel_route() -> Response:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    return jsonify(
        bridge.cancel_agent_task(
            task_id=str(payload.get("task_id") or ""),
            reason=str(payload.get("reason") or "operator_takeover"),
        )
    )


@flask_app.route("/api/agent/tasks", methods=["GET"])
@flask_app.route("/api/agent/tasks/recent", methods=["GET"])
def agent_tasks_recent_route() -> Response:
    limit = int(request.args.get("limit", "10") or 10)
    return jsonify(bridge.get_recent_agent_tasks(limit=limit))


@flask_app.route("/api/agent/tools", methods=["GET"])
def agent_tools_route() -> Response:
    return jsonify(bridge.get_agent_tools())


@flask_app.route("/api/scene_graph_3d/nodes", methods=["GET"])
def scene_graph_nodes_route() -> Response:
    room_id = str(request.args.get("room_id", "") or "")
    node_kind = str(request.args.get("node_kind", request.args.get("source", "all")) or "all")
    label = str(request.args.get("label", "") or "")
    try:
        limit = int(request.args.get("limit", "200") or 200)
    except ValueError:
        limit = 200
    return jsonify(
        bridge.get_scene_graph_nodes(
            room_id=room_id,
            node_kind=node_kind,
            label=label,
            limit=limit,
        )
    )


@flask_app.route("/api/scene_graph_3d/query", methods=["POST"])
def scene_graph_query_route() -> Response:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    return jsonify(
        bridge.query_scene_graph(
            query=str(payload.get("query") or ""),
            room_id=str(payload.get("room_id") or ""),
            node_kind=str(payload.get("node_kind") or payload.get("source") or "all"),
            top_k=int(payload.get("top_k", 5) or 5),
            min_score=float(payload.get("min_score", 0.0) or 0.0),
        )
    )


@flask_app.route("/api/scene_graph_3d/nodes/<node_id>/promote", methods=["POST"])
def scene_graph_promote_route(node_id: str) -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    raw_aliases = payload.get("aliases")
    aliases = [str(a) for a in raw_aliases] if isinstance(raw_aliases, list) else None
    res = bridge.promote_scene_graph_node(
        node_id=node_id,
        name=str(payload.get("name") or ""),
        room_id=str(payload.get("room_id") or ""),
        poi_id=str(payload.get("poi_id") or ""),
        standoff_distance_m=float(payload.get("standoff_distance_m", 1.05) or 1.05),
        aliases=aliases,
        brief_script=str(payload.get("brief_script") or ""),
    )
    if not res.get("success", False):
        return jsonify(res), 400
    return jsonify(res)


@flask_app.route("/api/scene_graph_3d/nodes/<node_id>/navigate", methods=["POST"])
def scene_graph_navigate_route(node_id: str) -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    allow_detour = bool(payload.get("allow_detour", True))
    res = bridge.navigate_scene_graph_node(node_id=node_id, allow_detour=allow_detour)
    return jsonify(res)


@flask_app.route("/api/scene_graph_3d/nodes/<node_id>", methods=["DELETE"])
def scene_graph_delete_node_route(node_id: str) -> Any:
    res = bridge.delete_scene_node_3d(node_id=node_id)
    code = 200 if res.get("success") else (400 if "POI" in str(res.get("message", "")) else 404)
    return jsonify(res), code


@flask_app.route("/api/scene_graph_3d/clear", methods=["POST"])
def scene_graph_clear_route() -> Any:
    payload: Dict[str, Any] = request.get_json(silent=True) or {}
    room_id = str(payload.get("room_id", "") or "").strip()
    res = bridge.clear_open_vocab_scene_nodes(room_id=room_id)
    return jsonify(res)


def main() -> None:
    _register_shutdown_hooks()
    host = os.environ.get("WEB_CONSOLE_HOST", "0.0.0.0")
    port = int(os.environ.get("WEB_CONSOLE_PORT", "8090"))
    try:
        from waitress import serve  # type: ignore

        serve(flask_app, host=host, port=port, threads=24)
    except ImportError:
        flask_app.run(host=host, port=port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
