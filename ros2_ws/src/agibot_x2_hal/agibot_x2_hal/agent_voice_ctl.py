"""Built-in X2 voice interaction switcher via AimDK AgentProperties + soc2 em-server reload.

Strictly reloads ONLY the `agent` process on soc2 (10.0.200.42:50080) and never touches
`mc` (locomotion controller) or rebooting, preserving `/agent/process_audio_output`.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore

DEFAULT_EM_SERVER_URL = os.environ.get("X2_SOC2_EM_URL", "http://10.0.200.42:50080")
DEFAULT_AGENT_CONFIG_PATH = Path(
    os.environ.get("X2_AGENT_CONFIG_PATH", "/agibot/nfs/soc2/var/agent/agent_config.yaml")
)
DEFAULT_OMNIS_CONFIG_PATH = Path(
    os.environ.get(
        "X2_OMNIS_SDK_CONFIG_PATH",
        "/agibot/nfs/soc2/var/agent/omnis_sdk/omnis_sdk_config.json",
    )
)


def em_request(
    em_url: str,
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout_s: float = 5.0,
) -> Tuple[int, Any]:
    """Send an HTTP request to soc2 em-server JSON RPC API."""
    url = f"{em_url.rstrip('/')}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: Dict[str, str] = {}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return int(resp.status), json.loads(raw)
            except json.JSONDecodeError:
                return int(resp.status), raw
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        try:
            return int(exc.code), json.loads(raw)
        except json.JSONDecodeError:
            return int(exc.code), raw


def _read_config_mapping(path: Path) -> Optional[Dict[str, Any]]:
    """Read JSON/YAML mapping safely. Returns None if an existing file cannot be parsed."""
    if not path.exists():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
    except Exception:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        data = json.loads(stripped)
        return data if isinstance(data, dict) else None
    except Exception:
        pass
    if yaml is not None:
        try:
            data = yaml.safe_load(stripped)
            return data if isinstance(data, dict) else None
        except Exception:
            return None
    return None


def _read_json_file(path: Path) -> Dict[str, Any]:
    parsed = _read_config_mapping(path)
    return parsed if isinstance(parsed, dict) else {}


def _write_agent_config_run_mode(agent_cfg_path: Path, mode: str) -> bool:
    if not agent_cfg_path.exists():
        return False
    data = _read_config_mapping(agent_cfg_path)
    if data is None:
        # Refuse to overwrite an existing unreadable/corrupt config with an empty dict.
        return False
    data["run_mode"] = mode
    fd, tmp_name = tempfile.mkstemp(prefix=".agent_cfg_", suffix=".tmp", dir=str(agent_cfg_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.chmod(tmp_name, 0o666)
        os.replace(tmp_name, agent_cfg_path)
        return True
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _ensure_agent_config_writable(agent_cfg_path: Path) -> bool:
    """Ensure agent_config.yaml is 0666-writable across NFS UID mapping so soc2 agent can update it."""
    if not agent_cfg_path.exists():
        return False
    try:
        st_mode = agent_cfg_path.stat().st_mode & 0o777
        if (st_mode & 0o666) == 0o666:
            return True
        try:
            os.chmod(agent_cfg_path, 0o666)
            return True
        except OSError:
            # File may be owned by nfs:nogroup after an earlier mkstemp(0600); rewrite with 0666 atomically.
            data = _read_config_mapping(agent_cfg_path)
            if data is None:
                return False
            cur_mode = str(data.get("run_mode", "") or "").strip() or "normal"
            return _write_agent_config_run_mode(agent_cfg_path, cur_mode)
    except Exception:
        return False


def read_builtin_voice_status(
    em_url: str = DEFAULT_EM_SERVER_URL,
    agent_cfg_path: Path = DEFAULT_AGENT_CONFIG_PATH,
    omnis_cfg_path: Path = DEFAULT_OMNIS_CONFIG_PATH,
    timeout_s: float = 3.0,
) -> Dict[str, Any]:
    """Read persisted agent_config.yaml, runtime omnis_sdk_config.json, and soc2 em-server state."""
    agent_cfg_path = Path(agent_cfg_path)
    omnis_cfg_path = Path(omnis_cfg_path)

    agent_cfg = _read_json_file(agent_cfg_path)
    omnis_cfg = _read_json_file(omnis_cfg_path)

    configured_mode = str(agent_cfg.get("run_mode", "") or "").strip() or "unknown"
    raw_omnis_mode = omnis_cfg.get("run_mode")
    omnis_run_mode: Optional[int] = None
    if isinstance(raw_omnis_mode, int) and not isinstance(raw_omnis_mode, bool):
        omnis_run_mode = raw_omnis_mode
    elif isinstance(raw_omnis_mode, str) and raw_omnis_mode.isdigit():
        omnis_run_mode = int(raw_omnis_mode)

    agent_reachable = False
    agent_pid: Optional[int] = None
    agent_status = "unknown"
    try:
        code, body = em_request(em_url, "GET", "/json/get_app_info", {"app_name": "agent"}, timeout_s=timeout_s)
        if code == 200 and isinstance(body, dict) and isinstance(body.get("data"), dict):
            agent_reachable = True
            info = body["data"]
            if info.get("pid") is not None:
                agent_pid = int(info["pid"])
            agent_status = str(info.get("status", "unknown"))
    except Exception:
        agent_reachable = False

    if omnis_run_mode == 1:
        effective_mode = "normal"
    elif omnis_run_mode == 2:
        effective_mode = "only_voice"
    elif configured_mode in ("normal", "only_voice"):
        effective_mode = configured_mode
    else:
        effective_mode = "unknown"

    enabled = effective_mode == "normal"
    in_sync = configured_mode == effective_mode and configured_mode in ("normal", "only_voice")
    supported = bool(agent_reachable or agent_cfg_path.exists() or omnis_cfg_path.exists())

    return {
        "supported": supported,
        "enabled": enabled,
        "configured_mode": configured_mode,
        "effective_mode": effective_mode,
        "omnis_run_mode": omnis_run_mode,
        "in_sync": in_sync,
        "agent_reachable": agent_reachable,
        "agent_pid": agent_pid,
        "agent_status": agent_status,
        "em_url": em_url,
    }


def set_agent_run_mode_ros2(mode: str, timeout_s: float = 3.0) -> bool:
    """Persist AimDK AGENT_PROPERTY_RUN_MODE via ROS 2 SetAgentPropertiesRequest."""
    try:
        import rclpy  # type: ignore
        from aimdk_msgs.msg import (  # type: ignore
            AgentProperties,
            AgentPropertiesValue,
            AgentPropertyIdType,
            CommonRequest,
            RequestHeader,
        )
        from aimdk_msgs.srv import SetAgentPropertiesRequest  # type: ignore
    except ImportError:
        return False

    did_init = False
    node = None
    try:
        if not rclpy.ok():
            rclpy.init(args=None)
            did_init = True
        node = rclpy.create_node(f"x2_builtin_voice_ctl_{int(time.time() * 1000) & 0xFFFF}")
        cli = node.create_client(SetAgentPropertiesRequest, "/aimdk_5Fmsgs/srv/SetAgentPropertiesRequest")
        if not cli.wait_for_service(timeout_sec=min(timeout_s, 2.0)):
            return False
        req = SetAgentPropertiesRequest.Request(
            header=CommonRequest(header=RequestHeader(stamp=node.get_clock().now().to_msg())),
            contents=AgentProperties(properties=[AgentPropertiesValue(key=AgentPropertyIdType(value=2), value=mode)]),
        )
        fut = cli.call_async(req)
        deadline = time.monotonic() + timeout_s
        while not fut.done() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
        return fut.done() and fut.result() is not None
    except Exception:
        return False
    finally:
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass
        if did_init and rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:
                pass


def set_builtin_voice(
    enabled: bool,
    *,
    force_reload: bool = False,
    set_property_fn: Optional[Callable[[str], bool]] = None,
    em_url: str = DEFAULT_EM_SERVER_URL,
    agent_cfg_path: Path = DEFAULT_AGENT_CONFIG_PATH,
    omnis_cfg_path: Path = DEFAULT_OMNIS_CONFIG_PATH,
    stop_timeout_s: float = 20.0,
    start_timeout_s: float = 15.0,
    wait_ready_s: float = 12.0,
    poll_interval_s: float = 0.5,
) -> Dict[str, Any]:
    """Switch X2 built-in voice between 'normal' (enabled=True) and 'only_voice' (enabled=False) and reload agent."""
    agent_cfg_path = Path(agent_cfg_path)
    omnis_cfg_path = Path(omnis_cfg_path)
    target_mode = "normal" if enabled else "only_voice"
    target_int = 1 if enabled else 2

    cur = read_builtin_voice_status(
        em_url=em_url,
        agent_cfg_path=agent_cfg_path,
        omnis_cfg_path=omnis_cfg_path,
    )
    if (
        not force_reload
        and cur["effective_mode"] == target_mode
        and cur["configured_mode"] == target_mode
        and str(cur["agent_status"]).startswith("Running")
    ):
        return {
            **cur,
            "success": True,
            "reloaded": False,
            "message": f"内置语音已处于目标模式 ({target_mode})",
        }

    if agent_cfg_path.exists():
        _ensure_agent_config_writable(agent_cfg_path)

    prop_ok = False
    if set_property_fn is not None:
        prop_ok = bool(set_property_fn(target_mode))
    else:
        prop_ok = set_agent_run_mode_ros2(target_mode)
    if not prop_ok and agent_cfg_path.exists():
        prop_ok = _write_agent_config_run_mode(agent_cfg_path, target_mode)
    elif prop_ok and agent_cfg_path.exists():
        # Ensure persisted YAML agrees only if RPC was async/stale, keeping 0o666 permissions intact
        cfg_now = _read_json_file(agent_cfg_path)
        if cfg_now.get("run_mode") != target_mode:
            _write_agent_config_run_mode(agent_cfg_path, target_mode)

    stop_ok = False
    stop_detail = ""
    try:
        code, body = em_request(
            em_url,
            "POST",
            "/json/stop_app",
            {"app_name": "agent"},
            timeout_s=stop_timeout_s,
        )
        body_str = json.dumps(body, ensure_ascii=False) if isinstance(body, dict) else str(body)
        if code == 200 or "not running" in body_str.lower() or "未运行" in body_str:
            stop_ok = True
        else:
            stop_detail = f"stop_app HTTP {code}: {body_str}"
    except Exception as exc:
        stop_detail = f"stop_app failed: {exc}"

    if not stop_ok:
        after = read_builtin_voice_status(
            em_url=em_url,
            agent_cfg_path=agent_cfg_path,
            omnis_cfg_path=omnis_cfg_path,
        )
        return {
            **after,
            "success": False,
            "reloaded": False,
            "message": stop_detail or "停止 soc2 agent 失败",
        }

    time.sleep(min(1.5, poll_interval_s * 3.0))

    start_ok = False
    start_detail = ""
    try:
        code, body = em_request(
            em_url,
            "POST",
            "/json/start_app",
            {"app_name": "agent"},
            timeout_s=start_timeout_s,
        )
        body_str = json.dumps(body, ensure_ascii=False) if isinstance(body, dict) else str(body)
        if code == 200 or "already running" in body_str.lower():
            start_ok = True
        else:
            start_detail = f"start_app HTTP {code}: {body_str}"
    except Exception as exc:
        start_detail = f"start_app failed: {exc}"

    deadline = time.monotonic() + max(poll_interval_s, wait_ready_s)
    latest = read_builtin_voice_status(
        em_url=em_url,
        agent_cfg_path=agent_cfg_path,
        omnis_cfg_path=omnis_cfg_path,
    )
    while time.monotonic() < deadline:
        running = str(latest["agent_status"]).startswith("Running")
        if running and latest["omnis_run_mode"] == target_int:
            break
        time.sleep(poll_interval_s)
        latest = read_builtin_voice_status(
            em_url=em_url,
            agent_cfg_path=agent_cfg_path,
            omnis_cfg_path=omnis_cfg_path,
        )

    running = str(latest["agent_status"]).startswith("Running")
    synced = latest["omnis_run_mode"] == target_int if latest["omnis_run_mode"] is not None else latest["effective_mode"] == target_mode
    success = bool(start_ok and running and synced)
    if success:
        msg = f"已切换内置语音为 {target_mode}（run_mode={target_int}）并重载 soc2 agent"
    else:
        msg = start_detail or (
            f"soc2 agent 状态异常 (status={latest['agent_status']}, omnis_run_mode={latest['omnis_run_mode']}, "
            f"expected={target_int})"
        )

    return {
        **latest,
        "success": success,
        "reloaded": True,
        "message": msg,
    }
