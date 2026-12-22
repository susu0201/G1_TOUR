#!/usr/bin/env python3
"""Read-only diagnostic prober for AgiBot X2 Ultra installed motions & MC motion_list.yaml.

Run on the X2 Orin NX (after sourcing /agibot/software/entry/cfg/env.sh) to inspect:
1. Live /aimdk_5Fmsgs/srv/GetMcMotions response (every installed McMotion tag/type).
2. Installed /agibot/software/mc_param/robot/*/motion_list.yaml & classic/animation/*.csv files.
3. Live /aima/mc/common/state snapshot (action, fsm_state, motion_status.player_state).
4. Cross-check against config/robot_actions.yaml.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _bootstrap_aimdk_python_paths() -> List[str]:
    """Ensure onboard AimDK Python dist-packages are importable even without local_setup.bash."""
    patterns = [
        "/agibot/software/common/local/lib/python3.*/dist-packages",
        "/agibot/software/common/lib/python3.*/site-packages",
        "/agibot/software/orbbec_camera/aimdk_msgs/local/lib/python3.*/dist-packages",
        "/agibot/software/common/share/aimdk_msgs/../../../lib/python3.*/site-packages",
    ]
    added: List[str] = []
    for pat in patterns:
        for path_str in sorted(glob.glob(pat)):
            p = str(Path(path_str).resolve())
            if Path(p).is_dir() and p not in sys.path:
                sys.path.append(p)
                added.append(p)
    return added


def mine_soc0_mc_logs(log_glob: str = "/agibot/nfs/soc0/log/log_*/mc/mc.log*") -> Dict[str, Any]:
    """Read-only miner over soc0 MotionControl logs to find verified vs missing (motion, area) -> CSV pairs."""
    verified_pairs: Set[Tuple[int, int]] = set()
    failed_pairs: Set[Tuple[int, int]] = set()
    verified_csvs: Set[str] = set()
    log_files = sorted(glob.glob(log_glob))
    # Track pending (motion, area) within the same log file; AniPlayer logs error immediately if missing
    req_re = re.compile(
        r"(?:SetMcPresetMotion[^\n]*?\b(?:preset_)?motion(?:_id)?[:=]\s*(\d+)\b[^\n]*?\b(?:control_)?area(?:_id)?[:=]\s*(\d+)\b)|"
        r"\b(?:control_)?area(?:_id)?[:=]\s*(\d+)\b[^\n]*?\b(?:preset_)?motion(?:_id)?[:=]\s*(\d+)\b|"
        r"\b(?:preset_)?motion(?:_id)?[:=]\s*(\d+)\b[^\n]*?\b(?:control_)?area(?:_id)?[:=]\s*(\d+)\b|"
        r"preset\s*motion\s*[:=]\s*\(?\s*(\d+)\s*,\s*(\d+)\s*\)?",
        re.IGNORECASE,
    )
    csv_re = re.compile(r"([A-Za-z0-9_]+\.csv)", re.IGNORECASE)
    for fp in log_files:
        last_pair: Optional[Tuple[int, int]] = None
        try:
            text = Path(fp).read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for line in text.splitlines():
            m = req_re.search(line)
            if m:
                if m.group(1) and m.group(2):
                    last_pair = (int(m.group(1)), int(m.group(2)))
                elif m.group(3) and m.group(4):
                    last_pair = (int(m.group(4)), int(m.group(3)))
                elif m.group(5) and m.group(6):
                    last_pair = (int(m.group(5)), int(m.group(6)))
                if last_pair is not None and "cannot be found" not in line.lower():
                    m_csv = csv_re.search(line)
                    if m_csv:
                        verified_csvs.add(m_csv.group(1))
                        verified_pairs.add(last_pair)
                        last_pair = None
                continue
            low = line.lower()
            if "animation path cannot be found" in low or "aniplayer" in low and "cannot be found" in low:
                if last_pair is not None:
                    failed_pairs.add(last_pair)
                    verified_pairs.discard(last_pair)
                    last_pair = None
                continue
            m_csv = csv_re.search(line)
            if m_csv and ("aniplayer" in low or "animation" in low or "play" in low or "preset" in low):
                verified_csvs.add(m_csv.group(1))
                if last_pair is not None and last_pair not in failed_pairs:
                    verified_pairs.add(last_pair)
                    last_pair = None
        if last_pair is not None and last_pair not in failed_pairs:
            verified_pairs.add(last_pair)

    verified_list = sorted([[m, a] for m, a in verified_pairs if (m, a) not in failed_pairs])
    failed_list = sorted([[m, a] for m, a in failed_pairs])
    return {
        "log_files_scanned": len(log_files),
        "verified_pairs": verified_list,
        "failed_pairs": failed_list,
        "verified_csvs": sorted(verified_csvs),
    }


def extract_motions_from_response(resp: Any) -> List[Dict[str, Any]]:
    """Extract McMotion items from AimDK GetMcMotions.Response (singular `motion` field in IDL)."""
    if resp is None:
        return []
    items = getattr(resp, "motion", None)
    if items is None:
        items = getattr(resp, "motions", None)
    if items is None:
        inner = getattr(resp, "response", None)
        if inner is not None:
            items = getattr(inner, "motion", None)
            if items is None:
                items = getattr(inner, "motions", None)
    parsed: List[Dict[str, Any]] = []
    for m in items or ():
        tag = str(getattr(m, "tag", "") or "").strip()
        mtype_obj = getattr(m, "type", 0)
        mtype = int(getattr(mtype_obj, "value", mtype_obj) or 0)
        if tag or mtype:
            parsed.append({"tag": tag, "type": mtype})
    return parsed


def build_verified_whitelist(
    actions_yaml_path: Path,
    probed_motions: Iterable[Dict[str, Any]],
    filesystem_info: Optional[Dict[str, Any]] = None,
    soc0_evidence: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Cross-check probed GetMcMotions tags, soc0 MC logs, and disk assets against config/robot_actions.yaml."""
    raw = yaml.safe_load(actions_yaml_path.read_text(encoding="utf-8")) if actions_yaml_path.is_file() else {}
    gestures = list((raw or {}).get("gestures") or [])

    probed_tags: List[str] = []
    probed_tags_lower: Set[str] = set()
    probed_nums: Set[int] = set()
    for item in probed_motions or ():
        tag = str(item.get("tag", "") or "").strip()
        if not tag:
            continue
        probed_tags.append(tag)
        low = tag.lower()
        probed_tags_lower.add(low)
        for num_str in re.findall(r"\b(\d{4})\b", tag):
            try:
                probed_nums.add(int(num_str))
            except ValueError:
                pass

    csv_names_lower: Set[str] = set()
    for name in (filesystem_info or {}).get("animation_csv_sample") or ():
        csv_names_lower.add(str(name).lower())
        for num_str in re.findall(r"(\d{4})", str(name)):
            try:
                probed_nums.add(int(num_str))
            except ValueError:
                pass

    soc0_pairs: Set[Tuple[int, int]] = set()
    soc0_motions: Set[int] = set()
    for pair in (soc0_evidence or {}).get("verified_pairs") or ():
        try:
            m_id, a_id = int(pair[0]), int(pair[1])
            soc0_pairs.add((m_id, a_id))
            soc0_motions.add(m_id)
        except (TypeError, ValueError, IndexError):
            pass
    for csv_n in (soc0_evidence or {}).get("verified_csvs") or ():
        csv_names_lower.add(str(csv_n).lower())

    verified_ids: List[str] = []
    verified_motion_ids: List[int] = []
    unverified_ids: List[str] = []
    has_probe_evidence = bool(probed_tags_lower or probed_nums or csv_names_lower or soc0_pairs)

    for g in gestures:
        if not isinstance(g, dict) or not g.get("id"):
            continue
        gid = str(g["id"]).strip().lower()
        try:
            mid = int(g.get("motion", 0))
        except (TypeError, ValueError):
            mid = 0
        try:
            aid = int(g.get("area", 0))
        except (TypeError, ValueError):
            aid = 0
        aliases = [str(a).strip().lower() for a in (g.get("aliases") or []) if str(a).strip()]
        candidates = [gid, *aliases]
        matched = False
        if has_probe_evidence:
            if mid == 6001 and any(pm == 6001 and 21 <= pa <= 48 for pm, pa in soc0_pairs):
                matched = True
            elif (mid, aid) in soc0_pairs:
                matched = True
            elif mid and mid in probed_nums:
                matched = True
            else:
                for tok in candidates:
                    norm = tok.replace("_", "")
                    if any(tok in t or norm in t.replace("_", "") for t in probed_tags_lower):
                        matched = True
                        break
                    if any(tok in c or norm in c.replace("_", "") for c in csv_names_lower):
                        matched = True
                        break
        else:
            matched = bool(g.get("verified", True))

        if matched:
            verified_ids.append(gid)
            if mid and mid not in verified_motion_ids:
                verified_motion_ids.append(mid)
        else:
            unverified_ids.append(gid)

    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "probe_x2_motions.py",
        "has_probe_evidence": has_probe_evidence,
        "probe_motion_count": len(probed_tags),
        "soc0_verified_pairs": sorted([[m, a] for m, a in soc0_pairs]),
        "verified_gesture_ids": verified_ids,
        "verified_motion_ids": sorted(verified_motion_ids),
        "unverified_gesture_ids": unverified_ids,
        "probed_motion_tags": probed_tags,
    }


def _inspect_filesystem_assets() -> Dict[str, Any]:
    yaml_files = sorted(glob.glob("/agibot/software/mc_param/robot/*/motion_list.yaml"))
    yaml_files += sorted(glob.glob("/agibot/nfs/soc0/**/motion_list.yaml", recursive=True))
    csv_files = sorted(glob.glob("/agibot/software/mc_param/robot/**/animation/*.csv", recursive=True))
    csv_files += sorted(glob.glob("/agibot/nfs/soc0/**/classic/animation/*.csv", recursive=True))
    return {
        "motion_list_yamls": yaml_files[:10],
        "animation_csv_count": len(csv_files),
        "animation_csv_sample": [Path(p).name for p in csv_files[:40]],
    }


def _query_ros2_readonly() -> Dict[str, Any]:
    out: Dict[str, Any] = {"ros2_ok": False, "motions": [], "mc_state": None, "error": ""}
    _bootstrap_aimdk_python_paths()
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
        from aimdk_msgs.srv import GetMcMotions  # type: ignore
        from aimdk_msgs.msg import McCommonState  # type: ignore
    except Exception as exc:
        out["error"] = f"ROS2/aimdk_msgs unavailable: {exc}"
        return out

    rclpy.init()
    node = Node("probe_x2_motions_ro")
    try:
        out["ros2_ok"] = True
        # 1. Sample /aima/mc/common/state
        mc_snap: Dict[str, Any] = {}

        def _on_mc(msg: Any) -> None:
            ai = getattr(msg, "action_info", None)
            ms = getattr(msg, "motion_status", None)
            fs = getattr(msg, "fsm_state", None)
            mc_snap["action_desc"] = str(getattr(ai, "action_desc", "") or "")
            mc_snap["action_value"] = int(getattr(getattr(ai, "current_action", None), "value", 0) or 0)
            mc_snap["fsm_state"] = int(getattr(fs, "current_state", 0) or 0)
            if ms is not None:
                mc_snap["motion_player_state"] = int(getattr(getattr(ms, "player_state", None), "value", 0) or 0)
                mc_snap["motion_control_area"] = int(getattr(getattr(ms, "control_area", None), "value", 0) or 0)
                mc_snap["motion_name"] = str(getattr(ms, "motion", "") or "")

        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)
        node.create_subscription(McCommonState, "/aima/mc/common/state", _on_mc, qos)
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.1)
            if mc_snap:
                break
        out["mc_state"] = mc_snap or None

        # 2. Query GetMcMotions
        cli = node.create_client(GetMcMotions, "/aimdk_5Fmsgs/srv/GetMcMotions")
        if cli.wait_for_service(timeout_sec=2.5):
            fut = cli.call_async(GetMcMotions.Request())
            rclpy.spin_until_future_complete(node, fut, timeout_sec=3.0)
            resp = fut.result()
            if resp is not None:
                out["motions"] = extract_motions_from_response(resp)
            else:
                out["error"] = "GetMcMotions timed out"
        else:
            out["error"] = "/aimdk_5Fmsgs/srv/GetMcMotions not available on DDS graph"
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only prober for AgiBot X2 Ultra installed motions.")
    parser.add_argument(
        "--write-verified",
        nargs="?",
        const=str(REPO_ROOT / "config/robot_actions_verified.yaml"),
        default="",
        help="Write verified motion whitelist YAML (default: config/robot_actions_verified.yaml).",
    )
    parser.add_argument(
        "--update-actions-yaml",
        action="store_true",
        help="Update verified flags directly in config/robot_actions.yaml based on probe output.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow writing whitelist even when no live ROS2/soc0 probe evidence was found.",
    )
    args = parser.parse_args(argv)

    actions_yaml = REPO_ROOT / "config/robot_actions.yaml"
    fs_info = _inspect_filesystem_assets()
    soc0_info = mine_soc0_mc_logs()
    ros_info = _query_ros2_readonly()
    whitelist = build_verified_whitelist(actions_yaml, ros_info.get("motions") or [], fs_info, soc0_evidence=soc0_info)

    written_files: List[str] = []
    skipped_write_reason = ""
    if args.write_verified or args.update_actions_yaml:
        if not whitelist.get("has_probe_evidence") and not args.force:
            skipped_write_reason = "no_probe_evidence"
        else:
            if args.write_verified:
                out_path = Path(args.write_verified)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(
                    yaml.safe_dump(whitelist, allow_unicode=True, sort_keys=False),
                    encoding="utf-8",
                )
                written_files.append(str(out_path))

            if args.update_actions_yaml and actions_yaml.is_file():
                verified_set = set(whitelist["verified_gesture_ids"])
                raw = yaml.safe_load(actions_yaml.read_text(encoding="utf-8")) or {}
                for g in raw.get("gestures") or []:
                    if isinstance(g, dict) and g.get("id"):
                        g["verified"] = str(g["id"]).strip().lower() in verified_set
                actions_yaml.write_text(
                    yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
                    encoding="utf-8",
                )
                written_files.append(str(actions_yaml))

    report = {
        "repo_actions_yaml": str(actions_yaml),
        "filesystem": fs_info,
        "soc0_mc_logs": soc0_info,
        "ros2": ros_info,
        "verified_summary": {
            "has_probe_evidence": bool(whitelist.get("has_probe_evidence")),
            "verified_count": len(whitelist["verified_gesture_ids"]),
            "unverified_count": len(whitelist["unverified_gesture_ids"]),
            "written_files": written_files,
            "skipped_write_reason": skipped_write_reason,
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
