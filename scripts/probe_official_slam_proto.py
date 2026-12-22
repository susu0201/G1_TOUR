#!/usr/bin/env python3
"""Read-only onboard probe for next robot boot: extracts Official SLAM/MapManager schemas,
ROS 2 / AimRT read-only topic/RPC metadata, and Orin audio/mic gain settings without mutating state.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _run_cmd(cmd: list[str], timeout: float = 5.0) -> dict[str, Any]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout[-8000:],
            "stderr": proc.stderr[-2000:],
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _probe_nav_dir() -> dict[str, Any]:
    root = Path("/agibot/software/nav")
    if not root.exists():
        return {"exists": False}
    files: list[str] = []
    proto_or_yaml: list[str] = []
    db_files: list[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        sp = str(p)
        if len(files) < 250:
            files.append(sp)
        if p.suffix in {".proto", ".yaml", ".yml", ".json", ".pbtxt"} and len(proto_or_yaml) < 80:
            proto_or_yaml.append(sp)
        if p.suffix in {".db", ".sqlite", ".sqlite3"}:
            db_files.append(sp)
    return {
        "exists": True,
        "sample_files": files[:120],
        "config_or_proto_files": proto_or_yaml,
        "db_files": db_files,
    }


def _probe_sqlite_dbs(extra_roots: tuple[str, ...] = ("/agibot/data", "/agibot/software/nav")) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for base in extra_roots:
        root = Path(base)
        if not root.exists():
            continue
        for db_path in sorted(root.rglob("*.db"))[:20]:
            s = str(db_path)
            if s in seen:
                continue
            seen.add(s)
            entry: dict[str, Any] = {"path": s, "size_bytes": db_path.stat().st_size}
            try:
                conn = sqlite3.connect(f"file:{s}?mode=ro", uri=True)
                try:
                    rows = conn.execute(
                        "SELECT type, name, sql FROM sqlite_master WHERE sql IS NOT NULL"
                    ).fetchall()
                    entry["schema"] = [{"type": r[0], "name": r[1], "sql": r[2]} for r in rows]
                finally:
                    conn.close()
            except Exception as exc:
                entry["error"] = str(exc)
            results.append(entry)
    return results


def _probe_aimrt_readonly(base_url: str = "http://127.0.0.1:50000") -> dict[str, Any]:
    # Strictly read-only queries (never StartMapping/StopMapping/SaveMap).
    endpoints = [
        "/rpc/aimdk.protocol.MappingService/GetCurrentWorkingMap",
        "/rpc/aimdk.protocol.MappingService/GetStoredMapNames",
        "/rpc/aimdk.protocol.MappingService/Get2DWholeMap",
        "/rpc/aimdk.protocol.NavService/GetMapList",
        "/rpc/aimdk.protocol.SlamService/GetStatus",
    ]
    out: dict[str, Any] = {}
    for ep in endpoints:
        url = f"{base_url.rstrip('/')}{ep}"
        req = urllib.request.Request(
            url,
            data=b"{}",
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                raw = resp.read(16384)
                out[ep] = {
                    "status": resp.status,
                    "content_type": resp.headers.get("Content-Type", ""),
                    "body_preview": raw.decode("utf-8", errors="replace")[:2000],
                }
        except urllib.error.HTTPError as exc:
            body = exc.read(4096).decode("utf-8", errors="replace")
            out[ep] = {"status": exc.code, "body_preview": body[:1000]}
        except Exception as exc:
            out[ep] = {"error": str(exc)}
    return out


def _probe_ros2_interfaces_and_topics() -> dict[str, Any]:
    topics = _run_cmd(["ros2", "topic", "list", "-t"], timeout=6.0)
    ifaces = _run_cmd(["ros2", "interface", "list"], timeout=6.0)
    aimdk_nav = []
    if ifaces.get("ok"):
        for line in str(ifaces.get("stdout", "")).splitlines():
            low = line.lower()
            if "aimdk_msgs" in low and any(k in low for k in ("map", "slam", "nav", "loc", "audio")):
                aimdk_nav.append(line.strip())
    return {
        "topics": [
            line.strip()
            for line in str(topics.get("stdout", "")).splitlines()
            if any(k in line for k in ("/slam", "/mapping", "/nav", "/aima/hal/audio", "/odom"))
        ],
        "aimdk_msgs_relevant": aimdk_nav[:120],
        "topics_ok": topics.get("ok", False),
    }


def _probe_audio_mixer() -> dict[str, Any]:
    return {
        "arecord_l": _run_cmd(["arecord", "-l"], timeout=3.0),
        "amixer_contents": _run_cmd(["amixer", "contents"], timeout=3.0),
        "pactl_sources": _run_cmd(["pactl", "list", "sources"], timeout=3.0),
    }


def collect_report(aimrt_url: str) -> dict[str, Any]:
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "nav_dir": _probe_nav_dir(),
        "sqlite_dbs": _probe_sqlite_dbs(),
        "aimrt_readonly": _probe_aimrt_readonly(aimrt_url),
        "ros2": _probe_ros2_interfaces_and_topics(),
        "audio_mixer": _probe_audio_mixer(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aimrt-url", default="http://127.0.0.1:50000")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()
    report = collect_report(args.aimrt_url)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
