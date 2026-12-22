"""Pure-Python protobuf wire decoders & file readers for Official AimDK SLAM / MapManager.

Schemas verified directly from /agibot/software/nav/bin/libaimdk-protocol-*.so:
- aimdk.protocol.Map2DRealtimeMapData (/mapping_tele/realtime_2d_map/pb_3Aaimdk_2Eprotocol_2EMap2DRealtimeMapData)
- aimdk.protocol.Get2DWholeMapData (/rpc/aimdk.protocol.MappingService/Get2DWholeMap)
- /agibot/data/var/MapManagerModule/map.db + <map_id>/{map.pcd, occupancy_map.png, occupancy_map.yaml}
"""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import struct
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore


DEFAULT_OFFICIAL_MAP_DIR = Path("/agibot/data/var/MapManagerModule")


# ---------------------------------------------------------------------------
# Minimal Protobuf Wire-Format Reader (no generated _pb2.py required)
# ---------------------------------------------------------------------------


def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    shift = 0
    val = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        if shift > 63:
            raise ValueError("malformed protobuf varint")
    raise ValueError("truncated protobuf varint")


def _to_int32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if (v & 0x80000000) else v


def _iter_proto_fields(buf: bytes):
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            if pos + 8 > n:
                raise ValueError("truncated 64-bit protobuf field")
            val_bytes = buf[pos : pos + 8]
            pos += 8
            yield field_num, wire_type, val_bytes
        elif wire_type == 2:
            ln, pos = _read_varint(buf, pos)
            if pos + ln > n:
                raise ValueError("truncated length-delimited protobuf field")
            val_bytes = buf[pos : pos + ln]
            pos += ln
            yield field_num, wire_type, val_bytes
        elif wire_type == 5:
            if pos + 4 > n:
                raise ValueError("truncated 32-bit protobuf field")
            val_bytes = buf[pos : pos + 4]
            pos += 4
            yield field_num, wire_type, val_bytes
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")


def _decode_pixel(buf: bytes) -> Tuple[int, int]:
    u, v = 0, 0
    for fnum, wt, val in _iter_proto_fields(buf):
        if wt == 0:
            if fnum == 1:
                u = _to_int32(int(val))
            elif fnum == 2:
                v = _to_int32(int(val))
    return u, v


def _decode_pixel_pose(buf: bytes) -> Tuple[int, int, float]:
    u, v, ang = 0, 0, 0.0
    for fnum, wt, val in _iter_proto_fields(buf):
        if fnum == 1 and wt == 2:
            u, v = _decode_pixel(bytes(val))
        elif fnum == 2 and wt == 1:
            ang = struct.unpack("<d", bytes(val))[0]
    return u, v, ang


def _decode_map_2d_info(buf: bytes) -> Dict[str, Any]:
    res = 0.05
    width = 0
    height = 0
    origin_u, origin_v, origin_ang = 0, 0, 0.0
    for fnum, wt, val in _iter_proto_fields(buf):
        if fnum == 1 and wt == 1:
            res = struct.unpack("<d", bytes(val))[0]
        elif fnum == 2 and wt == 0:
            width = int(val)
        elif fnum == 3 and wt == 0:
            height = int(val)
        elif fnum == 4 and wt == 2:
            origin_u, origin_v, origin_ang = _decode_pixel_pose(bytes(val))
    return {
        "resolution": float(res) if res > 0 else 0.05,
        "width": width,
        "height": height,
        "origin_u": origin_u,
        "origin_v": origin_v,
        "origin_angle": float(origin_ang),
    }


def decode_realtime_2d_map(pb_bytes: bytes) -> Dict[str, Any]:
    """Decode aimdk.protocol.Map2DRealtimeMapData protobuf payload."""
    out: Dict[str, Any] = {
        "cur_pos": None,
        "map_info": {"resolution": 0.05, "width": 0, "height": 0, "origin_u": 0, "origin_v": 0, "origin_angle": 0.0},
        "lidar_points": [],
        "trajectory": [],
        "map_data": b"",
    }
    if not pb_bytes:
        return out
    for fnum, wt, val in _iter_proto_fields(bytes(pb_bytes)):
        if fnum == 1 and wt == 2:
            out["cur_pos"] = _decode_pixel_pose(bytes(val))
        elif fnum == 3 and wt == 2:
            out["map_info"] = _decode_map_2d_info(bytes(val))
        elif fnum == 4 and wt == 2:
            out["lidar_points"].append(_decode_pixel(bytes(val)))
        elif fnum == 5 and wt == 2:
            out["trajectory"].append(_decode_pixel(bytes(val)))
        elif fnum == 6 and wt == 2:
            out["map_data"] = bytes(val)
    return out


# ---------------------------------------------------------------------------
# PCL .pcd Reader (v0.7 binary & ascii) + Official MapManager DB Reader
# ---------------------------------------------------------------------------


def load_pcd_xyz(pcd_path: Path) -> Any:
    """Read PCL .pcd (DATA ascii or DATA binary) into contiguous (N, 3) float32 xyz."""
    if np is None:
        raise RuntimeError("numpy required to load PCD")
    raw = Path(pcd_path).read_bytes()
    header_lines: List[str] = []
    pos = 0
    n = len(raw)
    data_mode = ""
    while pos < n:
        nl = raw.find(b"\n", pos)
        if nl < 0:
            line_b = raw[pos:]
            pos = n
        else:
            line_b = raw[pos:nl]
            pos = nl + 1
        line = line_b.decode("utf-8", errors="replace").strip()
        if not line or line.startswith("#"):
            continue
        header_lines.append(line)
        if line.upper().startswith("DATA "):
            data_mode = line.split(None, 1)[1].strip().lower()
            break

    fields: List[str] = []
    sizes: List[int] = []
    types: List[str] = []
    counts: List[int] = []
    points = 0
    for line in header_lines:
        parts = line.split()
        key = parts[0].upper()
        if key == "FIELDS":
            fields = [p.lower() for p in parts[1:]]
        elif key == "SIZE":
            sizes = [int(p) for p in parts[1:]]
        elif key == "TYPE":
            types = [p.upper() for p in parts[1:]]
        elif key == "COUNT":
            counts = [int(p) for p in parts[1:]]
        elif key == "POINTS":
            points = int(parts[1])

    if not fields:
        return np.zeros((0, 3), dtype=np.float32)
    if not counts:
        counts = [1] * len(fields)
    if "x" not in fields or "y" not in fields or "z" not in fields:
        raise ValueError(f"PCD missing x/y/z fields: {fields}")

    if data_mode == "ascii":
        text = raw[pos:].decode("utf-8", errors="replace")
        rows = []
        col_offsets = []
        cur = 0
        for c in counts:
            col_offsets.append(cur)
            cur += max(1, c)
        ix, iy, iz = col_offsets[fields.index("x")], col_offsets[fields.index("y")], col_offsets[fields.index("z")]
        need = max(ix, iy, iz) + 1
        for line in text.splitlines():
            parts = line.split()
            if len(parts) < need:
                continue
            try:
                x, y, z = float(parts[ix]), float(parts[iy]), float(parts[iz])
                rows.append((x, y, z))
            except ValueError:
                continue
        arr = np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 3), dtype=np.float32)
        return arr[np.isfinite(arr).all(axis=1)] if len(arr) else arr

    if data_mode == "binary":
        type_map = {("F", 4): "<f4", ("F", 8): "<f8", ("I", 1): "<i1", ("I", 2): "<i2", ("I", 4): "<i4", ("U", 1): "<u1", ("U", 2): "<u2", ("U", 4): "<u4"}
        dtype_fields = []
        for idx, (fname, sz, tp, cnt) in enumerate(zip(fields, sizes, types, counts)):
            dt = type_map.get((tp, sz), f"V{sz}")
            sub_name = fname if fname not in {df[0] for df in dtype_fields} else f"{fname}_{idx}"
            if cnt == 1:
                dtype_fields.append((sub_name, dt))
            else:
                dtype_fields.append((sub_name, dt, (cnt,)))
        struct_dt = np.dtype(dtype_fields)
        payload = raw[pos:]
        n_avail = len(payload) // struct_dt.itemsize
        n_use = min(points, n_avail) if points > 0 else n_avail
        if n_use <= 0:
            return np.zeros((0, 3), dtype=np.float32)
        arr_st = np.frombuffer(payload[: n_use * struct_dt.itemsize], dtype=struct_dt)
        xyz = np.column_stack([arr_st["x"], arr_st["y"], arr_st["z"]]).astype(np.float32)
        return xyz[np.isfinite(xyz).all(axis=1)]

    raise ValueError(f"Unsupported PCD DATA mode: {data_mode or 'unknown'}")


def list_official_db_maps(
    db_path: Optional[Path] = None,
    map_root: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Read Official MapManager sqlite database and locate saved map artifacts."""
    root = map_root or DEFAULT_OFFICIAL_MAP_DIR
    db = db_path or (root / "map.db")
    if not db.is_file():
        return []
    out: List[Dict[str, Any]] = []
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            cur_id = ""
            try:
                row = conn.execute("SELECT map_id FROM current_map LIMIT 1").fetchone()
                if row:
                    cur_id = str(row[0] or "")
            except sqlite3.Error:
                pass
            rows = conn.execute("SELECT map_id, map_version, map_name, map_info FROM map").fetchall()
        finally:
            conn.close()
    except sqlite3.Error:
        return []

    for mid, mver, mname, minfo_raw in rows:
        mid_s = str(mid or "").strip()
        mname_s = str(mname or mid_s).strip()
        parsed_info: Dict[str, Any] = {}
        try:
            if isinstance(minfo_raw, str) and minfo_raw.strip():
                obj = json.loads(minfo_raw)
                if isinstance(obj, dict):
                    parsed_info = obj
        except Exception:
            pass
        # Locate map directory (<root>/<map_id> or <root>/<map_name> or any matching yaml/png/pcd)
        cand_dir = None
        for sub in (root / mid_s, root / mname_s):
            if sub.is_dir():
                cand_dir = sub
                break
        pcd_path = (cand_dir / "map.pcd") if (cand_dir and (cand_dir / "map.pcd").is_file()) else None
        occ_png = (cand_dir / "occupancy_map.png") if (cand_dir and (cand_dir / "occupancy_map.png").is_file()) else None
        occ_yaml = (cand_dir / "occupancy_map.yaml") if (cand_dir and (cand_dir / "occupancy_map.yaml").is_file()) else None
        out.append(
            {
                "map_id": mid_s,
                "map_version": str(mver or ""),
                "map_name": mname_s,
                "is_current": bool(cur_id and cur_id == mid_s),
                "info": parsed_info,
                "dir": str(cand_dir) if cand_dir else "",
                "has_pcd": bool(pcd_path),
                "has_occupancy_png": bool(occ_png),
                "has_occupancy_yaml": bool(occ_yaml),
            }
        )
    return out
