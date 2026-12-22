"""Per-day JSONL persistence for tour dialogue transcripts and operator chats."""

from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_HEAVY_KEYS = ("image_b64", "wav_b64", "audio_b64", "pcm_b64")


class DailyDialogueStore:
    """Stores dialogue entries per local calendar day (YYYY-MM-DD.jsonl)."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @staticmethod
    def today_str() -> str:
        return datetime.now().strftime("%Y-%m-%d")

    @staticmethod
    def validate_date(date_str: str) -> str:
        d = str(date_str or "").strip()
        if not _DATE_RE.match(d):
            raise ValueError(f"Invalid date format '{date_str}', expected YYYY-MM-DD")
        return d

    @classmethod
    def _sanitize_item(cls, item: Dict[str, Any], date_str: str) -> Dict[str, Any]:
        clean: Dict[str, Any] = {}
        for k, v in item.items():
            if k in _HEAVY_KEYS:
                if v:
                    clean["has_media"] = True
                continue
            clean[k] = v
        clean["date"] = date_str
        clean.setdefault("timestamp_s", round(time.time(), 3))
        return clean

    def _file_for_date(self, date_str: str) -> Path:
        return self.base_dir / f"{self.validate_date(date_str)}.jsonl"

    def append(self, item: Dict[str, Any], date_str: Optional[str] = None) -> Dict[str, Any]:
        target_date = self.validate_date(date_str) if date_str else self.today_str()
        clean = self._sanitize_item(item, target_date)
        path = self._file_for_date(target_date)
        line = json.dumps(clean, ensure_ascii=False)
        with self._lock:
            self.base_dir.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
        return clean

    def load_items(self, date_str: str, since_seq: int = 0, limit: int = 500) -> List[Dict[str, Any]]:
        path = self._file_for_date(date_str)
        if not path.exists():
            return []
        items: List[Dict[str, Any]] = []
        with self._lock:
            with path.open("r", encoding="utf-8") as f:
                for idx, raw_line in enumerate(f, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    obj.setdefault("seq", idx)
                    if int(obj.get("seq", idx)) > since_seq:
                        items.append(obj)
        if limit > 0 and len(items) > limit:
            items = items[-limit:]
        return items

    def load_today(self, max_items: int = 300) -> tuple[List[Dict[str, Any]], int]:
        items = self.load_items(self.today_str(), since_seq=0, limit=max_items)
        max_seq = 0
        for idx, it in enumerate(items, start=1):
            seq_val = int(it.get("seq") or idx)
            it["seq"] = seq_val
            if seq_val > max_seq:
                max_seq = seq_val
        return items, max_seq

    def list_dates(self) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        with self._lock:
            files = sorted(self.base_dir.glob("*.jsonl"), key=lambda p: p.stem, reverse=True)
            for path in files:
                date_str = path.stem
                if not _DATE_RE.match(date_str):
                    continue
                count = 0
                last_ts = 0.0
                preview = ""
                try:
                    with path.open("r", encoding="utf-8") as f:
                        for raw_line in f:
                            line = raw_line.strip()
                            if not line:
                                continue
                            count += 1
                            try:
                                obj = json.loads(line)
                                ts_val = float(obj.get("timestamp_s") or 0.0)
                                if ts_val > last_ts:
                                    last_ts = ts_val
                                txt = str(obj.get("text") or "").strip()
                                if txt:
                                    preview = txt[:60]
                            except Exception:
                                continue
                except Exception:
                    continue
                if count == 0:
                    continue
                results.append(
                    {
                        "date": date_str,
                        "count": count,
                        "last_timestamp_s": last_ts,
                        "preview": preview,
                        "is_today": date_str == self.today_str(),
                    }
                )
        return results

    def delete_date(self, date_str: str) -> bool:
        path = self._file_for_date(date_str)
        with self._lock:
            if not path.exists():
                return False
            path.unlink()
            return True

    def delete_all(self) -> int:
        deleted = 0
        with self._lock:
            for path in self.base_dir.glob("*.jsonl"):
                if _DATE_RE.match(path.stem):
                    path.unlink()
                    deleted += 1
        return deleted
