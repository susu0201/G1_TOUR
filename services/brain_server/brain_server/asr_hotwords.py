"""Bounded contextual ASR vocabulary derived from the active, locally shared scene."""
from __future__ import annotations

import re
from pathlib import Path
from typing import List

import yaml

CONTROL_HOTWORDS = (
    "灵犀 智元 握手 敬礼 鞠躬 鞠个躬 挥手 比心 点赞 鼓掌 作揖 往前走 后退 左转 右转 停下 "
    "待机 待机位 大厅待机位 迎宾位 回待机位 返回待机位 导览 讲解 讲解一下 介绍 前往 找到 返回 "
    "继续 暂停 恢复 恢复导航 继续导航 绕开 带我去 带我们去 "
    "两步 一米 两米 三米 四米 五米 半米 三十度 四十五度 九十度 一百八十度"
)
# Wake word + critical control terms that MUST ALWAYS stay pinned at the front of Paraformer hotwords
_WAKE_AND_CORE_HOTWORDS = (
    "小宇",
    "停下",
    "暂停",
    "继续",
    "返回待机位",
    "宇树G1",
)
# Compact high-signal control core sent to SeACo-Paraformer so filler words never crowd out scene entities
_PRIORITY_HOTWORDS = (
    "灵犀",
    "智元",
    "待机位",
    "大厅待机位",
    "迎宾位",
    "恢复导航",
    "继续导航",
    "比心",
    "点赞",
    "握手",
    "敬礼",
    "鞠躬",
    "绕开",
)
_ENTITY_SUBTOKENS = (
    "宇树",
    "宇树G1",
    "人形机器人",
    "机器狗",
    "机械臂",
    "灵巧手",
    "小车",
    "无人机",
    "高斯",
)
_TOKEN = re.compile(r"[\w\u3400-\u9fff-]{2,24}")
_SCENE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


def _read_yaml(path: Path) -> dict:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError):
        return {}
    return value if isinstance(value, dict) else {}


def _expand_entity_tokens(phrase: str) -> List[str]:
    """Extract focused sub-tokens (e.g. '宇树', '机器狗') from composite scene POI names."""
    clean = str(phrase or "").strip()
    if not clean:
        return []
    out: List[str] = []
    for tok in clean.split():
        if tok:
            out.append(tok)
        low = tok.lower()
        for sub in _ENTITY_SUBTOKENS:
            if sub.lower() in low and sub not in out:
                out.append(sub)
    return out


class SceneHotwords:
    def __init__(self, config_dir: Path) -> None:
        self.config_dir = config_dir
        self._cache_key: tuple | None = None
        self._scene_primary_terms: tuple[str, ...] = ()
        self._scene_alias_terms: tuple[str, ...] = ()

    def get(self, extra: str = "") -> str:
        sid = str(_read_yaml(self.config_dir / "active_scene.yaml").get("active_scene_id", "floor_18f")).lower()
        if not _SCENE_ID.fullmatch(sid):
            sid = "floor_18f"
        scene_file = self.config_dir / "scenes" / sid / "scene.yaml"
        if not scene_file.is_file():
            scene_file = self.config_dir / "scenes" / "floor_18f" / "scene.yaml"
        if not scene_file.is_file():
            scene_file = self.config_dir / "floor_scene_graph.yaml"
        try:
            st = scene_file.stat()
            key = (scene_file, st.st_ino, st.st_mtime_ns, st.st_size)
        except OSError:
            key = (scene_file,)
        if key != self._cache_key:
            raw = _read_yaml(scene_file)
            primary_terms: List[str] = []
            alias_terms: List[str] = []
            for group in ("rooms", "devices"):
                entries = raw.get(group)
                if not isinstance(entries, dict):
                    continue
                for ident, entry in entries.items():
                    if group == "rooms" and str(ident).isdigit():
                        primary_terms.append(str(ident))
                    if not isinstance(entry, dict):
                        continue
                    name = str(entry.get("name") or "").strip()
                    if name and name not in ("待录入资料", "未命名"):
                        primary_terms.extend(_expand_entity_tokens(name))
                    aliases = entry.get("aliases")
                    if isinstance(aliases, list):
                        for alias in aliases:
                            if isinstance(alias, str):
                                alias_terms.extend(_expand_entity_tokens(alias))
            self._scene_primary_terms = tuple(primary_terms)
            self._scene_alias_terms = tuple(alias_terms)
            self._cache_key = key
        # Strict priority tiers (cap <= 48):
        #   1) Wake word & emergency control ("小宇", "停下", "暂停", "继续") — NEVER crowded out!
        #   2) Canonical room/POI names from scene.yaml (primary_terms)
        #   3) Caller extra hotwords + scene aliases + priority control fill
        candidates = [*_WAKE_AND_CORE_HOTWORDS, *self._scene_primary_terms, *extra.split(), *self._scene_alias_terms, *_PRIORITY_HOTWORDS]
        # Pass words, never FunASR's URL/.txt inputs. Bound encoder work for large scenes.
        words = dict.fromkeys(term for term in candidates if _TOKEN.fullmatch(term))
        return " ".join(list(words)[:48])
