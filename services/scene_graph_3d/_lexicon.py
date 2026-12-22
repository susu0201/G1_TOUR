"""Shared object lexicon, canonicalization, and 2D polygon helpers for 3D scene graph."""

from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple


def _find_lexicon_path() -> Optional[Path]:
    env_root = (
        os.environ.get("AGIBOT_PROJECT_ROOT", "")
        or os.environ.get("AGIBOT_TOUR_GUIDE_ROOT", "")
    ).strip()
    candidates: List[Path] = []
    if env_root:
        candidates.append(Path(env_root) / "config" / "object_lexicon.json")
    for parent in Path(__file__).resolve().parents:
        candidates.append(parent / "config" / "object_lexicon.json")
    candidates.append(Path.cwd() / "config" / "object_lexicon.json")
    for path in candidates:
        if path.is_file():
            return path
    return None


@lru_cache(maxsize=1)
def load_object_lexicon() -> Dict[str, Any]:
    """Load config/object_lexicon.json once if present."""
    path = _find_lexicon_path()
    if path is None:
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


@lru_cache(maxsize=1)
def _build_synonym_tables() -> Tuple[Dict[str, str], Dict[str, Set[str]], Tuple[Tuple[str, Tuple[str, ...]], ...], Tuple[str, ...]]:
    lex = load_object_lexicon()
    term_to_canon: Dict[str, str] = {}
    canon_to_terms: Dict[str, Set[str]] = {}

    for group in lex.get("canonical_synonym_groups") or []:
        if not isinstance(group, list) or len(group) < 2:
            continue
        canon = str(group[0]).strip().lower()
        variants = group[1] if isinstance(group[1], list) else []
        bucket = canon_to_terms.setdefault(canon, {canon})
        term_to_canon.setdefault(canon, canon)
        for v in variants:
            clean = re.sub(r"\s+", " ", str(v or "")).strip().lower()
            if clean:
                bucket.add(clean)
                term_to_canon.setdefault(clean, canon)

    for cn_key, en_list in (lex.get("cn_to_en_object_prompts") or {}).items():
        cn_clean = re.sub(r"\s+", " ", str(cn_key or "")).strip().lower()
        if not cn_clean or not isinstance(en_list, list):
            continue
        matched_canon = term_to_canon.get(cn_clean, "")
        if not matched_canon:
            for en_item in en_list:
                en_clean = re.sub(r"\s+", " ", str(en_item or "")).strip().lower()
                if en_clean in term_to_canon:
                    matched_canon = term_to_canon[en_clean]
                    break
        if not matched_canon and en_list:
            matched_canon = re.sub(r"\s+", " ", str(en_list[0] or "")).strip().lower() or cn_clean
        if matched_canon:
            bucket = canon_to_terms.setdefault(matched_canon, {matched_canon})
            bucket.add(cn_clean)
            term_to_canon.setdefault(cn_clean, matched_canon)
            for en_item in en_list:
                en_clean = re.sub(r"\s+", " ", str(en_item or "")).strip().lower()
                if en_clean:
                    bucket.add(en_clean)
                    term_to_canon.setdefault(en_clean, matched_canon)

    color_pairs: List[Tuple[str, Tuple[str, ...]]] = []
    for pair in lex.get("color_pairs") or []:
        if not isinstance(pair, list) or len(pair) < 3:
            continue
        canon_color = str(pair[0]).strip().lower()
        terms = tuple(sorted({str(t).strip().lower() for t in pair[2] if str(t).strip()}, key=len, reverse=True))
        if canon_color and terms:
            color_pairs.append((canon_color, terms))

    non_color = tuple(str(x).strip().lower() for x in (lex.get("non_color_compounds") or []) if str(x).strip())
    return term_to_canon, canon_to_terms, tuple(color_pairs), non_color


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def extract_color_tag(text: str) -> str:
    """Return canonical color tag (e.g., 'red', 'blue') if present, masking non-color compounds."""
    norm = normalize_text(text)
    if not norm:
        return ""
    _, _, color_pairs, non_color = _build_synonym_tables()
    masked = norm
    for comp in non_color:
        if comp in masked:
            masked = masked.replace(comp, " " * len(comp))
    for canon_color, terms in color_pairs:
        for term in terms:
            if len(term) == 1 and term.isascii():
                continue
            if term.isascii():
                if re.search(rf"\b{re.escape(term)}\b", masked):
                    return canon_color
            else:
                if len(term) == 1:
                    idx = masked.find(term)
                    if idx >= 0 and idx + 1 < len(masked) and not masked[idx + 1].isspace():
                        return canon_color
                elif term in masked:
                    return canon_color
    return ""


def canonicalize_label(label: str) -> str:
    """Map an English/Chinese object label to its canonical group name when known."""
    norm = normalize_text(label)
    if not norm:
        return ""
    term_to_canon, _, _, _ = _build_synonym_tables()
    if norm in term_to_canon:
        return term_to_canon[norm]
    # Check longest matching term inside phrase (e.g. 'red fire extinguisher' -> 'fire extinguisher')
    for term in sorted(term_to_canon.keys(), key=len, reverse=True):
        if len(term) < 2:
            continue
        if term.isascii():
            if re.search(rf"\b{re.escape(term)}\b", norm):
                return term_to_canon[term]
        elif term in norm:
            return term_to_canon[term]
    return norm


def expand_label_terms(label: str, aliases: Optional[List[str]] = None) -> Set[str]:
    """Return normalized label, aliases, canonical term, and synonym-group terms."""
    term_to_canon, canon_to_terms, _, _ = _build_synonym_tables()
    terms: Set[str] = set()
    raw_items = [label] + list(aliases or [])
    for item in raw_items:
        norm = normalize_text(item)
        if not norm:
            continue
        terms.add(norm)
        canon = canonicalize_label(norm)
        if canon:
            terms.add(canon)
            terms.update(canon_to_terms.get(canon, set()))
        if norm in term_to_canon:
            c2 = term_to_canon[norm]
            terms.add(c2)
            terms.update(canon_to_terms.get(c2, set()))
    return terms


def label_similarity(
    label_a: str,
    label_b: str,
    aliases_a: Optional[List[str]] = None,
    aliases_b: Optional[List[str]] = None,
) -> float:
    """Compute lexical/synonym similarity in [0.0, 1.0] between two labels + aliases."""
    norm_a = normalize_text(label_a)
    norm_b = normalize_text(label_b)
    if not norm_a or not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0

    color_a = extract_color_tag(norm_a)
    color_b = extract_color_tag(norm_b)
    color_conflict = bool(color_a and color_b and color_a != color_b)

    terms_a = expand_label_terms(norm_a, aliases_a)
    terms_b = expand_label_terms(norm_b, aliases_b)
    canon_a = canonicalize_label(norm_a)
    canon_b = canonicalize_label(norm_b)

    if canon_a and canon_a == canon_b:
        return 0.55 if color_conflict else 0.95
    if terms_a & terms_b:
        return 0.50 if color_conflict else 0.88
    if norm_a in norm_b or norm_b in norm_a:
        return 0.45 if color_conflict else 0.80

    toks_a = {t for t in re.split(r"[\s_\-/·,，]+", norm_a) if len(t) >= 2}
    toks_b = {t for t in re.split(r"[\s_\-/·,，]+", norm_b) if len(t) >= 2}
    if toks_a and toks_b:
        inter = len(toks_a & toks_b)
        if inter > 0:
            jacc = inter / float(len(toks_a | toks_b))
            return max(0.25, min(0.75, jacc * (0.6 if color_conflict else 1.0)))
    return 0.0


def point_in_polygon(px: float, py: float, polygon: List[List[float]]) -> bool:
    """Ray-casting point-in-polygon check for 2D room boundaries."""
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[j][0]), float(polygon[j][1])
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


_FALLBACK_LIVE_YOLO_PROMPTS: Tuple[str, ...] = (
    "person",
    "chair",
    "desk",
    "door",
    "cart",
    "robotic arm",
    "quadruped robot",
    "humanoid robot",
    "monitor",
    "drone",
    "box",
    "obstacle",
)


def get_default_live_yolo_prompts() -> List[str]:
    """Return single-source default live detection prompts from config/object_lexicon.json."""
    lex = load_object_lexicon()
    raw = lex.get("default_live_prompts")
    if isinstance(raw, list):
        clean = [str(p).strip() for p in raw if str(p).strip()]
        if clean:
            return clean
    return list(_FALLBACK_LIVE_YOLO_PROMPTS)


def get_default_yolo_conf_thresh() -> float:
    """Return single-source default confidence threshold from config/object_lexicon.json."""
    lex = load_object_lexicon()
    try:
        val = float(lex.get("default_yolo_conf_thresh", 0.28))
        if 0.05 <= val <= 0.95:
            return val
    except (TypeError, ValueError):
        pass
    return 0.28
