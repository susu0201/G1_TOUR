#!/usr/bin/env python3
"""Knowledge base ingestion script for agibot_x2_tour_guide.

Scans data/knowledge_base/raw/ for .md/.txt/.json (and optional .docx/.pdf/.pptx),
parses room/POI/audience metadata tags, chunks cleanly, and writes:
  - data/knowledge_base/parsed/chunks.jsonl
  - data/knowledge_base/parsed/index_meta.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_RAW_DIR = Path(__file__).resolve().parent / "raw"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "parsed"

TAG_PATTERN = re.compile(r"\[(room|poi|level):([^\]]+)\]")
HEADING_PATTERN = re.compile(r"^(#{1,4})\s+(.*)$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _extract_docx_stdlib(path: Path) -> str:
    """Pure-stdlib OOXML .docx paragraph extractor (zero python-docx dependency)."""
    with zipfile.ZipFile(str(path), "r") as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError(f"Invalid .docx archive (missing word/document.xml): {path.name}")
        root = ET.fromstring(zf.read("word/document.xml"))
    paras: List[str] = []
    for elem in root.iter():
        if elem.tag.endswith("}p"):
            runs = [node.text for node in elem.iter() if node.tag.endswith("}t") and node.text]
            line = "".join(runs).strip()
            if line:
                paras.append(line)
    return "\n\n".join(paras)


def _extract_pptx_stdlib(path: Path) -> str:
    """Pure-stdlib OOXML .pptx slide extractor (zero python-pptx dependency)."""
    with zipfile.ZipFile(str(path), "r") as zf:
        slide_names = [
            n
            for n in zf.namelist()
            if re.match(r"^ppt/slides/slide\d+\.xml$", n)
        ]
        slide_names.sort(key=lambda s: int(re.search(r"slide(\d+)\.xml$", s).group(1)))
        if not slide_names:
            raise ValueError(f"Invalid .pptx archive (no slide XMLs): {path.name}")
        sections: List[str] = []
        for idx, sname in enumerate(slide_names, start=1):
            root = ET.fromstring(zf.read(sname))
            texts: List[str] = []
            for p_elem in root.iter():
                if p_elem.tag.endswith("}p"):
                    runs = [node.text for node in p_elem.iter() if node.tag.endswith("}t") and node.text]
                    line = "".join(runs).strip()
                    if line:
                        texts.append(line)
            if texts:
                sections.append(f"## Slide {idx}\n" + "\n".join(texts))
    return "\n\n".join(sections)


def extract_text_from_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt", ".yaml", ".yml"}:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        return json.dumps(obj, ensure_ascii=False, indent=2)
    if suffix == ".docx":
        try:
            import docx  # type: ignore

            doc = docx.Document(str(path))
            return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except ImportError:
            return _extract_docx_stdlib(path)
    if suffix == ".pdf":
        for mod_name in ("pypdf", "PyPDF2"):
            try:
                mod = __import__(mod_name)
                reader = mod.PdfReader(str(path))
                return "\n\n".join((page.extract_text() or "").strip() for page in reader.pages)
            except ImportError:
                continue
        pdftotext_bin = shutil.which("pdftotext")
        if pdftotext_bin:
            proc = subprocess.run([pdftotext_bin, str(path), "-"], capture_output=True, text=True, timeout=20, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        raise RuntimeError("PDF 解析需要 pypdf 或 pdftotext，请先转换为 Markdown/DOCX 上传")
    if suffix == ".pptx":
        try:
            import pptx  # type: ignore

            prs = pptx.Presentation(str(path))
            lines: List[str] = []
            for idx, slide in enumerate(prs.slides, start=1):
                slide_texts = [
                    shape.text.strip()
                    for shape in slide.shapes
                    if getattr(shape, "has_text_frame", False) and shape.text.strip()
                ]
                if slide_texts:
                    lines.append(f"## Slide {idx}\n" + "\n".join(slide_texts))
            return "\n\n".join(lines)
        except ImportError:
            return _extract_pptx_stdlib(path)
    raise ValueError(f"Unsupported knowledge file format: {path.suffix}")


def split_sections(text: str, source_file: str) -> List[Dict[str, Any]]:
    sections: List[Dict[str, Any]] = []
    current_title = source_file
    current_meta: Dict[str, str] = {"room_id": "", "poi_id": "", "audience_level": "standard"}
    buf: List[str] = []

    def flush() -> None:
        content = "\n".join(buf).strip()
        if not content:
            return
        sections.append(
            {
                "title": current_title,
                "content": content,
                "room_id": current_meta["room_id"],
                "poi_id": current_meta["poi_id"],
                "audience_level": current_meta["audience_level"],
            }
        )

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        m = HEADING_PATTERN.match(line)
        if m:
            flush()
            buf = []
            level_hashes = m.group(1)
            heading_text = m.group(2).strip()
            tags = {k: v.strip() for k, v in TAG_PATTERN.findall(heading_text)}
            clean_title = TAG_PATTERN.sub("", heading_text).strip()
            current_title = clean_title or source_file
            inherit_parent = len(level_hashes) >= 3
            current_meta = {
                "room_id": tags.get("room", current_meta["room_id"] if inherit_parent else ""),
                "poi_id": tags.get("poi", current_meta["poi_id"] if inherit_parent else ""),
                "audience_level": tags.get("level", current_meta["audience_level"] if inherit_parent else "standard"),
            }
        else:
            if line.startswith(">"):
                line = line.lstrip("> ").strip()
                if not line:
                    continue
            buf.append(line)

    flush()
    return sections


def chunk_text(text: str, max_chars: int = 420, overlap: int = 60) -> List[str]:
    text = text.strip()
    max_chars = max(1, int(max_chars))
    overlap = max(0, min(int(overlap), max_chars - 1))
    if len(text) <= max_chars:
        return [text] if text else []
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def ingest_directory(
    raw_dir: Path = DEFAULT_RAW_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    max_chars: int = 420,
    overlap: int = 60,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    supported = {".md", ".txt", ".json", ".docx", ".pdf", ".pptx"}
    files = sorted(p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in supported)

    all_chunks: List[Dict[str, Any]] = []
    file_hashes: Dict[str, str] = {}
    warnings: List[str] = []

    for path in files:
        file_hashes[path.name] = sha256_file(path)
        try:
            text = extract_text_from_file(path)
        except Exception as exc:
            warnings.append(f"{path.name}: {exc}")
            continue
        sections = split_sections(text, path.name)
        for sec_idx, sec in enumerate(sections):
            for chunk_idx, body in enumerate(chunk_text(sec["content"], max_chars=max_chars, overlap=overlap)):
                chunk_id = f"{path.stem}_s{sec_idx}_c{chunk_idx}"
                all_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "source_file": path.name,
                        "title": sec["title"],
                        "room_id": sec["room_id"],
                        "poi_id": sec["poi_id"],
                        "audience_level": sec["audience_level"],
                        "text": f"{sec['title']}\n{body}",
                    }
                )

    import os
    import tempfile

    chunks_path = out_dir / "chunks.jsonl"
    fd, tmp_name = tempfile.mkstemp(prefix=".chunks_", suffix=".tmp", dir=str(out_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for item in all_chunks:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, chunks_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    meta = {
        "generated_at_epoch": round(time.time(), 3),
        "raw_dir": str(raw_dir),
        "chunk_count": len(all_chunks),
        "files": file_hashes,
        "warnings": warnings,
    }
    meta_path = out_dir / "index_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest raw lab docs into chunks.jsonl for grounded RAG")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-chars", type=int, default=420)
    parser.add_argument("--overlap", type=int, default=60)
    args = parser.parse_args()

    meta = ingest_directory(args.raw_dir, args.out_dir, args.max_chars, args.overlap)
    print(f"Ingested {meta['chunk_count']} chunks from {len(meta['files'])} files -> {args.out_dir / 'chunks.jsonl'}")
    if meta["warnings"]:
        for w in meta["warnings"]:
            print(f"WARNING: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
