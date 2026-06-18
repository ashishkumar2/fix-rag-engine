"""Document loaders for FIX Protocol specification files.

Supports plain text (.txt), PDF (.pdf via PyMuPDF), and XML (.xml via ElementTree).
Each loader returns a list of raw text strings, one per logical document section.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Generator


def load_txt(path: Path) -> list[str]:
    return [path.read_text(encoding="utf-8")]


def load_pdf(path: Path) -> list[str]:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ImportError("PyMuPDF required for PDF loading: pip install pymupdf") from exc

    doc = fitz.open(str(path))
    pages = [page.get_text() for page in doc]
    doc.close()
    return pages


def load_xml(path: Path) -> list[str]:
    """Convert FIX Repository XML into human-readable text blocks, one per element."""
    tree = ET.parse(str(path))
    root = tree.getroot()
    blocks: list[str] = []

    for child in root:
        tag = child.tag.split("}")[-1]  # strip namespace
        attrs = " | ".join(f"{k}={v}" for k, v in child.attrib.items())
        text = (child.text or "").strip()
        block = f"[{tag}] {attrs}"
        if text:
            block += f"\n{text}"
        blocks.append(block)

    return blocks


def load_file(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix == ".xml":
        return load_xml(path)
    return load_txt(path)


def load_directory(directory: Path) -> Generator[tuple[Path, list[str]], None, None]:
    """Yield (path, text_blocks) for every supported file in directory (recursive)."""
    supported = {".txt", ".pdf", ".xml"}
    for p in sorted(directory.rglob("*")):
        if p.is_file() and p.suffix.lower() in supported:
            yield p, load_file(p)
