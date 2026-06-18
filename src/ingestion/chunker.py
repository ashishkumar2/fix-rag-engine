"""FIX-Protocol-aware text chunker.

Three chunking strategies run in order of precedence:

1. Tag/field chunks — detected by "Tag NNN" or "NNN (<name>)" patterns.
   Each tag definition becomes one self-contained chunk.

2. Message chunks — detected by FIX message-type headers (e.g. "NewOrderSingle (D)").
   All content until the next message header is one chunk.

3. Section chunks — narrative text split at CHUNK_SIZE chars with OVERLAP overlap,
   respecting sentence / paragraph boundaries where possible.

Every chunk carries metadata: version, message_type, tag_number, section, source_file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


CHUNK_SIZE = 800
OVERLAP = 200

_TAG_PATTERN = re.compile(
    r"(?:Tag\s+(\d+)\s*\(([^)]+)\)|^(\d{1,4})\s+\(([^)]+)\))",
    re.MULTILINE,
)
_MSG_PATTERN = re.compile(
    r"^([A-Za-z][A-Za-z0-9]+(?:\s+[A-Za-z][A-Za-z0-9]+)*)\s+\(([A-Z0-9]{1,3})\)\s*[:\-]?\s*$",
    re.MULTILINE,
)
_FIX_VERSION = re.compile(r"FIX\s*(\d+\.\d+(?:\s*SP\d+)?)", re.IGNORECASE)


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)


def _detect_version(text: str) -> str:
    m = _FIX_VERSION.search(text)
    return f"FIX {m.group(1)}" if m else "unknown"


def _split_section(text: str, source_file: str, version: str, section: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            # prefer to break at newline or sentence boundary
            boundary = text.rfind("\n", start, end)
            if boundary == -1:
                boundary = text.rfind(". ", start, end)
            if boundary != -1:
                end = boundary + 1
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(Chunk(
                text=chunk_text,
                metadata={
                    "chunk_type": "section",
                    "source_file": source_file,
                    "version": version,
                    "section": section,
                },
            ))
        start = end - OVERLAP if end - OVERLAP > start else end
    return chunks


def chunk_text(raw: str, source_file: str) -> list[Chunk]:
    """Chunk a raw text block using FIX-aware heuristics."""
    chunks: list[Chunk] = []
    version = _detect_version(raw)

    # --- Strategy 1: Tag/field definitions ---
    lines = raw.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m_tag = _TAG_PATTERN.search(line)
        if m_tag:
            tag_num = m_tag.group(1) or m_tag.group(3)
            tag_name = m_tag.group(2) or m_tag.group(4)
            # collect continuation lines (indented or non-blank)
            block_lines = [line]
            j = i + 1
            while j < len(lines) and (lines[j].startswith(" ") or lines[j].startswith("\t") or
                                       (lines[j].strip() and not _TAG_PATTERN.search(lines[j]) and
                                        not _MSG_PATTERN.search(lines[j]))):
                block_lines.append(lines[j])
                j += 1
            chunk_text_val = "\n".join(block_lines).strip()
            chunks.append(Chunk(
                text=chunk_text_val,
                metadata={
                    "chunk_type": "tag",
                    "tag_number": tag_num,
                    "tag_name": tag_name,
                    "source_file": source_file,
                    "version": version,
                },
            ))
            i = j
            continue

        # --- Strategy 2: Message type blocks ---
        m_msg = _MSG_PATTERN.match(line.strip())
        if m_msg:
            msg_name = m_msg.group(1)
            msg_type = m_msg.group(2)
            block_lines = [line]
            j = i + 1
            while j < len(lines) and not _MSG_PATTERN.match(lines[j].strip()):
                block_lines.append(lines[j])
                j += 1
            chunk_text_val = "\n".join(block_lines).strip()
            chunks.append(Chunk(
                text=chunk_text_val,
                metadata={
                    "chunk_type": "message",
                    "message_name": msg_name,
                    "message_type": msg_type,
                    "source_file": source_file,
                    "version": version,
                },
            ))
            i = j
            continue

        i += 1

    # --- Strategy 3: Remaining narrative text ---
    # Collect lines not captured above and split into section chunks
    consumed_line_set: set[int] = set()
    for chunk in chunks:
        for line_content in chunk.text.splitlines():
            for idx, l in enumerate(lines):
                if l == line_content:
                    consumed_line_set.add(idx)

    remaining = "\n".join(l for idx, l in enumerate(lines) if idx not in consumed_line_set).strip()
    if remaining:
        section_header = next(
            (l.strip() for l in lines if l.strip() and not _TAG_PATTERN.search(l) and
             not _MSG_PATTERN.match(l.strip())),
            "General",
        )
        chunks.extend(_split_section(remaining, source_file, version, section_header))

    return chunks
