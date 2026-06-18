"""Unit tests for FIX-aware chunker."""

import pytest
from src.ingestion.chunker import chunk_text, Chunk


SAMPLE_TAGS = """\
FIX 4.2 Specification

Tag 49 (SenderCompID) [STRING] — Assigned value used to identify firm sending message.
  This is a required header field.

Tag 56 (TargetCompID) [STRING] — Assigned value used to identify firm targeted to receive message.
  Required in all messages.

Tag 34 (MsgSeqNum) [SEQNUM] — Integer message sequence number.
"""

SAMPLE_MESSAGE = """\
FIX 4.2

NewOrderSingle (D):
Purpose: Submitted by the buy-side to submit a new order.
Required fields:
- 11 (ClOrdID) [STRING] — Unique identifier for order.
- 55 (Symbol) [STRING] — Ticker symbol.
- 54 (Side) [CHAR] — Side of the order.
"""

SAMPLE_NARRATIVE = """\
FIX 4.2 Session Protocol

The FIX session protocol defines rules for establishing, maintaining, and terminating
a FIX communication session between two counterparties. Sessions are identified by the
combination of BeginString, SenderCompID, and TargetCompID.

Session establishment begins when the Initiator opens a TCP connection. The Initiator
sends a Logon message, which the Acceptor validates before responding.
"""


class TestTagChunking:
    def test_tag_chunks_created(self):
        chunks = chunk_text(SAMPLE_TAGS, source_file="test.txt")
        tag_chunks = [c for c in chunks if c.metadata.get("chunk_type") == "tag"]
        assert len(tag_chunks) >= 3

    def test_tag_number_captured(self):
        chunks = chunk_text(SAMPLE_TAGS, source_file="test.txt")
        tag_nums = {c.metadata.get("tag_number") for c in chunks if c.metadata.get("chunk_type") == "tag"}
        assert "49" in tag_nums
        assert "56" in tag_nums
        assert "34" in tag_nums

    def test_tag_name_captured(self):
        chunks = chunk_text(SAMPLE_TAGS, source_file="test.txt")
        tag_chunks = {c.metadata.get("tag_number"): c for c in chunks if c.metadata.get("chunk_type") == "tag"}
        assert tag_chunks["49"].metadata.get("tag_name") == "SenderCompID"

    def test_tag_text_contains_definition(self):
        chunks = chunk_text(SAMPLE_TAGS, source_file="test.txt")
        tag_49 = next(c for c in chunks if c.metadata.get("tag_number") == "49")
        assert "SenderCompID" in tag_49.text

    def test_source_file_in_metadata(self):
        chunks = chunk_text(SAMPLE_TAGS, source_file="spec.txt")
        assert all(c.metadata.get("source_file") == "spec.txt" for c in chunks)

    def test_version_detected(self):
        chunks = chunk_text(SAMPLE_TAGS, source_file="test.txt")
        versions = {c.metadata.get("version") for c in chunks}
        assert any("4.2" in (v or "") for v in versions)


class TestMessageChunking:
    def test_message_chunk_created(self):
        chunks = chunk_text(SAMPLE_MESSAGE, source_file="test.txt")
        msg_chunks = [c for c in chunks if c.metadata.get("chunk_type") == "message"]
        assert len(msg_chunks) >= 1

    def test_message_type_captured(self):
        chunks = chunk_text(SAMPLE_MESSAGE, source_file="test.txt")
        msg_chunks = [c for c in chunks if c.metadata.get("chunk_type") == "message"]
        types = {c.metadata.get("message_type") for c in msg_chunks}
        assert "D" in types

    def test_message_name_captured(self):
        chunks = chunk_text(SAMPLE_MESSAGE, source_file="test.txt")
        msg_chunks = [c for c in chunks if c.metadata.get("chunk_type") == "message"]
        names = {c.metadata.get("message_name") for c in msg_chunks}
        assert "NewOrderSingle" in names


class TestSectionChunking:
    def test_section_chunks_created(self):
        chunks = chunk_text(SAMPLE_NARRATIVE, source_file="test.txt")
        assert len(chunks) >= 1

    def test_chunk_not_empty(self):
        chunks = chunk_text(SAMPLE_NARRATIVE, source_file="test.txt")
        assert all(c.text.strip() for c in chunks)

    def test_chunk_size_within_limit(self):
        from src.ingestion.chunker import CHUNK_SIZE
        chunks = chunk_text(SAMPLE_NARRATIVE, source_file="test.txt")
        for chunk in chunks:
            assert len(chunk.text) <= CHUNK_SIZE + 50  # allow small overshoot at boundaries


class TestChunkDataclass:
    def test_chunk_has_text_and_metadata(self):
        chunks = chunk_text(SAMPLE_TAGS, source_file="test.txt")
        for chunk in chunks:
            assert isinstance(chunk, Chunk)
            assert isinstance(chunk.text, str)
            assert isinstance(chunk.metadata, dict)
