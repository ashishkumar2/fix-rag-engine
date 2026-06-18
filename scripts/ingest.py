#!/usr/bin/env python3
"""CLI ingestion script.

Usage:
    python scripts/ingest.py                          # defaults to data/sample/
    python scripts/ingest.py --source data/raw/
    python scripts/ingest.py --source path/to/file.pdf
"""

import argparse
import sys
from pathlib import Path

# allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from src.embeddings.openai_embedder import OpenAIEmbedder
from src.ingestion.chunker import Chunk, chunk_text
from src.ingestion.loaders import load_directory, load_file
from src.vectorstore.faiss_store import FAISSStore


def ingest(source: Path, index_dir: str | None = None) -> int:
    store = FAISSStore(index_dir=index_dir)
    embedder = OpenAIEmbedder()

    all_chunks: list[Chunk] = []

    if source.is_file():
        sources = [(source, load_file(source))]
    else:
        sources = list(load_directory(source))

    if not sources:
        print(f"No supported documents found in {source}", file=sys.stderr)
        return 0

    for path, text_blocks in sources:
        print(f"  Loading {path.name} ({len(text_blocks)} blocks)…")
        for block in text_blocks:
            chunks = chunk_text(block, source_file=str(path))
            all_chunks.extend(chunks)

    if not all_chunks:
        print("No chunks produced — check your source files.", file=sys.stderr)
        return 0

    print(f"\nEmbedding {len(all_chunks)} chunks…")
    texts = [c.text for c in all_chunks]
    embeddings = embedder.embed(texts)

    store.add_chunks(all_chunks, embeddings)
    store.save()

    index_path = store.index_dir / "fix.index"
    print(f"\nIndexed {len(all_chunks)} chunks → {index_path}")
    return len(all_chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest FIX spec documents into FAISS index.")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/sample"),
        help="File or directory to ingest (default: data/sample/)",
    )
    parser.add_argument(
        "--index-dir",
        type=str,
        default=None,
        help="Directory for FAISS index (default: data/index/)",
    )
    args = parser.parse_args()

    if not args.source.exists():
        print(f"Source not found: {args.source}", file=sys.stderr)
        sys.exit(1)

    count = ingest(args.source, index_dir=args.index_dir)
    print(f"\nDone. {count} chunks indexed.")


if __name__ == "__main__":
    main()
