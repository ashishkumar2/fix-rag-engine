#!/usr/bin/env python3
"""Interactive CLI query interface.

Usage:
    python scripts/query.py "What is tag 49?"
    python scripts/query.py               # enters REPL mode
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from src.rag.chain import FIXRagChain


def print_result(result) -> None:
    print("\n" + "=" * 60)
    print("ANSWER:")
    print(result.answer)
    print("\nSOURCES:")
    for i, src in enumerate(result.sources, 1):
        meta = src["metadata"]
        chunk_type = meta.get("chunk_type", "section")
        version = meta.get("version", "")
        label = ""
        if chunk_type == "tag":
            label = f"Tag {meta.get('tag_number')} ({meta.get('tag_name')})"
        elif chunk_type == "message":
            label = f"{meta.get('message_name')} (MsgType={meta.get('message_type')})"
        else:
            label = meta.get("section", "General")
        print(f"  [{i}] {label} — {version} | score={src['score']:.3f}")
    print("=" * 60 + "\n")


def main() -> None:
    print("Loading FIX RAG engine…")
    try:
        chain = FIXRagChain()
    except FileNotFoundError as exc:
        print(f"Error: {exc}\nRun: python scripts/ingest.py", file=sys.stderr)
        sys.exit(1)

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        result = chain.query(question)
        print_result(result)
        return

    print("FIX Protocol RAG — type 'quit' to exit, 'reset' to clear history.\n")
    while True:
        try:
            question = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            break
        if question.lower() == "reset":
            chain.reset_history()
            print("Conversation history cleared.")
            continue

        result = chain.query(question)
        print_result(result)


if __name__ == "__main__":
    main()
