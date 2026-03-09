from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from src.answer import answer_question


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask a business question over the SEC filing index.")
    parser.add_argument("--question", required=True, help="Natural-language business question")
    parser.add_argument("--index-dir", default="artifacts/index", help="Directory containing built index artifacts")
    parser.add_argument("--top-k", type=int, default=10, help="Number of chunks to pass into the final prompt")
    return parser.parse_args()


if __name__ == "__main__":
    load_dotenv()
    args = parse_args()
    result = answer_question(
        question=args.question,
        index_dir=Path(args.index_dir),
        top_k=args.top_k,
    )
    print("\n=== FINAL ANSWER ===\n")
    print(result)
