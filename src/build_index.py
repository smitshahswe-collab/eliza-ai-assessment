from __future__ import annotations

import argparse
import json
import os
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from src.chunking import chunk_text, normalize_text, strip_filing_header


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a local embedding index over the SEC corpus.")
    parser.add_argument("--corpus-path", required=True, help="Path to edgar_corpus.zip or extracted corpus directory")
    parser.add_argument("--output-dir", default="artifacts/index", help="Where to write the built index")
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size")
    parser.add_argument("--max-chunk-tokens", type=int, default=900, help="Chunk size")
    parser.add_argument("--overlap-tokens", type=int, default=120, help="Chunk overlap")
    return parser.parse_args()


def ensure_corpus_dir(corpus_path: Path, output_dir: Path) -> Path:
    if corpus_path.is_dir():
        return corpus_path
    if corpus_path.suffix.lower() == ".zip":
        extract_dir = output_dir / "_extracted_corpus"
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(corpus_path) as zf:
            zf.extractall(extract_dir)
        return extract_dir
    raise ValueError(f"Unsupported corpus path: {corpus_path}")


def parse_filename(file_name: str) -> dict:
    stem = Path(file_name).stem
    parts = stem.split("_")
    ticker = parts[0] if parts else None
    form_type = parts[1] if len(parts) > 1 else None
    filing_date = None

    for part in reversed(parts):
        if len(part) == 10 and part[4] == "-" and part[7] == "-":
            filing_date = part
            break

    return {
        "ticker": ticker,
        "form_type": form_type,
        "filing_date": filing_date,
        "source_file": file_name,
    }


def load_manifest(corpus_dir: Path) -> dict:
    manifest_path = corpus_dir / "manifest.json"
    with manifest_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def iter_filing_paths(corpus_dir: Path) -> Iterable[Path]:
    for path in sorted(corpus_dir.glob("*.txt")):
        yield path


def build_chunks(corpus_dir: Path, max_chunk_tokens: int, overlap_tokens: int) -> list[dict]:
    records: list[dict] = []

    for filing_path in tqdm(list(iter_filing_paths(corpus_dir)), desc="Chunking filings"):
        raw_text = filing_path.read_text(encoding="utf-8", errors="ignore")
        header_meta, body = strip_filing_header(raw_text)
        body = normalize_text(body)

        file_meta = parse_filename(filing_path.name)
        base_meta = {**file_meta, **header_meta}

        for chunk in chunk_text(body, max_tokens=max_chunk_tokens, overlap_tokens=overlap_tokens):
            records.append(
                {
                    "id": f"{filing_path.stem}::chunk_{chunk.chunk_index}",
                    "text": chunk.text,
                    "chunk_index": chunk.chunk_index,
                    "section_hint": chunk.section_hint,
                    **base_meta,
                }
            )
    return records


def embed_texts(texts: list[str], model_name: str, batch_size: int) -> np.ndarray:
    model = SentenceTransformer(model_name)

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return np.array(embeddings, dtype=np.float32)


def main() -> None:
    load_dotenv()
    args = parse_args()
    corpus_path = Path(args.corpus_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    corpus_dir = ensure_corpus_dir(corpus_path, output_dir)
    manifest = load_manifest(corpus_dir)

    records = build_chunks(
        corpus_dir=corpus_dir,
        max_chunk_tokens=args.max_chunk_tokens,
        overlap_tokens=args.overlap_tokens,
    )
    if not records:
        raise RuntimeError("No chunks were created. Check corpus path and input files.")

    embedding_model = os.environ.get("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    embeddings = embed_texts(
        [r["text"] for r in records],
        embedding_model,
        args.batch_size,
    )

    chunks_path = output_dir / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    np.save(output_dir / "embeddings.npy", embeddings)

    index_meta = {
        "embedding_model": embedding_model,
        "num_chunks": len(records),
        "corpus_path": str(corpus_path),
        "file_count_manifest": manifest.get("file_count"),
        "max_chunk_tokens": args.max_chunk_tokens,
        "overlap_tokens": args.overlap_tokens,
    }
    with (output_dir / "index_meta.json").open("w", encoding="utf-8") as f:
        json.dump(index_meta, f, indent=2)

    print(f"Built index with {len(records)} chunks -> {output_dir}")


if __name__ == "__main__":
    main()