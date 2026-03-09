from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class RetrievedChunk:
    score: float
    record: dict


def load_index(index_dir: Path) -> tuple[list[dict], np.ndarray, dict]:
    chunks_path = index_dir / "chunks.jsonl"
    embeddings_path = index_dir / "embeddings.npy"
    meta_path = index_dir / "index_meta.json"

    if not chunks_path.exists() or not embeddings_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Index artifacts not found in {index_dir}. Expected chunks.jsonl, embeddings.npy, and index_meta.json"
        )

    records = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    embeddings = np.load(embeddings_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return records, embeddings, meta


_embedding_model = None


def get_embedding_model(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(model_name)
    return _embedding_model


def embed_query(question: str, model_name: str) -> np.ndarray:
    model = get_embedding_model(model_name)
    vec = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]
    return np.array(vec, dtype=np.float32)


def extract_entities(question: str) -> set[str]:
    upper_words = re.findall(r"\b[A-Z]{2,5}\b", question)
    title_words = re.findall(r"\b[A-Z][a-zA-Z&.\-]{2,}\b", question)
    return {w.lower() for w in upper_words + title_words}


def rerank_score(question: str, record: dict, sim: float) -> float:
    score = float(sim)
    q = question.lower()
    entities = extract_entities(question)

    ticker = (record.get("ticker") or "").lower()
    company = (record.get("company") or "").lower()
    section_hint = (record.get("section_hint") or "").lower()
    filing_date = record.get("filing_date") or record.get("filing_date_header") or ""

    if ticker and ticker in entities:
        score += 0.08
    if company and any(word in company for word in entities):
        score += 0.08

    if any(k in q for k in ["risk", "risks", "regulatory", "litigation"]):
        if section_hint in {"risk", "regulation"}:
            score += 0.06

    if any(k in q for k in ["revenue", "growth", "outlook", "demand", "guidance"]):
        if section_hint in {"revenue", "outlook", "mda"}:
            score += 0.06

    if any(k in q for k in ["liquidity", "cash", "debt", "capital"]):
        if section_hint == "liquidity":
            score += 0.06

    if any(k in q for k in ["last two years", "changed", "recent", "over time", "latest"]):
        if filing_date:
            try:
                year = int(str(filing_date)[:4])
                score += min(max(year - 2022, 0), 5) * 0.01
            except ValueError:
                pass

    text = (record.get("text") or "").lower()
    keywords = [
        w
        for w in re.findall(r"[a-zA-Z]{4,}", q)
        if w not in {"what", "when", "which", "their", "about", "over", "into"}
    ]
    overlap = sum(1 for w in set(keywords) if w in text)
    score += min(overlap, 8) * 0.005

    return score


def retrieve(
        question: str,
        index_dir: Path,
        top_k: int = 10,
        prefetch_k: int = 40,
        max_per_source: int = 2,
) -> list[RetrievedChunk]:
    records, embeddings, meta = load_index(index_dir)
    model_name = meta.get("embedding_model", os.environ.get("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    query_vec = embed_query(question, model_name)

    sims = embeddings @ query_vec
    top_idx = np.argsort(-sims)[: min(prefetch_k, len(sims))]

    rescored = [
        RetrievedChunk(score=rerank_score(question, records[i], float(sims[i])), record=records[i])
        for i in top_idx
    ]
    rescored.sort(key=lambda x: x.score, reverse=True)

    selected: list[RetrievedChunk] = []
    source_counts: dict[str, int] = {}

    for item in rescored:
        record = item.record
        source_key = record.get("source_file", "unknown")
        count = source_counts.get(source_key, 0)

        if count >= max_per_source:
            continue

        selected.append(item)
        source_counts[source_key] = count + 1

        if len(selected) >= top_k:
            break

    return selected


def render_context(chunks: list[RetrievedChunk]) -> str:
    rendered = []
    for i, item in enumerate(chunks, start=1):
        r = item.record
        label = (
            f"[{i}] {r.get('company') or r.get('ticker') or 'Unknown'} | "
            f"{r.get('ticker', '')} | "
            f"{r.get('form_type', '')} | "
            f"{r.get('filing_date') or r.get('filing_date_header') or 'unknown date'} | "
            f"section={r.get('section_hint') or 'unknown'}"
        )
        rendered.append(label)
        rendered.append(r.get("text", ""))
        rendered.append("")
    return "\n".join(rendered).strip()