from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List

import tiktoken


SECTION_PATTERNS = [
    re.compile(r"(?im)^item\s+1a\.?\s+risk factors.*$"),
    re.compile(r"(?im)^item\s+7\.?\s+management[’']?s discussion.*$"),
    re.compile(r"(?im)^item\s+2\.?\s+management[’']?s discussion.*$"),
    re.compile(r"(?im)^risk factors$"),
    re.compile(r"(?im)^management[’']?s discussion and analysis.*$"),
    re.compile(r"(?im)^quantitative and qualitative disclosures about market risk$"),
    re.compile(r"(?im)^legal proceedings$"),
    re.compile(r"(?im)^liquidity and capital resources$"),
    re.compile(r"(?im)^results of operations$"),
    re.compile(r"(?im)^business$"),
]

SECTION_HINT_KEYWORDS = {
    "risk": ["risk factors", "cybersecurity", "competition", "supply chain", "litigation"],
    "revenue": ["revenue", "net sales", "segment revenue", "arr"],
    "outlook": ["outlook", "guidance", "expect", "demand", "future", "growth"],
    "regulation": ["regulation", "regulatory", "fda", "compliance", "antitrust", "privacy"],
    "liquidity": ["liquidity", "capital resources", "cash flows", "debt", "financing"],
    "mda": ["management's discussion", "management’s discussion", "results of operations"],
}


@dataclass
class Chunk:
    text: str
    chunk_index: int
    section_hint: str | None


def get_encoding(model_name: str = "text-embedding-3-small"):
    try:
        return tiktoken.encoding_for_model(model_name)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def token_len(text: str, encoding=None) -> int:
    enc = encoding or get_encoding()
    return len(enc.encode(text))


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_filing_header(text: str) -> tuple[dict, str]:
    metadata = {}
    lines = text.splitlines()
    body_start = 0
    for i, line in enumerate(lines[:20]):
        if line.startswith("Company:"):
            metadata["company"] = line.split(":", 1)[1].strip()
        elif line.startswith("Ticker:"):
            metadata["ticker"] = line.split(":", 1)[1].strip()
        elif line.startswith("Filing Type:"):
            metadata["filing_type_header"] = line.split(":", 1)[1].strip()
        elif line.startswith("Filing Date:"):
            metadata["filing_date_header"] = line.split(":", 1)[1].strip()
        elif line.startswith("URL:"):
            metadata["url"] = line.split(":", 1)[1].strip()
        elif line.startswith("===="):
            body_start = i + 1
            break
    body = "\n".join(lines[body_start:]).strip() if body_start else text
    return metadata, body


def detect_section_hint(text: str) -> str | None:
    lowered = text.lower()
    scores: dict[str, int] = {}
    for hint, words in SECTION_HINT_KEYWORDS.items():
        score = sum(1 for w in words if w in lowered)
        if score:
            scores[hint] = score
    if not scores:
        return None
    return max(scores, key=scores.get)


def find_section_breaks(text: str) -> List[int]:
    breaks = {0, len(text)}
    for pattern in SECTION_PATTERNS:
        for match in pattern.finditer(text):
            breaks.add(match.start())
    return sorted(breaks)


def split_large_text(text: str, max_tokens: int = 900, overlap_tokens: int = 120) -> List[str]:
    enc = get_encoding()
    tokens = enc.encode(text)
    if len(tokens) <= max_tokens:
        return [text]

    chunks: List[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunk_text = enc.decode(tokens[start:end])
        chunks.append(chunk_text.strip())
        if end == len(tokens):
            break
        start = max(0, end - overlap_tokens)
    return chunks


def chunk_text(text: str, max_tokens: int = 900, overlap_tokens: int = 120) -> List[Chunk]:
    text = normalize_text(text)
    section_breaks = find_section_breaks(text)

    candidate_sections: List[str] = []
    for i in range(len(section_breaks) - 1):
        start, end = section_breaks[i], section_breaks[i + 1]
        part = text[start:end].strip()
        if part:
            candidate_sections.append(part)

    chunks: List[Chunk] = []
    chunk_index = 0
    for section in candidate_sections:
        section_hint = detect_section_hint(section)
        pieces = split_large_text(section, max_tokens=max_tokens, overlap_tokens=overlap_tokens)
        for piece in pieces:
            cleaned = piece.strip()
            if not cleaned:
                continue
            chunks.append(Chunk(text=cleaned, chunk_index=chunk_index, section_hint=section_hint))
            chunk_index += 1
    return chunks
