from __future__ import annotations

import os
from pathlib import Path

import requests
from dotenv import load_dotenv

from src.prompts import build_final_prompt
from src.retrieve import render_context, retrieve

load_dotenv()


def answer_question(question: str, index_dir: Path, top_k: int = 10) -> str:
    chunks = retrieve(question=question, index_dir=index_dir, top_k=top_k)
    context = render_context(chunks)
    prompt = build_final_prompt(question=question, retrieved_context=context)

    model = os.environ.get("LOCAL_CHAT_MODEL", "llama3.1")
    ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")

    response = requests.post(
        ollama_url,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2
            },
        },
        timeout=300,
    )
    response.raise_for_status()
    data = response.json()
    return data.get("response", "").strip()