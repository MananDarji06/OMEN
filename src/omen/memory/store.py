"""Markdown-first long-term memory with ChromaDB indexing (and local fallback)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import chromadb  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - e.g. Python 3.15 without onnxruntime wheel
    chromadb = None

from omen import PROJECT_ROOT as BASE_DIR

DEFAULT_DOCS_DIR = BASE_DIR / "data" / "memory"
DEFAULT_CHROMA_DIR = BASE_DIR / "data" / "chroma"
COLLECTIONS = ("conversations", "projects", "preferences", "people")


def _resolve_dirs(docs_dir: Path | None, chroma_dir: Path | None) -> tuple[Path, Path]:
    return (docs_dir or DEFAULT_DOCS_DIR, chroma_dir or DEFAULT_CHROMA_DIR)


def init_memory_store(docs_dir: Path | None = None, chroma_dir: Path | None = None) -> tuple[Path, Path]:
    """Ensure Markdown source-of-truth files and vector index directory exist."""
    d_dir, c_dir = _resolve_dirs(docs_dir, chroma_dir)
    d_dir.mkdir(parents=True, exist_ok=True)
    c_dir.mkdir(parents=True, exist_ok=True)
    for name in COLLECTIONS:
        md_file = d_dir / f"{name}.md"
        if not md_file.exists():
            md_file.write_text(f"# {name.title()}\n\n", encoding="utf-8")
    return d_dir, c_dir


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _cosine_score(query: str, doc: str) -> float:
    q_counts, d_counts = Counter(_tokenize(query)), Counter(_tokenize(doc))
    if not q_counts or not d_counts:
        return 0.0
    dot = sum(q_counts[t] * d_counts[t] for t in q_counts)
    norm = math.sqrt(sum(v * v for v in q_counts.values())) * math.sqrt(sum(v * v for v in d_counts.values()))
    return dot / norm if norm else 0.0


def append_memory(
    collection: str,
    entry: str,
    docs_dir: Path | None = None,
    chroma_dir: Path | None = None,
) -> Path:
    """Append an entry to memory/docs/<collection>.md and index it."""
    if collection not in COLLECTIONS:
        raise ValueError(f"Unknown memory collection {collection!r}; expected one of {COLLECTIONS}")
    clean = entry.strip()
    if not clean:
        raise ValueError("Memory entry must not be empty.")

    d_dir, c_dir = init_memory_store(docs_dir, chroma_dir)
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    md_file = d_dir / f"{collection}.md"
    with md_file.open("a", encoding="utf-8") as fh:
        fh.write(f"- [{ts}] {clean}\n")

    if chromadb is not None:
        client = chromadb.PersistentClient(path=str(c_dir))
        col = client.get_or_create_collection(name=collection)
        col.add(documents=[clean], ids=[f"{collection}-{ts}-{abs(hash(clean))}"])
    else:
        idx_file = c_dir / "index.json"
        records: list[dict[str, str]] = json.loads(idx_file.read_text(encoding="utf-8")) if idx_file.exists() else []
        records.append({"collection": collection, "timestamp": ts, "text": clean})
        idx_file.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return md_file


def retrieve_memories(
    query: str,
    k: int = 3,
    collection: str | None = None,
    docs_dir: Path | None = None,
    chroma_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Retrieve top-k relevant memory entries from ChromaDB or local fallback index."""
    clean_q = query.strip()
    if not clean_q or k <= 0:
        return []
    _, c_dir = init_memory_store(docs_dir, chroma_dir)
    targets = (collection,) if collection else COLLECTIONS

    if chromadb is not None:
        client = chromadb.PersistentClient(path=str(c_dir))
        hits: list[dict[str, Any]] = []
        for name in targets:
            col = client.get_or_create_collection(name=name)
            count = col.count()
            if count == 0:
                continue
            res = col.query(query_texts=[clean_q], n_results=min(k, count))
            docs = res.get("documents", [[]])[0]
            dists = res.get("distances", [[]])[0]
            for doc, dist in zip(docs, dists):
                hits.append({"collection": name, "text": doc, "score": 1.0 / (1.0 + float(dist))})
        hits.sort(key=lambda item: item["score"], reverse=True)
        return hits[:k]

    idx_file = c_dir / "index.json"
    if not idx_file.exists():
        return []
    records: list[dict[str, str]] = json.loads(idx_file.read_text(encoding="utf-8"))
    scored = [
        {"collection": r["collection"], "text": r["text"], "score": _cosine_score(clean_q, r["text"])}
        for r in records
        if r["collection"] in targets
    ]
    scored = [item for item in scored if item["score"] > 0.0]
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:k]
