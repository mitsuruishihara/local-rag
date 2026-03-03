#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import textwrap
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:3b")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
COLLECTION = os.getenv("QDRANT_COLLECTION", "company_docs")
DISTANCE = os.getenv("QDRANT_DISTANCE", "Cosine")
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "120"))
TOP_K = int(os.getenv("RAG_TOP_K", "4"))


def http_request(method: str, url: str, payload: dict | None = None) -> dict | list | None:
    data = None
    headers = {"Content-Type": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            raw = response.read().decode("utf-8")
            if not raw:
                return None
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTP {exc.code} {method} {url}\n{body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach {url}: {exc.reason}") from exc


def embed_text(text: str) -> list[float]:
    payload = {"model": EMBED_MODEL, "input": text}
    try:
        response = http_request("POST", f"{OLLAMA_URL}/api/embed", payload)
        embeddings = response.get("embeddings") if isinstance(response, dict) else None
        if embeddings:
            return embeddings[0]
    except RuntimeError as exc:
        if "/api/embed" not in str(exc):
            raise

    payload = {"model": EMBED_MODEL, "prompt": text}
    response = http_request("POST", f"{OLLAMA_URL}/api/embeddings", payload)
    if not isinstance(response, dict) or "embedding" not in response:
        raise RuntimeError("Ollama embedding response is invalid.")
    return response["embedding"]


def generate_answer(question: str, contexts: list[dict]) -> str:
    joined_context = "\n\n".join(
        f"[{index}] source={item['source']}\n{item['text']}"
        for index, item in enumerate(contexts, start=1)
    )
    prompt = textwrap.dedent(
        f"""
        あなたは社内ドキュメント検索のアシスタントです。
        次のコンテキストだけを根拠に回答してください。
        情報が足りなければ「資料に記載がありません」と明言してください。

        # コンテキスト
        {joined_context}

        # 質問
        {question}
        """
    ).strip()
    response = http_request(
        "POST",
        f"{OLLAMA_URL}/api/generate",
        {"model": CHAT_MODEL, "prompt": prompt, "stream": False},
    )
    if not isinstance(response, dict) or "response" not in response:
        raise RuntimeError("Ollama generate response is invalid.")
    return response["response"].strip()


def qdrant_collection_exists() -> bool:
    try:
        http_request("GET", f"{QDRANT_URL}/collections/{COLLECTION}")
        return True
    except RuntimeError as exc:
        if "HTTP 404" in str(exc):
            return False
        raise


def ensure_collection(vector_size: int) -> None:
    if qdrant_collection_exists():
        return
    payload = {
        "vectors": {
            "size": vector_size,
            "distance": DISTANCE,
        }
    }
    http_request("PUT", f"{QDRANT_URL}/collections/{COLLECTION}", payload)


def delete_collection() -> None:
    if not qdrant_collection_exists():
        return
    http_request("DELETE", f"{QDRANT_URL}/collections/{COLLECTION}")


def upsert_points(points: list[dict]) -> None:
    http_request(
        "PUT",
        f"{QDRANT_URL}/collections/{COLLECTION}/points",
        {"points": points},
    )


def search_points(vector: list[float], limit: int) -> list[dict]:
    response = http_request(
        "POST",
        f"{QDRANT_URL}/collections/{COLLECTION}/points/search",
        {"vector": vector, "limit": limit, "with_payload": True},
    )
    if not isinstance(response, dict):
        raise RuntimeError("Qdrant search response is invalid.")
    return response.get("result", [])


def cosine_similarity(a: list[float], b: list[float]) -> float:
    numerator = sum(x * y for x, y in zip(a, b))
    left = math.sqrt(sum(x * x for x in a))
    right = math.sqrt(sum(y * y for y in b))
    if left == 0 or right == 0:
        return 0.0
    return numerator / (left * right)


def load_text_files(root: Path) -> Iterable[tuple[Path, str]]:
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        yield path, path.read_text(encoding="utf-8")


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    normalized = " ".join(text.split())
    if not normalized:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(len(normalized), start + size)
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(0, end - overlap)
    return chunks


def make_point_id(source: str, chunk_index: int, text: str) -> int:
    digest = hashlib.sha1(f"{source}:{chunk_index}:{text}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % (2**63 - 1)


def ingest_documents(root: Path) -> None:
    items: list[dict] = []
    for path, content in load_text_files(root):
        source = str(path.relative_to(root))
        for chunk_index, chunk in enumerate(chunk_text(content, CHUNK_SIZE, CHUNK_OVERLAP)):
            items.append(
                {
                    "source": source,
                    "chunk_index": chunk_index,
                    "text": chunk,
                }
            )

    if not items:
        raise RuntimeError(f"No .md or .txt files found under {root}")

    first_vector = embed_text(items[0]["text"])
    ensure_collection(len(first_vector))

    points = [
        {
            "id": make_point_id(item["source"], item["chunk_index"], item["text"]),
            "vector": first_vector if index == 0 else embed_text(item["text"]),
            "payload": item,
        }
        for index, item in enumerate(items)
    ]
    upsert_points(points)
    print(f"Ingested {len(points)} chunks into '{COLLECTION}'.")


def answer_question(question: str, limit: int) -> None:
    if not qdrant_collection_exists():
        raise RuntimeError("Collection does not exist. Run ingest first.")
    query_vector = embed_text(question)
    matches = search_points(query_vector, limit)
    if not matches:
        print("No matches found.")
        return

    contexts = []
    for item in matches:
        payload = item.get("payload", {})
        vector = item.get("vector") or query_vector
        contexts.append(
            {
                "source": payload.get("source", "unknown"),
                "text": payload.get("text", ""),
                "score": item.get("score", cosine_similarity(query_vector, vector)),
            }
        )

    answer = generate_answer(question, contexts)
    print("\n[answer]")
    print(answer)
    print("\n[sources]")
    for index, context in enumerate(contexts, start=1):
        print(f"{index}. {context['source']} score={context['score']:.4f}")


def interactive_chat(limit: int) -> None:
    print("Type your question. Press Ctrl+C or enter 'exit' to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question.lower() in {"exit", "quit"}:
            return
        if not question:
            continue
        answer_question(question, limit)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal local RAG prototype")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Index documents")
    ingest.add_argument("docs_dir", type=Path, help="Directory with .md/.txt files")

    ask = subparsers.add_parser("ask", help="Ask one question")
    ask.add_argument("question", help="Question to ask")
    ask.add_argument("--top-k", type=int, default=TOP_K, help="Number of retrieved chunks")

    chat = subparsers.add_parser("chat", help="Interactive chat")
    chat.add_argument("--top-k", type=int, default=TOP_K, help="Number of retrieved chunks")

    subparsers.add_parser("reset", help="Delete the Qdrant collection")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.command == "ingest":
            ingest_documents(args.docs_dir.resolve())
        elif args.command == "ask":
            answer_question(args.question, args.top_k)
        elif args.command == "chat":
            interactive_chat(args.top_k)
        elif args.command == "reset":
            delete_collection()
            print(f"Deleted '{COLLECTION}' if it existed.")
        else:
            raise RuntimeError(f"Unknown command: {args.command}")
        return 0
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
