"""MCP server exposing the local RAG index to MCP clients (Claude Code, Claude Desktop, ...).

Run it with any of:
    python src/mcp_server.py            (no install needed)
    python src/main.py serve
    rag-mcp                             (after `pip install -e .`)

Claude Code picks it up automatically through the `.mcp.json` file in the project root.

Tools:
    search_documents  - fast semantic search (BGE-M3 + Qdrant + reranker), no LLM involved
    list_documents    - indexed files, chunk counts, languages and document sets
    read_document     - read a file's chunks in document order (context around a search hit)
    ask_rag           - the full local agentic pipeline (planner, claims, verification) on Qwen
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Literal

from fastmcp import FastMCP

from rag.config import get_runtime_config

PROJECT_ROOT = Path(__file__).resolve().parents[3]

mcp = FastMCP(
    "RAG Search Server",
    instructions=(
        "Search the user's local document knowledge base (Czech/English documents). "
        "Prefer `search_documents` and reason over the returned chunks yourself; it is fast. "
        "Use `list_documents` to discover file names, languages and document sets; pass them as "
        "`filename`, `language` or `doc_set` to narrow a search. Many documents exist in Czech and English "
        "translations: set `language` to avoid getting both. Use `read_document` with a hit's `chunk_index` "
        "to read the surrounding text. "
        "`ask_rag` runs the slow local LLM pipeline (minutes) and should only be used when explicitly requested."
    ),
)

search_service: Any | None = None
_service_lock = threading.Lock()
_llm_client: Any | None = None
_llm_lock = threading.Lock()


def _log(message: str) -> None:
    print(f"[rag-mcp] {message}", file=sys.stderr, flush=True)


def _qdrant_url() -> str:
    return get_runtime_config().get("qdrant", {}).get("url") or "http://localhost:6333"


def _qdrant_is_up(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"{_qdrant_url()}/collections", timeout=timeout):
            return True
    except (urllib.error.URLError, OSError):
        return False


def ensure_qdrant() -> bool:
    """Start Qdrant through docker compose when it is not reachable."""
    if _qdrant_is_up():
        return True

    for command in (["docker", "compose", "up", "-d", "qdrant"], ["docker-compose", "up", "-d", "qdrant"]):
        try:
            subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False, timeout=120)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
        for _ in range(20):
            if _qdrant_is_up():
                _log("Qdrant started via docker compose.")
                return True
            time.sleep(0.5)
    return False


def _get_search_service() -> Any:
    global search_service
    with _service_lock:
        if search_service is None:
            if not ensure_qdrant():
                raise RuntimeError(
                    f"Qdrant is not reachable at {_qdrant_url()}. Start it with `docker compose up -d qdrant`."
                )
            from rag.search import SearchService

            retrieval_limit = get_runtime_config().get("search", {}).get("retrieval_limit") or 20
            # Allow callers to request up to the full reranked candidate pool.
            search_service = SearchService(search_limit=retrieval_limit)
        return search_service


def _get_llm() -> Any:
    global _llm_client
    with _llm_lock:
        if _llm_client is None:
            from rag.utils.llama_server import LocalLLM

            _llm_client = LocalLLM.shared()
        return _llm_client


def _format_hit(item: dict[str, Any]) -> dict[str, object]:
    metadata = item.get("metadata") or {}
    hit: dict[str, object] = {
        "text": item.get("text", ""),
        "source": metadata.get("file") or metadata.get("source") or "",
        "page": metadata.get("page"),
        "heading": metadata.get("heading"),
        "section": metadata.get("section"),
        "score": item.get("rerank_score", item.get("score")),
    }
    for key in ("chunk_index", "lang", "doc_set"):
        if metadata.get(key) is not None:
            hit[key] = metadata[key]
    return hit


def _store() -> Any:
    if not ensure_qdrant():
        raise RuntimeError(f"Qdrant is not reachable at {_qdrant_url()}.")
    from rag.vectorstore.vecstore import QdrantVectorStore

    return QdrantVectorStore()


@mcp.tool()
def search_documents(
    query: str,
    limit: int = 5,
    filename: str | None = None,
    language: str | None = None,
    doc_set: str | None = None,
) -> list[dict[str, object]]:
    """Semantic search over the indexed documents; returns the most relevant text chunks.

    Args:
        query: Natural-language question or keywords (any language; the embedding model is multilingual).
        limit: Number of chunks to return (1-20). The reranker always scores a larger candidate pool.
        filename: Optional exact file name (see `list_documents`) to search only inside that document.
        language: Optional language code ("cs", "en") to return only chunks in that language.
        doc_set: Optional document set name (see `list_documents`) to search only that set.
    """
    if not query or not query.strip():
        raise ValueError("`query` must not be empty")

    service = _get_search_service()
    max_limit = getattr(service, "search_limit", 20)
    limit = max(1, min(int(limit), max_limit))
    filters = {"filename": filename, "language": language, "doc_set": doc_set}
    if any(filters.values()):
        results = service.search(query=query, limit=limit, filters=filters)
    else:
        results = service.search(query=query, limit=limit)

    return [_format_hit(item) for item in results]


@mcp.tool()
def list_documents() -> dict[str, object]:
    """List every indexed file (chunk count, language, document set) plus collection totals."""
    return _store().summarize()


@mcp.tool()
def read_document(filename: str, start_chunk: int = 0, max_chunks: int = 10) -> dict[str, object]:
    """Read consecutive chunks of one indexed file in document order.

    Use it to see the context around a search hit: start a few chunks before the hit's `chunk_index`.

    Args:
        filename: Exact file name as returned by `search_documents` / `list_documents`.
        start_chunk: Index of the first chunk to return.
        max_chunks: How many chunks to return (1-50).
    """
    chunks = _store().get_document_chunks(filename)
    if not chunks:
        raise ValueError(f"No indexed document named {filename!r}. Use list_documents to see the names.")
    start = max(0, int(start_chunk))
    count = max(1, min(int(max_chunks), 50))
    selected = chunks[start:start + count]
    return {
        "filename": filename,
        "total_chunks": len(chunks),
        "ordered": all(item.get("chunk_index") is not None for item in chunks),
        "chunks": [
            {
                "chunk_index": item.get("chunk_index", start + offset),
                "page": item.get("page"),
                "section": item.get("section"),
                "text": item.get("text", ""),
            }
            for offset, item in enumerate(selected)
        ],
    }


@mcp.tool()
def ask_rag(
    question: str,
    verification: Literal["auto", "on", "off"] = "auto",
    language: str | None = None,
    doc_set: str | None = None,
) -> dict[str, object]:
    """Answer a question with the project's own agentic RAG pipeline running on the local Qwen model.

    Pipeline: research planner -> retrieval -> claim builder -> claim-specific retrieval ->
    claim verification -> answer generation. SLOW (often several minutes) and starts llama.cpp if needed.
    Prefer `search_documents` unless the user explicitly wants the local pipeline's verified answer.

    Args:
        question: The question to answer.
        verification: "on" always verifies claims, "off" answers straight from evidence, "auto" lets the model decide.
        language: Optional answer/evidence language ("cs", "en"); default is the language of the question.
        doc_set: Optional document set to restrict retrieval to.
    """
    if not question or not question.strip():
        raise ValueError("`question` must not be empty")

    from rag.agentic_search import AgenticSearch

    agent = AgenticSearch(llm_client=_get_llm(), search_pipeline=_get_search_service())
    verify = {"auto": None, "on": True, "off": False}[verification]
    # useRAG=True: the caller explicitly wants a document-grounded answer.
    result = agent.run(question, useRAG=True, verifyRAG=verify, language=language, doc_set=doc_set)

    details = result.final_answer_details
    return {
        "answer": result.final_answer,
        "sources": details.sources if details else [],
        "verified": result.verify_rag,
        "claims": [
            {
                "text": item.claim.text,
                "status": item.verification.status.value,
                "confidence": item.verification.confidence,
                "explanation": item.verification.explanation,
            }
            for item in result.verified_claims
        ],
        "evidence": [
            {"id": item.id, "source": item.filename, "page": item.page, "section": item.section, "text": item.text}
            for item in result.evidence
        ],
    }


class _StdoutProxy(io.TextIOBase):
    """sys.stdout replacement: `print` goes to stderr, `.buffer` is the MCP protocol channel."""

    def __init__(self, protocol_buffer: io.BufferedWriter):
        self.buffer = protocol_buffer

    def write(self, text: str) -> int:
        return sys.stderr.write(text)

    def flush(self) -> None:
        sys.stderr.flush()

    def writable(self) -> bool:
        return True


def _protect_stdout() -> None:
    """Reserve stdout for JSON-RPC only.

    The stdio transport writes to `sys.stdout.buffer`. Everything else (prints from the pipeline,
    progress bars, native libraries writing to fd 1) would corrupt the protocol, so fd 1 is
    pointed at stderr and the original stdout is kept privately for the transport.
    """
    sys.stdout.flush()
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = _StdoutProxy(os.fdopen(protocol_fd, "wb"))


def _preload_native_libraries() -> None:
    """Import numpy/torch/qdrant on the main thread.

    FastMCP runs sync tools in worker threads, and on Windows the first import of numpy's
    native DLLs from a worker thread can deadlock. Importing them here up front avoids that.
    """
    started = time.monotonic()
    import numpy  # noqa: F401
    import qdrant_client  # noqa: F401
    import sentence_transformers  # noqa: F401  (pulls in torch + transformers)
    import rag.search  # noqa: F401

    _log(f"Native libraries imported in {time.monotonic() - started:.1f}s.")


def _warm_up() -> None:
    try:
        started = time.monotonic()
        _get_search_service()
        _log(f"Search models loaded in {time.monotonic() - started:.1f}s.")
    except Exception as exc:  # pragma: no cover - logged for the user, the tools report errors themselves
        _log(f"Warm-up failed: {exc}")


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="RAG MCP server")
    parser.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--profile", default=None, help="Config profile from config/app_config.json")
    parser.add_argument("--no-warmup", action="store_true", help="Load the models on the first call instead of at start")
    args = parser.parse_args(argv)

    # Relative paths in the config (documents_dir, ...) are relative to the project root.
    os.chdir(PROJECT_ROOT)
    if args.profile:
        from rag.config import set_runtime_profile

        set_runtime_profile(args.profile)

    if args.transport == "stdio":
        _protect_stdout()

    _preload_native_libraries()

    if not args.no_warmup:
        threading.Thread(target=_warm_up, name="rag-warmup", daemon=True).start()

    if args.transport == "http":
        _log(f"Serving MCP over HTTP at http://{args.host}:{args.port}/mcp")
        mcp.run(transport="http", host=args.host, port=args.port, show_banner=False)
    else:
        mcp.run(show_banner=False)


if __name__ == "__main__":
    main()
