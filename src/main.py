from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from uuid import uuid4

from rag.config import get_runtime_config, set_runtime_profile
from rag.ingest.chunker import Chunker, Document
from rag.ingest.ingestPipeline import IngestPipeline
from rag.ingest.parser import DocumentParser
from rag.mcp.server import mcp
from rag.search import SearchService

_runtime = get_runtime_config()
DOCUMENTS_DIR = Path(_runtime["documents_dir"])
QDRANT_URL = _runtime["qdrant"]["url"]


def rag_mode_value(value: str) -> bool | None:
    return {"on": True, "off": False, "auto": None}[value]


def add_rag_mode_arguments(parser: argparse.ArgumentParser, name: str) -> None:
    parser.add_argument(
        f"--{name}",
        choices=("on", "off", "auto"),
        default="auto",
        metavar="{on,off,auto}",
        help=f"{name} mode: on, off, or auto (default: auto)",
    )


def start_qdrant() -> bool:
    for command in (
        ["docker", "compose", "up", "-d", "qdrant"],
        ["docker-compose", "up", "-d", "qdrant"],
    ):
        try:
            result = subprocess.run(command, check=False, capture_output=True, text=True)
        except FileNotFoundError:
            continue

        if result.returncode == 0:
            try:
                with urllib.request.urlopen(f"{QDRANT_URL}/collections", timeout=4):
                    return True
            except (urllib.error.URLError, OSError):
                continue

    return False


def ensure_qdrant_running() -> bool:
    try:
        with urllib.request.urlopen(f"{QDRANT_URL}/collections", timeout=2):
            return True
    except (urllib.error.URLError, OSError):
        pass

    if start_qdrant():
        return True

    print(
        "Qdrant is not running on localhost:6333. "
        "Start it locally with: docker compose up -d qdrant\n"
        "or: docker-compose up -d qdrant"
    )
    return False


def load_documents(documents_dir: Path = DOCUMENTS_DIR) -> list[dict[str, object]]:
    """Load and print all documents from the configured documents directory."""
    parser = DocumentParser()
    chunker = Chunker()
    summary: list[dict[str, object]] = []

    if not documents_dir.exists():
        print(f"Documents directory does not exist: {documents_dir}")
        return summary

    for file_path in sorted(documents_dir.iterdir()):
        if not file_path.is_file():
            continue

        print("\n" + "=" * 100)
        print(f"FILE: {file_path.name}")
        print("=" * 100)

        document = Document(
            id=uuid4(),
            filename=file_path.name,
        )

        try:
            doc = parser.parseDocument(str(file_path))
            chunks = chunker.chunk_doc(dl_doc=doc, document=document)

            print(f"Document ID: {document.id}")
            print(f"Chunks: {len(chunks)}")

            for chunk in chunks:
                print("\n" + "-" * 100)
                print(f"Chunk ID:   {chunk.id}")
                print(f"Document:   {chunk.document_id}")
                print(f"Page:       {chunk.page}")
                print(f"Section:    {chunk.section}")
                print(f"Heading:    {chunk.heading}")
                print("-" * 100)
                print(chunk.text)

            summary.append({"file": file_path.name, "chunks": len(chunks)})
        except Exception as exc:  # pragma: no cover - CLI output path
            print(f"ERROR processing {file_path.name}: {exc}")
            summary.append({"file": file_path.name, "error": str(exc)})

    return summary


def search_command(query: str, limit: int = 5) -> None:
    if not ensure_qdrant_running():
        raise SystemExit(1)

    # Ensure the configured collection exists before query-time access.
    store = IngestPipeline().store
    store.create_collection()

    service = SearchService()
    results = service.search(query=query, limit=limit)

    for item in results:
        metadata = item.get("metadata") or {}
        payload = {
            "text": item.get("text", ""),
            "source": metadata.get("file") or metadata.get("source") or "",
            "page": metadata.get("page"),
            "heading": metadata.get("heading"),
            "score": item.get("rerank_score", item.get("score")),
        }
        print(json.dumps(payload, ensure_ascii=False))


def agentic_command(query: str, useRAG: bool | None = None, verifyRAG: bool | None = None) -> None:
    if not ensure_qdrant_running():
        raise SystemExit(1)

    from rag.agentic_search import AgenticChat

    result = AgenticChat().ask(query, useRAG=useRAG, verifyRAG=verifyRAG)
    print(result.answer)


def chat_command(
    useRAG: bool | None = None,
    verifyRAG: bool | None = None,
    load_path: str | None = None,
) -> None:
    if not ensure_qdrant_running():
        raise SystemExit(1)

    from rag.agentic_search import AgenticChat, ChatArchive, ChatPersistence
    from rag.agentic_search.models import ChatMessage

    persistence = ChatPersistence()
    conversation: list[ChatMessage] = []
    if load_path:
        archive = ChatArchive()
        record = archive.load_chat(load_path)
        chat = AgenticChat(persistence=persistence, conversation_id=record["conversation_id"])
        conversation = [
            ChatMessage(role=item["role"], content=item["content"])
            for item in record.get("messages", [])
        ]
        print(f"Loaded {record['chat_id']} from {archive.resolve_chat(load_path)}")
    else:
        chat = AgenticChat(persistence=persistence)
        print(f"Created {persistence.archive.list_chats()[-1]['chat_id']}")
    print("Starting agentic chat. Type 'exit' or 'quit' to stop.")

    try:
        while True:
            question = input("You: ").strip()
            if not question:
                continue
            if question.lower() in {"exit", "quit"}:
                break

            result = chat.ask(question, conversation=conversation, useRAG=useRAG, verifyRAG=verifyRAG)
            print(f"Assistant: {result.answer}")
            conversation.extend(
                [
                    ChatMessage(role="user", content=question),
                    ChatMessage(role="assistant", content=result.answer),
                ]
            )
    except (EOFError, KeyboardInterrupt):
        print("\nStopping chat.")


def chat_list_command() -> None:
    from rag.agentic_search import ChatArchive

    for chat in ChatArchive().list_chats():
        print(json.dumps(chat, ensure_ascii=False))


def chat_delete_command(path: str) -> None:
    from rag.agentic_search import ChatArchive

    archive = ChatArchive()
    record = archive.load_chat(path)
    archive.delete_chat(path)
    print(f"Deleted {record['chat_id']}")


def load_command(path: str | None = None) -> None:
    if not ensure_qdrant_running():
        raise SystemExit(1)

    pipeline = IngestPipeline()

    target = Path(path) if path else DOCUMENTS_DIR

    if target.is_file():
        print(f"Indexing file: {target}")
        result = pipeline.ingest_file(str(target))
        print(json.dumps(result, ensure_ascii=False))
        return

    if not target.exists():
        raise FileNotFoundError(f"Path does not exist: {target}")

    files = sorted([p for p in target.iterdir() if p.is_file()])
    if not files:
        print(f"No files found in: {target}")
        return

    print(f"Indexing {len(files)} files from: {target}")
    for file_path in files:
        result = pipeline.ingest_file(str(file_path))
        print(f"{file_path.name}: {json.dumps(result, ensure_ascii=False)}")


def start_command() -> None:
    if start_qdrant():
        print("Qdrant started successfully.")
    else:
        print("Unable to start Qdrant automatically. Try running: docker compose up -d qdrant")


def reset_command(path: str | None = None) -> None:
    if not ensure_qdrant_running():
        raise SystemExit(1)

    store = IngestPipeline().store
    try:
        store.client.delete_collection(store.collection_name)
        print(f"Deleted collection: {store.collection_name}")
    except Exception as exc:
        print(f"Could not delete collection {store.collection_name}: {exc}")

    store.create_collection(recreate=True)
    print(f"Recreated collection: {store.collection_name}")

    if path:
        load_command(path=path)
    else:
        load_command(path=str(DOCUMENTS_DIR))


def serve_command() -> None:
    if not ensure_qdrant_running():
        raise SystemExit(1)

    print("Starting RAG MCP server...")
    mcp.run()


def watch_command(interval: float = 5.0) -> None:
    print(f"Watching documents in {DOCUMENTS_DIR} (interval: {interval}s)")
    try:
        while True:
            print(f"\n[{time.strftime('%H:%M:%S')}] reloading documents")
            load_documents()
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nStopping watch mode.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Simple CLI for the local RAG project.")
    parser.add_argument("--profile", choices=sorted(get_runtime_config()["profiles"]) if "profiles" in get_runtime_config() else ["local"], default=None, help="Configuration profile to use")
    subparsers = parser.add_subparsers(dest="command", required=True)

    search_parser = subparsers.add_parser("search", help="Search indexed documents")
    search_parser.add_argument("query", help="Search query")
    search_parser.add_argument("--limit", type=int, default=5, help="Maximum number of results")

    agentic_parser = subparsers.add_parser("agentic", help="Run Agentic Search with planning and claim verification")
    agentic_parser.add_argument("query", help="Question for Agentic Search")
    add_rag_mode_arguments(agentic_parser, "useRAG")
    add_rag_mode_arguments(agentic_parser, "verifyRAG")

    chat_parser = subparsers.add_parser("chat", help="Start a continuous agentic chat")
    add_rag_mode_arguments(chat_parser, "useRAG")
    add_rag_mode_arguments(chat_parser, "verifyRAG")
    chat_parser.add_argument("--load", dest="load_path", help="Load an existing chatN folder or chat.json file")

    subparsers.add_parser("chat-list", help="List saved chat archives")

    chat_delete_parser = subparsers.add_parser("chat-delete", help="Delete a saved chat archive")
    chat_delete_parser.add_argument("path", help="chatN folder or chat.json file")

    load_parser = subparsers.add_parser("load", help="Load all documents into the vector store")
    load_parser.add_argument("path", nargs="?", default=str(DOCUMENTS_DIR), help="File or folder to load")

    reset_parser = subparsers.add_parser("reset", help="Delete and recreate the vector collection, then reload documents")
    reset_parser.add_argument("path", nargs="?", default=str(DOCUMENTS_DIR), help="File or folder to load after reset")

    subparsers.add_parser("start", help="Start the local Qdrant service")

    subparsers.add_parser("serve", help="Start the FastMCP server")

    watch_parser = subparsers.add_parser("watch", help="Reload document chunks on a loop")
    watch_parser.add_argument("--interval", type=float, default=5.0, help="Reload interval in seconds")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.profile:
        set_runtime_profile(args.profile)
        global DOCUMENTS_DIR, QDRANT_URL
        runtime = get_runtime_config(args.profile)
        DOCUMENTS_DIR = Path(runtime["documents_dir"])
        QDRANT_URL = runtime["qdrant"]["url"]

    if args.command == "search":
        search_command(args.query, limit=args.limit)
        return 0

    if args.command == "agentic":
        agentic_command(args.query, useRAG=rag_mode_value(args.useRAG), verifyRAG=rag_mode_value(args.verifyRAG))
        return 0

    if args.command == "chat":
        chat_command(
            useRAG=rag_mode_value(args.useRAG),
            verifyRAG=rag_mode_value(args.verifyRAG),
            load_path=args.load_path,
        )
        return 0

    if args.command == "chat-list":
        chat_list_command()
        return 0

    if args.command == "chat-delete":
        chat_delete_command(args.path)
        return 0

    if args.command == "load":
        print("load")
        load_command(path=args.path)
        return 0

    if args.command == "reset":
        reset_command(path=args.path)
        return 0

    if args.command == "start":
        start_command()
        return 0

    if args.command == "serve":
        serve_command()
        return 0

    if args.command == "watch":
        watch_command(interval=args.interval)
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())