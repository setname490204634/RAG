from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from uuid import uuid4

from rag.config import get_runtime_config, load_config, set_runtime_profile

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


def search_command(
    query: str,
    limit: int = 5,
    language: str | None = None,
    doc_set: str | None = None,
    filename: str | None = None,
) -> None:
    if not ensure_qdrant_running():
        raise SystemExit(1)

    from rag.search import SearchService

    service = SearchService()
    filters = {"language": language, "doc_set": doc_set, "filename": filename}
    if any(filters.values()):
        results = service.search(query=query, limit=limit, filters=filters)
    else:
        results = service.search(query=query, limit=limit)

    for item in results:
        metadata = item.get("metadata") or {}
        payload = {
            "text": item.get("text", ""),
            "source": metadata.get("file") or metadata.get("source") or "",
            "page": metadata.get("page"),
            "heading": metadata.get("heading"),
            "lang": metadata.get("lang"),
            "doc_set": metadata.get("doc_set"),
            "score": item.get("rerank_score", item.get("score")),
        }
        print(json.dumps(payload, ensure_ascii=False))


def agentic_command(
    query: str,
    useRAG: bool | None = None,
    verifyRAG: bool | None = None,
    language: str | None = None,
    doc_set: str | None = None,
) -> None:
    if not ensure_qdrant_running():
        raise SystemExit(1)

    from rag.agentic_search import AgenticChat

    result = AgenticChat().ask(query, useRAG=useRAG, verifyRAG=verifyRAG, language=language, doc_set=doc_set)
    print(result.answer)
    if result.sources:
        print("\nSources:")
        for source in result.sources:
            print(f"  - {source}")


def chat_command(
    useRAG: bool | None = None,
    verifyRAG: bool | None = None,
    load_path: str | None = None,
    language: str | None = None,
    doc_set: str | None = None,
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

            result = chat.ask(
                question,
                conversation=conversation,
                useRAG=useRAG,
                verifyRAG=verifyRAG,
                language=language,
                doc_set=doc_set,
                on_event=lambda event: print(f"  ... {event.get('detail') or event['stage']}", flush=True),
            )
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


def _files_in(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if not target.exists():
        raise FileNotFoundError(f"Path does not exist: {target}")
    return sorted(path for path in target.rglob("*") if path.is_file())


def load_command(path: str | list[str] | None = None, pipeline=None) -> None:
    if not ensure_qdrant_running():
        raise SystemExit(1)

    from rag.ingest.ingestPipeline import IngestPipeline

    pipeline = pipeline or IngestPipeline()
    targets = [Path(item) for item in ([path] if isinstance(path, str) else path or [str(DOCUMENTS_DIR)])]

    totals: dict[str, int] = {}
    for target in targets:
        files = _files_in(target)
        if not files:
            print(f"No files found in: {target}")
            continue
        print(f"Indexing {len(files)} file(s) from: {target}")
        for file_path in files:
            try:
                result = pipeline.ingest_file(str(file_path))
            except Exception as exc:  # keep going; report per file
                result = {"status": "error", "error": str(exc)}
            totals[result["status"]] = totals.get(result["status"], 0) + 1
            label = file_path.name if target.is_file() else file_path.relative_to(target)
            print(f"{label}: {json.dumps(result, ensure_ascii=False)}")

    print("Summary: " + ", ".join(f"{count} {status}" for status, count in sorted(totals.items())))


def start_command() -> None:
    if start_qdrant():
        print("Qdrant started successfully.")
    else:
        print("Unable to start Qdrant automatically. Try running: docker compose up -d qdrant")


def _port_is_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return sock.connect_ex(("127.0.0.1", port)) != 0


def _wait_for_url(url: str, process: subprocess.Popen[object] | None = None, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"The process for {url} stopped with exit code {process.returncode}.")
        try:
            with urllib.request.urlopen(url, timeout=1):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(0.25)
    raise TimeoutError(f"Timed out waiting for {url}.")


def rungui_command() -> None:
    api_url = "http://127.0.0.1:8000"
    api_process: subprocess.Popen[object] | None = None
    frontend_process: subprocess.Popen[object] | None = None

    try:
        try:
            _wait_for_url(f"{api_url}/health", timeout=2.0)
            print(f"Using the existing API at {api_url}")
        except (TimeoutError, urllib.error.URLError, OSError):
            api_process = subprocess.Popen([
                sys.executable,
                "-m",
                "uvicorn",
                "rag.api:app",
                "--app-dir",
                str(Path(__file__).resolve().parent),
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ])
            _wait_for_url(f"{api_url}/health", api_process)
            print(f"Started the API at {api_url}")

        frontend_port = next(port for port in range(5173, 5190) if _port_is_available(port))
        frontend_dir = Path(__file__).resolve().parents[1] / "frontend"
        npm_command = "npm.cmd" if os.name == "nt" else "npm"
        frontend_environment = os.environ.copy()
        frontend_environment["VITE_API_URL"] = api_url
        frontend_process = subprocess.Popen([
            npm_command,
            "run",
            "dev",
            "--",
            "--host",
            "127.0.0.1",
            "--port",
            str(frontend_port),
            "--strictPort",
        ], cwd=frontend_dir, env=frontend_environment)

        frontend_url = f"http://127.0.0.1:{frontend_port}/"
        _wait_for_url(frontend_url, frontend_process)
        print(f"Started the chat GUI at {frontend_url}")
        webbrowser.open(frontend_url)
        print("Press Ctrl+C to stop the GUI.")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping the GUI.")
    finally:
        for process in (frontend_process, api_process):
            if process is not None and process.poll() is None:
                process.terminate()
        for process in (frontend_process, api_process):
            if process is not None:
                process.wait(timeout=5)


def reset_command(path: str | list[str] | None = None) -> None:
    if not ensure_qdrant_running():
        raise SystemExit(1)

    from rag.ingest.ingestPipeline import IngestPipeline

    pipeline = IngestPipeline()
    store = pipeline.store
    store.create_collection(recreate=True)
    print(f"Recreated collection: {store.collection_name}")

    load_command(path=path or [str(DOCUMENTS_DIR)], pipeline=pipeline)


def serve_command(transport: str = "stdio", port: int = 8765) -> None:
    # Nothing may be printed to stdout here: in stdio mode it is the MCP protocol channel.
    from rag.mcp.server import main as mcp_main

    argv = ["--transport", transport, "--port", str(port)]
    if os.environ.get("RAG_PROFILE"):
        argv += ["--profile", os.environ["RAG_PROFILE"]]
    mcp_main(argv)


def watch_command(interval: float = 5.0, paths: list[str] | None = None) -> None:
    """Keep the index in sync with the given folders: index new/changed files, drop deleted ones."""
    if not ensure_qdrant_running():
        raise SystemExit(1)

    from rag.ingest.ingestPipeline import IngestPipeline

    pipeline = IngestPipeline()
    roots = [Path(item) for item in (paths or [str(DOCUMENTS_DIR)])]
    known: dict[Path, float] = {}
    print(f"Watching {', '.join(str(root) for root in roots)} (interval: {interval}s). Ctrl+C to stop.")

    try:
        while True:
            current: dict[Path, float] = {}
            for root in roots:
                for file_path in _files_in(root) if root.exists() else []:
                    try:
                        current[file_path] = file_path.stat().st_mtime
                    except OSError:
                        continue

            for file_path, modified in current.items():
                if known.get(file_path) == modified:
                    continue
                try:
                    result = pipeline.ingest_file(str(file_path))
                except Exception as exc:
                    result = {"status": "error", "error": str(exc)}
                if result["status"] != "skipped":
                    print(f"[{time.strftime('%H:%M:%S')}] {file_path}: {json.dumps(result, ensure_ascii=False)}")

            for file_path in set(known) - set(current):
                pipeline.remove_file(file_path)
                print(f"[{time.strftime('%H:%M:%S')}] removed {file_path}")

            known = current
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\nStopping watch mode.")


def add_filter_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lang", dest="language", default=None, help="Language code, e.g. cs or en (answer + evidence)")
    parser.add_argument("--doc-set", dest="doc_set", default=None, help="Restrict retrieval to one document set")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Simple CLI for the local RAG project.")
    parser.add_argument("--profile", choices=sorted(load_config()["profiles"]), default=None, help="Configuration profile to use")
    subparsers = parser.add_subparsers(dest="command", required=True)

    search_parser = subparsers.add_parser("search", help="Search indexed documents")
    search_parser.add_argument("query", help="Search query")
    search_parser.add_argument("--limit", type=int, default=5, help="Maximum number of results")
    add_filter_arguments(search_parser)
    search_parser.add_argument("--filename", default=None, help="Search only inside this file")

    agentic_parser = subparsers.add_parser("agentic", help="Run Agentic Search with planning and claim verification")
    agentic_parser.add_argument("query", help="Question for Agentic Search")
    add_rag_mode_arguments(agentic_parser, "useRAG")
    add_rag_mode_arguments(agentic_parser, "verifyRAG")
    add_filter_arguments(agentic_parser)

    chat_parser = subparsers.add_parser("chat", help="Start a continuous agentic chat")
    add_rag_mode_arguments(chat_parser, "useRAG")
    add_rag_mode_arguments(chat_parser, "verifyRAG")
    chat_parser.add_argument("--load", dest="load_path", help="Load an existing chatN folder or chat.json file")
    add_filter_arguments(chat_parser)

    subparsers.add_parser("chat-list", help="List saved chat archives")

    chat_delete_parser = subparsers.add_parser("chat-delete", help="Delete a saved chat archive")
    chat_delete_parser.add_argument("path", help="chatN folder or chat.json file")

    load_parser = subparsers.add_parser("load", help="Load all documents into the vector store")
    load_parser.add_argument("path", nargs="*", help="Files or folders to load (default: documents_dir)")

    reset_parser = subparsers.add_parser("reset", help="Delete and recreate the vector collection, then reload documents")
    reset_parser.add_argument("path", nargs="*", help="Files or folders to load after the reset (default: documents_dir)")

    subparsers.add_parser("start", help="Start the local Qdrant service")

    subparsers.add_parser("rungui", help="Start the API and open the React chat GUI")

    serve_parser = subparsers.add_parser("serve", help="Start the MCP server (stdio by default)")
    serve_parser.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    serve_parser.add_argument("--port", type=int, default=8765, help="Port for --transport http")

    watch_parser = subparsers.add_parser("watch", help="Keep the index in sync with document folders")
    watch_parser.add_argument("path", nargs="*", help="Folders to watch (default: documents_dir)")
    watch_parser.add_argument("--interval", type=float, default=5.0, help="Polling interval in seconds")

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
        search_command(args.query, limit=args.limit, language=args.language, doc_set=args.doc_set, filename=args.filename)
        return 0

    if args.command == "agentic":
        agentic_command(
            args.query,
            useRAG=rag_mode_value(args.useRAG),
            verifyRAG=rag_mode_value(args.verifyRAG),
            language=args.language,
            doc_set=args.doc_set,
        )
        return 0

    if args.command == "chat":
        chat_command(
            useRAG=rag_mode_value(args.useRAG),
            verifyRAG=rag_mode_value(args.verifyRAG),
            load_path=args.load_path,
            language=args.language,
            doc_set=args.doc_set,
        )
        return 0

    if args.command == "chat-list":
        chat_list_command()
        return 0

    if args.command == "chat-delete":
        chat_delete_command(args.path)
        return 0

    if args.command == "load":
        load_command(path=args.path or None)
        return 0

    if args.command == "reset":
        reset_command(path=args.path or None)
        return 0

    if args.command == "start":
        start_command()
        return 0

    if args.command == "rungui":
        rungui_command()
        return 0

    if args.command == "serve":
        serve_command(transport=args.transport, port=args.port)
        return 0

    if args.command == "watch":
        watch_command(interval=args.interval, paths=args.path or None)
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())