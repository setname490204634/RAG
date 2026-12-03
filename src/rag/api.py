from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .agentic_search import AgenticChat, ChatArchive, ChatMessage, ChatPersistence

Mode = Literal["auto", "on", "off"]
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ConversationResponse(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0


class MessageResponse(BaseModel):
    id: str
    conversation_id: str
    role: Literal["user", "assistant", "system"]
    content: str
    created_at: str
    metadata: dict[str, Any] | None = None


class ConversationDetail(ConversationResponse):
    messages: list[MessageResponse] = Field(default_factory=list)


class ConversationList(BaseModel):
    conversations: list[ConversationResponse]


class RenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class SendMessageRequest(BaseModel):
    content: str = Field(min_length=1)
    rag_mode: Mode = "auto"
    verification_mode: Mode = "auto"
    # "auto" = answer in the language of the question; "cs", "en", ... force answer + evidence language.
    language: str = "auto"
    # None/"all" = search every document set.
    doc_set: str | None = None


class ChatResponse(BaseModel):
    message: MessageResponse
    sources: list[Any] = Field(default_factory=list)
    claims: list[Any] = Field(default_factory=list)
    analysis_id: str | None = None
    verification_id: str | None = None


def sse_event(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def mode_value(mode: Mode) -> bool | None:
    return {"auto": None, "on": True, "off": False}[mode]


def create_app(archive: ChatArchive | None = None, chat_factory: Any = AgenticChat) -> FastAPI:
    chat_archive = archive or ChatArchive(root=PROJECT_ROOT / ".rag" / "chats")
    app = FastAPI(title="RAG Chat API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"http://(localhost|127\.0\.0\.1):51[0-9]{2}",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def find_record(conversation_id: str) -> dict[str, Any]:
        for item in chat_archive.list_chats():
            if item["conversation_id"] == conversation_id:
                return chat_archive.load_chat(item["chat_id"])
        raise HTTPException(status_code=404, detail="Conversation not found.")

    def conversation_response(record: dict[str, Any]) -> ConversationResponse:
        summary = next(item for item in chat_archive.list_chats() if item["conversation_id"] == record["conversation_id"])
        return ConversationResponse(
            id=record["conversation_id"],
            title=summary["title"],
            created_at=record["created_at"],
            updated_at=record["updated_at"],
            message_count=len(record.get("messages", [])),
        )

    def message_response(record: dict[str, Any], message: dict[str, Any]) -> MessageResponse:
        metadata = message.get("metadata")
        pipeline_run_id = message.get("pipeline_run_id")
        if metadata is None and pipeline_run_id:
            run = next((item for item in record.get("pipeline_runs", []) if item.get("run_id") == pipeline_run_id), None)
            if run:
                answer = run.get("answer_generation") or {}
                metadata = {"sources": answer.get("sources", []), "claims": run.get("claims", [])}
        return MessageResponse(
            id=message["id"],
            conversation_id=message["conversation_id"],
            role=message["role"],
            content=message["content"],
            created_at=message["created_at"],
            metadata=metadata,
        )

    def run_chat(conversation_id: str, body: SendMessageRequest, request: Request, on_event=None):
        record = find_record(conversation_id)
        history = [ChatMessage(role=item["role"], content=item["content"]) for item in record.get("messages", [])]
        chat = request.app.state.chat_factory(
            persistence=request.app.state.persistence,
            conversation_id=conversation_id,
        )
        options: dict[str, Any] = {}
        if body.language and body.language != "auto":
            options["language"] = body.language
        if body.doc_set and body.doc_set != "all":
            options["doc_set"] = body.doc_set
        if on_event is not None:
            options["on_event"] = on_event
        answer = chat.ask(
            body.content,
            conversation=history,
            useRAG=mode_value(body.rag_mode),
            verifyRAG=mode_value(body.verification_mode),
            **options,
        )
        return record, answer

    def chat_response(conversation_id: str, body: SendMessageRequest, record: dict[str, Any], answer: Any) -> ChatResponse:
        refreshed = find_record(conversation_id)
        assistant = next(item for item in reversed(refreshed.get("messages", [])) if item.get("role") == "assistant")
        if not record.get("messages"):
            chat_archive.rename(conversation_id, body.content.strip()[:48])
        return ChatResponse(
            message=message_response(refreshed, assistant),
            sources=answer.sources,
            claims=answer.claim_ids,
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/conversations", response_model=ConversationList)
    def list_conversations() -> ConversationList:
        return ConversationList(conversations=[
            ConversationResponse(
                id=item["conversation_id"],
                title=item["title"],
                created_at=item["created_at"],
                updated_at=item["updated_at"],
                message_count=item["message_count"],
            )
            for item in chat_archive.list_chats()
        ])

    @app.post("/api/conversations", response_model=ConversationResponse, status_code=201)
    def create_conversation() -> ConversationResponse:
        from .agentic_search.trace import new_id

        record = chat_archive.create(new_id("conv"))
        return conversation_response(record)

    @app.get("/api/conversations/{conversation_id}", response_model=ConversationDetail)
    def get_conversation(conversation_id: str) -> ConversationDetail:
        record = find_record(conversation_id)
        summary = conversation_response(record)
        return ConversationDetail(**summary.model_dump(), messages=[message_response(record, item) for item in record.get("messages", [])])

    @app.patch("/api/conversations/{conversation_id}", response_model=ConversationResponse)
    def rename_conversation(conversation_id: str, body: RenameRequest) -> ConversationResponse:
        find_record(conversation_id)
        record = chat_archive.rename(conversation_id, body.title.strip())
        return conversation_response(record)

    @app.delete("/api/conversations/{conversation_id}", status_code=204)
    def delete_conversation(conversation_id: str) -> None:
        record = find_record(conversation_id)
        chat_archive.delete_chat(record["chat_id"])

    @app.get("/api/conversations/{conversation_id}/messages", response_model=list[MessageResponse])
    def list_messages(conversation_id: str) -> list[MessageResponse]:
        record = find_record(conversation_id)
        return [message_response(record, item) for item in record.get("messages", [])]

    @app.post("/api/conversations/{conversation_id}/messages", response_model=ChatResponse)
    def send_message(conversation_id: str, body: SendMessageRequest, request: Request) -> ChatResponse:
        find_record(conversation_id)
        try:
            record, answer = run_chat(conversation_id, body, request)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail="The RAG service could not answer this message.") from exc
        return chat_response(conversation_id, body, record, answer)

    @app.post("/api/conversations/{conversation_id}/messages/stream")
    def stream_message(conversation_id: str, body: SendMessageRequest, request: Request) -> StreamingResponse:
        """Same as POST .../messages, but streams pipeline progress as server-sent events.

        Events: `stage` ({stage, detail, ...}) while the pipeline runs, then exactly one of
        `message` (the ChatResponse) or `error` ({detail}).
        """
        find_record(conversation_id)
        events: queue.Queue[tuple[str, Any]] = queue.Queue()

        def forward(event: dict[str, Any]) -> None:
            if event.get("stage") != "received":  # already sent immediately below
                events.put(("stage", event))

        def worker() -> None:
            try:
                record, answer = run_chat(conversation_id, body, request, on_event=forward)
                events.put(("message", chat_response(conversation_id, body, record, answer).model_dump()))
            except Exception as exc:  # reported to the client as an SSE error event
                detail = exc.detail if isinstance(exc, HTTPException) else "The RAG service could not answer this message."
                events.put(("error", {"detail": detail, "type": type(exc).__name__}))

        threading.Thread(target=worker, name="rag-chat-stream", daemon=True).start()

        def sse() -> Iterator[str]:
            yield sse_event("stage", {"stage": "received", "detail": "Message received"})
            while True:
                try:
                    kind, payload = events.get(timeout=15)
                except queue.Empty:
                    yield ": keep-alive\n\n"
                    continue
                yield sse_event(kind, payload)
                if kind in ("message", "error"):
                    return

        return StreamingResponse(
            sse(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    document_sets_cache: dict[str, Any] = {"at": 0.0, "value": None}

    @app.get("/api/document-sets")
    def document_sets() -> dict[str, Any]:
        """Document sets and languages present in the index (cached for 60 s)."""
        if document_sets_cache["value"] is None or time.monotonic() - document_sets_cache["at"] > 60:
            try:
                from .vectorstore.vecstore import QdrantVectorStore

                summary = QdrantVectorStore().summarize()
                value = {
                    "doc_sets": [{"name": name, "chunks": count} for name, count in sorted(summary["doc_sets"].items()) if name != "unknown"],
                    "languages": [{"code": code, "chunks": count} for code, count in sorted(summary["languages"].items()) if code != "unknown"],
                }
            except Exception:
                value = {"doc_sets": [], "languages": []}
            document_sets_cache.update(at=time.monotonic(), value=value)
        return document_sets_cache["value"]

    app.state.persistence = ChatPersistence(archive=chat_archive)
    app.state.chat_factory = chat_factory
    return app


app = create_app()