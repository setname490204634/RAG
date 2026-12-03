from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

from .models import FinalAnswer
from .trace import PipelineTrace, new_id, utc_now


class ChatArchive:
    """File-based conversation API intended for the CLI and future GUI."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root or os.getenv("RAG_CHATS_DIR", ".rag/chats"))
        self.root.mkdir(parents=True, exist_ok=True)

    def create(self, conversation_id: str) -> dict[str, Any]:
        chat_id = self._next_chat_id()
        record = {
            "chat_id": chat_id,
            "conversation_id": conversation_id,
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "messages": [],
            "pipeline_runs": [],
        }
        self._write(self.root / chat_id, record)
        return record

    def list_chats(self) -> list[dict[str, Any]]:
        chats = []
        for folder in self.root.iterdir():
            if not folder.is_dir() or not re.fullmatch(r"chat\d+", folder.name):
                continue
            try:
                record = self._read(folder)
            except (OSError, json.JSONDecodeError, KeyError):
                continue
            chats.append({
                "chat_id": record["chat_id"],
                "conversation_id": record["conversation_id"],
                "title": record.get("title") or self._default_title(record),
                "created_at": record["created_at"],
                "updated_at": record["updated_at"],
                "message_count": len(record.get("messages", [])),
                "path": str(folder),
            })
        return sorted(chats, key=lambda item: int(item["chat_id"][4:]))

    @staticmethod
    def _default_title(record: dict[str, Any]) -> str:
        first_user_message = next(
            (item.get("content", "") for item in record.get("messages", []) if item.get("role") == "user"),
            "",
        )
        title = " ".join(str(first_user_message).split())
        return title[:48] + ("..." if len(title) > 48 else "") or "New conversation"

    def load_chat(self, chat: str | Path) -> dict[str, Any]:
        return self._read(self.resolve_chat(chat))

    def resolve_chat(self, chat: str | Path) -> Path:
        return self._resolve(chat)

    def delete_chat(self, chat: str | Path) -> None:
        folder = self._resolve(chat)
        for path in sorted(folder.rglob("*"), reverse=True):
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
        folder.rmdir()

    def save_message(self, conversation_id: str, message: dict[str, Any]) -> None:
        folder, record = self._for_conversation(conversation_id)
        record.setdefault("messages", []).append(message)
        record["updated_at"] = utc_now()
        self._write(folder, record)

    def save_pipeline_run(self, conversation_id: str, snapshot: dict[str, Any]) -> None:
        folder, record = self._for_conversation(conversation_id)
        record.setdefault("pipeline_runs", []).append(snapshot)
        record["updated_at"] = utc_now()
        self._write(folder, record)

    def rename(self, conversation_id: str, title: str) -> dict[str, Any]:
        folder, record = self._for_conversation(conversation_id)
        record["title"] = title
        record["updated_at"] = utc_now()
        self._write(folder, record)
        return record

    def _next_chat_id(self) -> str:
        numbers = [int(item["chat_id"][4:]) for item in self.list_chats()]
        return f"chat{max(numbers, default=0) + 1}"

    def _resolve(self, chat: str | Path) -> Path:
        candidate = Path(chat)
        folder = candidate if candidate.is_absolute() else self.root / candidate
        if folder.is_file():
            folder = folder.parent
        if not (folder / "chat.json").is_file():
            raise FileNotFoundError(f"Chat archive does not exist: {chat}")
        return folder

    def _for_conversation(self, conversation_id: str) -> tuple[Path, dict[str, Any]]:
        for item in self.list_chats():
            if item["conversation_id"] == conversation_id:
                folder = self.root / item["chat_id"]
                return folder, self._read(folder)
        raise FileNotFoundError(f"No chat archive for conversation: {conversation_id}")

    def _read(self, folder: Path) -> dict[str, Any]:
        with (folder / "chat.json").open(encoding="utf-8") as stream:
            return json.load(stream)

    def _write(self, folder: Path, record: dict[str, Any]) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        temporary = folder / f"chat.json.{uuid4().hex}.tmp"
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2)
        temporary.replace(folder / "chat.json")


class ChatPersistence:
    """Compatibility facade backed by the file-based chat archive."""

    def __init__(self, path: str | Path | None = None, archive: ChatArchive | None = None):
        self.archive = archive or ChatArchive()

    def create_conversation(self) -> str:
        conversation_id = new_id("conv")
        self.archive.create(conversation_id)
        return conversation_id

    def add_message(self, conversation_id: str, role: str, content: str, pipeline_run_id: str | None = None) -> str:
        message_id = new_id("msg")
        self.archive.save_message(conversation_id, {
            "id": message_id,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "created_at": utc_now(),
            "pipeline_run_id": pipeline_run_id,
        })
        return message_id

    def persist_pipeline(self, trace: PipelineTrace, answer: FinalAnswer | None = None) -> str:
        if answer is not None:
            trace.complete(answer)
        assistant_id = new_id("msg") if answer is not None else None
        snapshot = trace.snapshot(assistant_id)
        self.archive.save_pipeline_run(trace.conversation_id, snapshot)
        if assistant_id:
            self.archive.save_message(trace.conversation_id, {
                "id": assistant_id,
                "conversation_id": trace.conversation_id,
                "role": "assistant",
                "content": answer.answer,
                "created_at": utc_now(),
                "pipeline_run_id": trace.run_id,
            })
        return assistant_id or ""
