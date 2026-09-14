from __future__ import annotations

import json
import os
import sqlite3
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

from .models import Claim, Evidence, FinalAnswer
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
                "created_at": record["created_at"],
                "updated_at": record["updated_at"],
                "message_count": len(record.get("messages", [])),
                "path": str(folder),
            })
        return sorted(chats, key=lambda item: int(item["chat_id"][4:]))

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
    def __init__(self, path: str | Path | None = None, archive: ChatArchive | None = None):
        self.path = Path(path or os.getenv("RAG_HISTORY_DB", ".rag/chat_history.sqlite3"))
        self.archive = archive or ChatArchive()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, role TEXT NOT NULL,
                    content TEXT NOT NULL, created_at TEXT NOT NULL, pipeline_run_id TEXT
                );
                CREATE TABLE IF NOT EXISTS pipeline_runs (
                    id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, message_id TEXT NOT NULL,
                    status TEXT NOT NULL, stage TEXT NOT NULL, model TEXT, model_version TEXT,
                    temperature REAL, created_at TEXT NOT NULL, completed_at TEXT, snapshot_json TEXT,
                    error_json TEXT
                );
                CREATE TABLE IF NOT EXISTS pipeline_evidence (
                    id TEXT NOT NULL, run_id TEXT NOT NULL, text TEXT NOT NULL, source_json TEXT,
                    PRIMARY KEY (run_id, id)
                );
                CREATE TABLE IF NOT EXISTS pipeline_claims (
                    id TEXT NOT NULL, run_id TEXT NOT NULL, text TEXT NOT NULL, status TEXT,
                    evidence_ids_json TEXT NOT NULL, PRIMARY KEY (run_id, id)
                );
                CREATE TABLE IF NOT EXISTS pipeline_edges (
                    from_id TEXT NOT NULL, to_id TEXT NOT NULL, type TEXT NOT NULL, run_id TEXT NOT NULL,
                    PRIMARY KEY (run_id, from_id, to_id, type)
                );
            """)

    def create_conversation(self) -> str:
        conversation_id = new_id("conv")
        with self._connect() as db:
            db.execute("INSERT INTO conversations VALUES (?, ?)", (conversation_id, utc_now()))
        self.archive.create(conversation_id)
        return conversation_id

    def add_message(self, conversation_id: str, role: str, content: str, pipeline_run_id: str | None = None) -> str:
        message_id = new_id("msg")
        with self._connect() as db:
            db.execute("INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?)",
                       (message_id, conversation_id, role, content, utc_now(), pipeline_run_id))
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
        completed_at = utc_now() if trace.status == "completed" else None
        with self._connect() as db:
            db.execute(
                "INSERT INTO pipeline_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (trace.run_id, trace.conversation_id, trace.user_message_id, trace.status, trace.stage,
                 trace.model, trace.model_version, trace.temperature, trace.created_at, completed_at,
                 json.dumps(snapshot, ensure_ascii=False), json.dumps(trace.error, ensure_ascii=False) if trace.error else None),
            )
            for evidence in trace.evidence:
                db.execute("INSERT INTO pipeline_evidence VALUES (?, ?, ?, ?)",
                           (evidence.id, trace.run_id, evidence.text, json.dumps(_source(evidence), ensure_ascii=False)))
            for claim in trace.claims:
                verified = next((item for item in trace.verified_claims if item.claim.id == claim.id), None)
                status = verified.verification.status.value if verified else None
                verification_evidence_ids = (
                    verified.verification.supporting_evidence_ids
                    + verified.verification.contradicting_evidence_ids
                    if verified else []
                )
                evidence_ids = list(dict.fromkeys(claim.evidence_ids + verification_evidence_ids))
                db.execute("INSERT INTO pipeline_claims VALUES (?, ?, ?, ?, ?)",
                           (claim.id, trace.run_id, claim.text, status, json.dumps(evidence_ids)))
            edges = [(trace.user_message_id, trace.run_id, "triggered")]
            edges.extend((trace.run_id, item.id, "retrieved") for item in trace.evidence)
            edges.extend(
                (item.id, claim.id, "supports")
                for claim in trace.claims
                for item in trace.evidence
                if item.id in (
                    claim.evidence_ids
                    + next(
                        (
                            verified.verification.supporting_evidence_ids
                            + verified.verification.contradicting_evidence_ids
                            for verified in trace.verified_claims
                            if verified.claim.id == claim.id
                        ),
                        [],
                    )
                )
            )
            if assistant_id:
                db.execute("INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?)",
                           (assistant_id, trace.conversation_id, "assistant", answer.answer, utc_now(), trace.run_id))
                edges.append((trace.run_id, assistant_id, "generated"))
            for from_id, to_id, edge_type in edges:
                db.execute("INSERT OR IGNORE INTO pipeline_edges VALUES (?, ?, ?, ?)",
                           (from_id, to_id, edge_type, trace.run_id))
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


def _source(evidence: Evidence) -> dict[str, Any]:
    return {"filename": evidence.filename, "page": evidence.page, "heading": evidence.heading, "section": evidence.section}