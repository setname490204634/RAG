from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable
from uuid import uuid4

from .models import Claim, Evidence, FinalAnswer, VerifiedClaim


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


@dataclass
class PipelineTrace:
    run_id: str
    conversation_id: str
    user_message_id: str
    query: str
    created_at: str = field(default_factory=utc_now)
    stage: str = "received"
    status: str = "running"
    model: str | None = None
    model_version: str | None = None
    temperature: float | None = None
    evidence: list[Evidence] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    verified_claims: list[VerifiedClaim] = field(default_factory=list)
    answer: FinalAnswer | None = None
    raw_outputs: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    error: dict[str, str] | None = None
    # Optional callback receiving every stage event (used for live progress, e.g. SSE).
    listener: Callable[[dict[str, Any]], None] | None = field(default=None, repr=False, compare=False)

    @classmethod
    def create(cls, conversation_id: str, user_message_id: str, query: str) -> "PipelineTrace":
        return cls(new_id("run"), conversation_id, user_message_id, query)

    def set_stage(self, stage: str, detail: str | None = None, **data: Any) -> None:
        self.stage = stage
        event: dict[str, Any] = {"stage": stage, "created_at": utc_now()}
        if detail:
            event["detail"] = detail
        event.update(data)
        self.events.append(event)
        if self.listener is not None:
            try:
                self.listener(dict(event))
            except Exception:
                # Progress reporting must never break the pipeline.
                pass

    def fail(self, exc: Exception) -> None:
        failed_stage = self.stage
        self.status = "failed"
        self.stage = "failed"
        self.error = {"type": type(exc).__name__, "message": str(exc), "stage": failed_stage}

    def complete(self, answer: FinalAnswer) -> None:
        self.answer = answer
        self.status = "completed"
        self.stage = "completed"

    def snapshot(self, assistant_message_id: str | None = None) -> dict[str, Any]:
        answer = self.answer
        verification_by_claim = {item.claim.id: item.verification for item in self.verified_claims}
        claims = []
        for claim in self.claims:
            item = _asdict(claim)
            verification = verification_by_claim.get(claim.id)
            if verification:
                item["status"] = verification.status.value
                item["verification"] = _asdict(verification)
            claims.append(item)
        return {
            "run_id": self.run_id,
            "conversation_id": self.conversation_id,
            "input": {"message_id": self.user_message_id, "query": self.query},
            "retrieval": {"query": self.query, "evidence": [_asdict(item) for item in self.evidence]},
            "claims": claims,
            "answer_generation": _asdict(answer) if answer else None,
            "raw_outputs": self.raw_outputs,
            "output": {"message_id": assistant_message_id} if assistant_message_id else None,
            "status": self.status,
            "stage": self.stage,
            "error": self.error,
            "events": self.events,
        }


def _asdict(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return {name: _asdict(getattr(value, name)) for name in value.__dataclass_fields__}
    if isinstance(value, list):
        return [_asdict(item) for item in value]
    if isinstance(value, dict):
        return {key: _asdict(item) for key, item in value.items()}
    return value.value if hasattr(value, "value") else value