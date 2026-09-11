from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class RAGDecision(str, Enum):
    CHAT = "CHAT"
    RAG = "RAG"


class VerificationDecision(str, Enum):
    VERIFY = "VERIFY"
    DIRECT = "DIRECT"


class VerificationStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNVERIFIED = "UNVERIFIED"


class ClaimImportance(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(slots=True)
class ChatMessage:
    role: str
    content: str


@dataclass(slots=True)
class ResearchRequest:
    question: str
    conversation: list[ChatMessage] = field(default_factory=list)
    useRAG: bool | None = None
    verifyRAG: bool | None = None


@dataclass(slots=True)
class SearchQuery:
    query: str
    purpose: str = "research"


@dataclass(slots=True)
class ResearchPlan:
    queries: list[SearchQuery] = field(default_factory=list)


@dataclass(slots=True)
class Evidence:
    id: str
    text: str
    document_id: str | None = None
    filename: str | None = None
    page: int | None = None
    heading: str | None = None
    section: str | None = None
    retrieval_score: float | None = None
    reranker_score: float | None = None
    source_query: str = ""


@dataclass(slots=True)
class Claim:
    id: str
    text: str
    evidence_ids: list[str] = field(default_factory=list)
    importance: str = ClaimImportance.MEDIUM.value
    requires_verification: bool = True


@dataclass(slots=True)
class ClaimVerification:
    claim_id: str
    status: VerificationStatus
    confidence: float
    supporting_evidence_ids: list[str] = field(default_factory=list)
    contradicting_evidence_ids: list[str] = field(default_factory=list)
    explanation: str = ""


@dataclass(slots=True)
class VerifiedClaim:
    claim: Claim
    verification: ClaimVerification


@dataclass(slots=True)
class ResearchResult:
    question: str
    decision: RAGDecision
    evidence: list[Evidence] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    verified_claims: list[VerifiedClaim] = field(default_factory=list)
    final_answer: str = ""
    final_answer_details: FinalAnswer | None = None
    verify_rag: bool = False


@dataclass(slots=True)
class FinalAnswer:
    answer: str
    claim_ids: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    raw_output: dict[str, object] | None = None


@dataclass(slots=True)
class RouterDecision:
    use_rag: bool
    reason: str
    confidence: float
    decision: RAGDecision = RAGDecision.RAG


@dataclass(slots=True)
class VerificationRouterDecision:
    verify_rag: bool
    reason: str
    confidence: float
    decision: VerificationDecision = VerificationDecision.VERIFY
