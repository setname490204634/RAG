from __future__ import annotations

import re

from .config import AgenticSearchConfig
from .llm_utils import call_llm_json
from .models import ChatMessage, Claim, Evidence, RAGDecision, RouterDecision, VerificationDecision, VerificationRouterDecision
from .prompt_loader import load_prompt
from ..utils.debug import debug_log


class Router:
    def __init__(self, llm_client=None, config: AgenticSearchConfig | None = None):
        self.llm_client = llm_client
        self.config = config or AgenticSearchConfig()

    def decide(self, question: str, conversation: list[ChatMessage] | None = None) -> RouterDecision:
        context = (conversation or [])
        prompt = load_prompt("router") + "\n\n" + "User question:\n" + question + "\n\n" + "Context:\n" + "\n".join(f"{item.role}: {item.content}" for item in context[-10:])
        payload = call_llm_json(prompt, expected_key="use_rag", llm_client=self.llm_client, role="router")

        use_rag = bool(payload.get("use_rag", False)) or self._explicit_rag_request(question)
        decision = RAGDecision.RAG if use_rag else RAGDecision.CHAT
        debug_log("agentic", "ROUTER -> CHAT/RAG", {"question": question, "decision": decision.value, "confidence": payload.get("confidence")})
        return RouterDecision(
            use_rag=use_rag,
            reason=str(payload.get("reason", "")),
            confidence=float(payload.get("confidence", 0.0)),
            decision=decision,
        )

    @staticmethod
    def _explicit_rag_request(question: str) -> bool:
        normalized = re.sub(r"\s+", " ", question.casefold()).strip()
        retrieval_terms = ("najdi", "hledej", "vyhledej", "dohled", "vyhleď")
        data_sources = ("rag", "databáz", "databaz", "dokument", "znalostní bázi", "zdroj")
        return any(term in normalized for term in retrieval_terms) and any(source in normalized for source in data_sources)


class VerificationRouter:
    def __init__(self, llm_client=None, config: AgenticSearchConfig | None = None):
        self.llm_client = llm_client
        self.config = config or AgenticSearchConfig()

    def decide(self, question: str, evidence: list[Evidence], claims: list[Claim] | None = None) -> VerificationRouterDecision:
        prompt = load_prompt("verification_router") + "\n\n" + "User question:\n" + question
        prompt += "\n\nClaims:\n" + "\n".join(f"[{claim.id}] {claim.text}" for claim in (claims or []))
        prompt += "\n\nEvidence:\n" + "\n".join(f"[{item.id}] {item.text}" for item in evidence)
        payload = call_llm_json(prompt, expected_key="verify_rag", llm_client=self.llm_client, role="verification_router")
        verify_rag = bool(payload.get("verify_rag", True))
        decision = VerificationDecision.VERIFY if verify_rag else VerificationDecision.DIRECT
        debug_log("agentic", "VERIFICATION ROUTER", {"question": question, "decision": decision.value, "confidence": payload.get("confidence")})
        return VerificationRouterDecision(
            verify_rag=verify_rag,
            reason=str(payload.get("reason", "")),
            confidence=float(payload.get("confidence", 0.0)),
            decision=decision,
        )
