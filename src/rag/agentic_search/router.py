from __future__ import annotations

import re

from .config import AgenticSearchConfig
from .llm_utils import call_llm_json
from .models import ChatMessage, RAGDecision, RouterDecision
from .prompt_loader import load_prompt
from ..utils.debug import debug_log


class Router:
    def __init__(self, llm_client=None, config: AgenticSearchConfig | None = None):
        self.llm_client = llm_client
        self.config = config or AgenticSearchConfig()

    def decide(self, question: str, conversation: list[ChatMessage] | None = None) -> RouterDecision:
        context = (conversation or [])
        prompt = load_prompt("router") + "\n\n" + "Otázka uživatele:\n" + question + "\n\n" + "Kontext:\n" + "\n".join(f"{item.role}: {item.content}" for item in context[:10])
        payload = call_llm_json(prompt, expected_key="use_rag", llm_client=self.llm_client)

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
