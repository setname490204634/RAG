from __future__ import annotations

from .agent import AgenticSearch
from ..utils.llama_server import LocalLLM
from .models import ChatMessage, FinalAnswer, RAGDecision


class AgenticChat:
    def __init__(self, llm_client=None):
        self.llm_client = llm_client or LocalLLM()
        self.agent = AgenticSearch(llm_client=self.llm_client)

    def ask(
        self,
        question: str,
        conversation: list[ChatMessage] | None = None,
        useRAG: bool | None = None,
        verifyRAG: bool | None = None,
    ) -> FinalAnswer:
        conversation = list(conversation or [])
        result = self.agent.run(question, conversation, useRAG=useRAG, verifyRAG=verifyRAG)

        if result.decision == RAGDecision.CHAT:
            messages = [
                {"role": item.role, "content": item.content}
                for item in conversation
            ]
            messages.append({"role": "user", "content": question})
            return FinalAnswer(
                answer=self.llm_client.chat(messages),
                claim_ids=[],
                evidence_ids=[],
                sources=[],
            )

        return FinalAnswer(
            answer=result.final_answer,
            claim_ids=[claim.id for claim in result.claims],
            evidence_ids=[item.id for item in result.evidence],
            sources=[],
        )
