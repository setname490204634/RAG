from __future__ import annotations

from typing import Any, Callable

from .agent import AgenticSearch
from ..utils.llama_server import LocalLLM
from .models import ChatMessage, FinalAnswer, RAGDecision
from .persistence import ChatPersistence
from .trace import PipelineTrace


class AgenticChat:
    def __init__(
        self,
        llm_client=None,
        persistence: ChatPersistence | None = None,
        conversation_id: str | None = None,
        search_pipeline=None,
    ):
        # Shared per process: creating a chat per message stays cheap.
        self.llm_client = llm_client or LocalLLM.shared()
        self.agent = AgenticSearch(llm_client=self.llm_client, search_pipeline=search_pipeline)
        self.persistence = persistence or ChatPersistence()
        self.conversation_id = conversation_id or self.persistence.create_conversation()

    def ask(
        self,
        question: str,
        conversation: list[ChatMessage] | None = None,
        useRAG: bool | None = None,
        verifyRAG: bool | None = None,
        language: str | None = None,
        doc_set: str | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> FinalAnswer:
        """Answer one message. `on_event` receives pipeline stage events while it runs."""
        conversation = list(conversation or [])
        user_message_id = self.persistence.add_message(self.conversation_id, "user", question)
        trace = PipelineTrace.create(self.conversation_id, user_message_id, question)
        trace.model = getattr(self.llm_client, "model", type(self.llm_client).__name__)
        trace.listener = on_event
        try:
            result = self.agent.run(
                question,
                conversation,
                useRAG=useRAG,
                verifyRAG=verifyRAG,
                trace=trace,
                language=language,
                doc_set=doc_set,
            )
        except Exception as exc:
            trace.fail(exc)
            self.persistence.persist_pipeline(trace)
            raise

        if result.decision == RAGDecision.CHAT:
            trace.set_stage("chatting", "Answering without documents")
            messages = [
                {"role": item.role, "content": item.content}
                for item in conversation
            ]
            messages.append({"role": "user", "content": question})
            answer = FinalAnswer(
                answer=self.llm_client.chat(messages),
                claim_ids=[],
                evidence_ids=[],
                sources=[],
            )
            self.persistence.add_message(self.conversation_id, "assistant", answer.answer)
            return answer

        answer = FinalAnswer(
            answer=result.final_answer,
            claim_ids=[claim.id for claim in result.claims],
            evidence_ids=[item.id for item in result.evidence],
            sources=result.final_answer_details.sources if result.final_answer_details else [],
            raw_output=result.final_answer_details.raw_output if result.final_answer_details else None,
        )
        self.persistence.persist_pipeline(trace, answer)
        return answer
