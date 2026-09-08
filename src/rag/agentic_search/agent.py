from __future__ import annotations

from .answer_generator import AnswerGenerator
from .claim_builder import ClaimBuilder
from .config import AgenticSearchConfig
from .models import ChatMessage, FinalAnswer, ResearchResult, RAGDecision, VerifiedClaim
from .planner import ResearchPlanner
from .router import Router
from .search import AgenticSearchRunner
from .verifier import ClaimVerifier
from ..utils.debug import debug_log


class AgenticSearch:
    def __init__(self, llm_client=None, config: AgenticSearchConfig | None = None):
        self.config = config or AgenticSearchConfig()
        self.router = Router(llm_client=llm_client, config=self.config)
        self.planner = ResearchPlanner(llm_client=llm_client, config=self.config)
        self.search_runner = AgenticSearchRunner(config=self.config)
        self.claim_builder = ClaimBuilder(llm_client=llm_client, config=self.config)
        self.verifier = ClaimVerifier(llm_client=llm_client, config=self.config)
        self.answer_generator = AnswerGenerator(llm_client=llm_client, config=self.config)

    def run(self, question: str, conversation: list[ChatMessage] | None = None) -> ResearchResult:
        decision = self.router.decide(question, conversation or [])
        debug_log("agentic", "WORKFLOW START", {"question": question, "decision": decision.decision.value})
        if not decision.use_rag:
            debug_log("agentic", "WORKFLOW END", {"reason": "normal chat"})
            return ResearchResult(question=question, decision=decision.decision)

        plan = self.planner.plan(question, conversation or [])
        evidence = self.search_runner.run(plan.queries)
        claims = self.claim_builder.build(question, evidence)

        verified_claims: list[VerifiedClaim] = []
        for claim in claims[: self.config.max_verification_claims]:
            verification = self.verifier.verify(claim, evidence)
            verified_claims.append(VerifiedClaim(claim=claim, verification=verification))

        final_answer = self.answer_generator.generate(question, verified_claims, evidence)
        debug_log("agentic", "WORKFLOW END", {"evidence": len(evidence), "claims": len(claims), "verified_claims": len(verified_claims)})
        return ResearchResult(
            question=question,
            decision=decision.decision,
            evidence=evidence,
            claims=claims,
            verified_claims=verified_claims,
            final_answer=final_answer.answer,
            final_answer_details=final_answer,
        )

    def answer(self, question: str, conversation: list[ChatMessage] | None = None) -> FinalAnswer:
        result = self.run(question, conversation)
        return FinalAnswer(
            answer=result.final_answer,
            claim_ids=[claim.id for claim in result.claims],
            evidence_ids=[item.id for item in result.evidence],
            sources=result.final_answer_details.sources if result.final_answer_details else [],
        )
