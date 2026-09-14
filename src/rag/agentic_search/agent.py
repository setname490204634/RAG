from __future__ import annotations

from .answer_generator import AnswerGenerator
from .claim_builder import ClaimBuilder
from .config import AgenticSearchConfig
from .models import ChatMessage, FinalAnswer, RAGDecision, ResearchResult, RouterDecision, VerifiedClaim
from .planner import ResearchPlanner
from .router import Router, VerificationRouter
from .search import AgenticSearchRunner
from .verifier import ClaimVerifier
from ..utils.debug import debug_log
from .trace import PipelineTrace


class AgenticSearch:
    def __init__(self, llm_client=None, config: AgenticSearchConfig | None = None):
        self.config = config or AgenticSearchConfig()
        self.router = Router(llm_client=llm_client, config=self.config)
        self.verification_router = VerificationRouter(llm_client=llm_client, config=self.config)
        self.planner = ResearchPlanner(llm_client=llm_client, config=self.config)
        self.search_runner = AgenticSearchRunner(config=self.config)
        self.claim_builder = ClaimBuilder(llm_client=llm_client, config=self.config)
        self.verifier = ClaimVerifier(llm_client=llm_client, config=self.config)
        self.answer_generator = AnswerGenerator(llm_client=llm_client, config=self.config)

    def run(
        self,
        question: str,
        conversation: list[ChatMessage] | None = None,
        useRAG: bool | str | None = None,
        verifyRAG: bool | str | None = None,
        trace: PipelineTrace | None = None,
    ) -> ResearchResult:
        if useRAG == "auto":
            useRAG = None
        if verifyRAG == "auto":
            verifyRAG = None
        debug_log("agentic", "ROUTING MODES", {"useRAG": useRAG, "verifyRAG": verifyRAG})
        if trace:
            trace.set_stage("received")

        if useRAG is None and verifyRAG is None:
            decision = self.router.decide(question, conversation or [])
        else:
            forced_use_rag = useRAG if useRAG is not None else True
            decision = RouterDecision(
                use_rag=forced_use_rag,
                reason="The RAG mode was explicitly provided by the caller.",
                confidence=1.0,
                decision=RAGDecision.RAG if forced_use_rag else RAGDecision.CHAT,
            )
        debug_log("agentic", "WORKFLOW START", {"question": question, "decision": decision.decision.value})
        if not decision.use_rag:
            debug_log("agentic", "WORKFLOW END", {"reason": "normal chat"})
            return ResearchResult(question=question, decision=decision.decision)

        plan = self.planner.plan(question, conversation or [])
        if trace:
            trace.set_stage("retrieving")
            self.search_runner.trace = trace
        evidence = self.search_runner.run(plan.queries)
        if trace:
            trace.evidence = evidence

        verification_decision = self.verification_router.decide(question, evidence) if verifyRAG is None else None
        should_verify = verifyRAG if verifyRAG is not None else verification_decision.verify_rag

        if not should_verify:
            if trace:
                trace.set_stage("answer_generating")
            final_answer = self.answer_generator.generate_from_evidence(question, evidence)
            if trace:
                trace.raw_outputs["answer_generation"] = self.answer_generator.last_raw_output
            debug_log("agentic", "WORKFLOW END", {"evidence": len(evidence), "claims": 0, "verified_claims": 0})
            return ResearchResult(
                question=question,
                decision=decision.decision,
                verify_rag=False,
                evidence=evidence,
                final_answer=final_answer.answer,
                final_answer_details=final_answer,
            )

        claims = self.claim_builder.build(question, evidence)
        if trace:
            trace.claims = claims
            trace.raw_outputs["claim_generation"] = self.claim_builder.last_raw_output
            trace.set_stage("claims_generated")

        verified_claims: list[VerifiedClaim] = []
        verification_evidence = []
        verification_retrieval = []
        if trace:
            trace.set_stage("claims_verified")
        for claim in claims[: self.config.max_verification_claims]:
            retrieve_claim_evidence = getattr(self.search_runner, "retrieve_claim_evidence", None)
            claim_evidence = retrieve_claim_evidence(
                claim.text,
                self.config.verification_retrieval_limit,
                existing=verification_evidence,
            ) if retrieve_claim_evidence is not None else []
            verification_evidence.extend(
                item for item in claim_evidence if item not in verification_evidence
            )
            if trace:
                trace.evidence = [*evidence, *verification_evidence]
            verification_retrieval.append({
                "claim_id": claim.id,
                "query": claim.text,
                "evidence_ids": [item.id for item in claim_evidence],
            })
            verification = self.verifier.verify(claim, claim_evidence)
            verified_claims.append(VerifiedClaim(claim=claim, verification=verification))
            if trace:
                trace.verified_claims = verified_claims
                trace.raw_outputs.setdefault("claim_verification", []).append(self.verifier.last_raw_output)

        if trace:
            trace.verified_claims = verified_claims
            trace.raw_outputs["verification_retrieval"] = verification_retrieval
        if trace:
            trace.set_stage("answer_generating")
        final_answer = self.answer_generator.generate(question, verified_claims, verification_evidence)
        if trace:
            trace.raw_outputs["answer_generation"] = self.answer_generator.last_raw_output
        debug_log("agentic", "WORKFLOW END", {
            "initial_evidence": len(evidence),
            "verification_evidence": len(verification_evidence),
            "claims": len(claims),
            "verified_claims": len(verified_claims),
        })
        return ResearchResult(
            question=question,
            decision=decision.decision,
            verify_rag=should_verify,
            evidence=verification_evidence,
            claims=claims,
            verified_claims=verified_claims,
            final_answer=final_answer.answer,
            final_answer_details=final_answer,
        )

    def answer(self, question: str, conversation: list[ChatMessage] | None = None, useRAG: bool | None = None, verifyRAG: bool | None = None) -> FinalAnswer:
        result = self.run(question, conversation, useRAG=useRAG, verifyRAG=verifyRAG)
        return FinalAnswer(
            answer=result.final_answer,
            claim_ids=[claim.id for claim in result.claims],
            evidence_ids=[item.id for item in result.evidence],
            sources=result.final_answer_details.sources if result.final_answer_details else [],
        )
