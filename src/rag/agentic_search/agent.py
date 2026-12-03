from __future__ import annotations

from .answer_generator import AnswerGenerator
from .claim_builder import ClaimBuilder
from .config import AgenticSearchConfig
from .models import ChatMessage, FinalAnswer, RAGDecision, ResearchResult, RouterDecision, VerifiedClaim
from .planner import ResearchPlanner
from .router import Router, VerificationRouter
from .search import AgenticSearchRunner, fit_evidence
from .verifier import ClaimVerifier
from ..utils.debug import debug_log
from ..utils.language import detect_language
from .trace import PipelineTrace


class AgenticSearch:
    def __init__(self, llm_client=None, config: AgenticSearchConfig | None = None, search_pipeline=None):
        self.config = config or AgenticSearchConfig.from_runtime()
        self.router = Router(llm_client=llm_client, config=self.config)
        self.verification_router = VerificationRouter(llm_client=llm_client, config=self.config)
        self.planner = ResearchPlanner(llm_client=llm_client, config=self.config)
        self.search_runner = AgenticSearchRunner(search_pipeline=search_pipeline, config=self.config)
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
        language: str | None = None,
        doc_set: str | None = None,
    ) -> ResearchResult:
        """Run the pipeline.

        language: answer language and a hard retrieval filter ("cs", "en", ...). None/"auto"
                  answers in the question's language and only *prefers* evidence in it.
        doc_set:  restrict retrieval to one document set (None/"all" = everything).
        """
        if useRAG == "auto":
            useRAG = None
        if verifyRAG == "auto":
            verifyRAG = None
        if language in ("", "auto"):
            language = None
        if doc_set in ("", "all"):
            doc_set = None

        def stage(name: str, detail: str | None = None, **data) -> None:
            if trace:
                trace.set_stage(name, detail, **data)

        answer_language = language or detect_language(question)
        debug_log("agentic", "ROUTING MODES", {
            "useRAG": useRAG, "verifyRAG": verifyRAG, "language": language,
            "answer_language": answer_language, "doc_set": doc_set,
        })
        stage("received")

        if useRAG is None and verifyRAG is None:
            stage("routing", "Deciding whether the documents are needed")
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

        stage("planning", "Planning search queries")
        plan = self.planner.plan(question, conversation or [])

        # Retrieval filters.
        self.search_runner.filters = {"doc_set": doc_set, "language": language}
        self.search_runner.preferred_language = (
            answer_language if language is None and self.config.prefer_question_language else None
        )

        stage("retrieving", f"Searching documents ({len(plan.queries)} queries)", queries=[item.query for item in plan.queries])
        if trace:
            self.search_runner.trace = trace
        evidence = self.search_runner.run(plan.queries)
        if trace:
            trace.evidence = evidence
        prompt_evidence = fit_evidence(evidence, self.config.max_evidence_chars)
        stage("retrieved", f"Found {len(evidence)} evidence chunks", evidence_count=len(evidence))

        verification_decision = None
        if verifyRAG is None:
            stage("verification_routing", "Deciding whether claims need verification")
            verification_decision = self.verification_router.decide(question, prompt_evidence)
        should_verify = verifyRAG if verifyRAG is not None else verification_decision.verify_rag

        if not should_verify:
            stage("answer_generating", "Writing the answer")
            final_answer = self.answer_generator.generate_from_evidence(question, prompt_evidence, language=answer_language)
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

        stage("claims_generating", "Extracting claims from the evidence")
        claims = self.claim_builder.build(question, prompt_evidence)
        if trace:
            trace.claims = claims
            trace.raw_outputs["claim_generation"] = self.claim_builder.last_raw_output
        stage("claims_generated", f"{len(claims)} claims to verify", claim_count=len(claims))

        verified_claims: list[VerifiedClaim] = []
        verification_evidence = []
        verification_retrieval = []
        claims_to_verify = claims[: self.config.max_verification_claims]
        for index, claim in enumerate(claims_to_verify, start=1):
            stage("verifying", f"Verifying claim {index}/{len(claims_to_verify)}", claim=claim.text, index=index, total=len(claims_to_verify))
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
        stage("claims_verified", "Claims verified")
        stage("answer_generating", "Writing the answer")
        answer_evidence = fit_evidence(verification_evidence, self.config.max_evidence_chars)
        final_answer = self.answer_generator.generate(question, verified_claims, answer_evidence, language=answer_language)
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
