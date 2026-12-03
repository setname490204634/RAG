from __future__ import annotations

from .config import AgenticSearchConfig
from .llm_utils import call_llm_json
from .models import Evidence, FinalAnswer, VerifiedClaim
from .prompt_loader import load_prompt
from ..utils.debug import debug_log
from ..utils.language import language_name


def language_instruction(language: str | None) -> str:
    name = language_name(language)
    if not name:
        return ""
    return (
        f"\n\nIMPORTANT: Write the \"answer\" field strictly in {name}, "
        f"even when some evidence is written in another language. Translate the facts you use into {name}."
    )


class AnswerGenerator:
    def __init__(self, llm_client=None, config: AgenticSearchConfig | None = None):
        self.llm_client = llm_client
        self.config = config or AgenticSearchConfig()
        self.last_raw_output = None

    def generate(
        self,
        question: str,
        verified_claims: list[VerifiedClaim],
        evidence: list[Evidence],
        language: str | None = None,
    ) -> FinalAnswer:
        if not verified_claims:
            return FinalAnswer(answer="The question cannot be answered reliably based on the available documents.", claim_ids=[], evidence_ids=[], sources=[])

        evidence_by_id = {item.id: item for item in evidence}
        prompt = load_prompt("answer_generator") + "\n\n" + "User question:\n" + question + "\n\n" + "Claims and verification status:\n" + "\n".join(
            f"[{item.claim.id}] {item.claim.text} | status={item.verification.status.value} | explanation={item.verification.explanation}"
            for item in verified_claims
        )
        prompt += "\n\nActual evidence and source metadata:\n" + "\n".join(
            f"[{item.id}] {item.text} | filename={item.filename!r} | page={item.page!r} | heading={item.heading!r} | section={item.section!r}"
            for item in evidence
        )
        prompt += language_instruction(language)
        payload = call_llm_json(prompt, expected_key="answer", llm_client=self.llm_client, role="answer")
        self.last_raw_output = payload
        _validate_answer_payload(payload, {item.claim.id for item in verified_claims}, set(evidence_by_id))

        allowed_claim_ids = {item.claim.id for item in verified_claims}
        allowed_evidence_ids = set(evidence_by_id)
        claim_ids = [str(item) for item in payload.get("claim_ids", []) if str(item) in allowed_claim_ids]
        evidence_ids = [str(item) for item in payload.get("evidence_ids", []) if str(item) in allowed_evidence_ids]
        sources = []
        for evidence_id in evidence_ids:
            item = evidence_by_id[evidence_id]
            if item.filename:
                location = f", page {item.page}" if item.page is not None else ""
                section = f", section {item.section}" if item.section else ""
                sources.append(f"{item.filename}{location}{section}")

        answer = FinalAnswer(
            answer=str(payload.get("answer", "")).strip(),
            claim_ids=claim_ids,
            evidence_ids=evidence_ids,
            sources=list(dict.fromkeys(sources)),
            raw_output=payload,
        )
        debug_log("agentic", "VERIFIED CLAIMS -> FINAL ANSWER", {"claim_ids": answer.claim_ids, "evidence_ids": answer.evidence_ids})
        return answer

    def generate_from_evidence(self, question: str, evidence: list[Evidence], language: str | None = None) -> FinalAnswer:
        if not evidence:
            return FinalAnswer(answer="The question cannot be answered reliably based on the available documents.")

        evidence_by_id = {item.id: item for item in evidence}
        prompt = load_prompt("direct_answer_generator") + "\n\nUser question:\n" + question
        prompt += "\n\nEvidence:\n" + "\n".join(
            f"[{item.id}] {item.text} | filename={item.filename!r} | page={item.page!r} | heading={item.heading!r} | section={item.section!r}"
            for item in evidence
        )
        prompt += language_instruction(language)
        payload = call_llm_json(prompt, expected_key="answer", llm_client=self.llm_client, role="answer")
        self.last_raw_output = payload
        _validate_answer_payload(payload, set(), set(evidence_by_id))
        evidence_ids = [str(item) for item in payload.get("evidence_ids", []) if str(item) in evidence_by_id]
        sources = []
        for evidence_id in evidence_ids:
            item = evidence_by_id[evidence_id]
            if item.filename:
                location = f", page {item.page}" if item.page is not None else ""
                section = f", section {item.section}" if item.section else ""
                sources.append(f"{item.filename}{location}{section}")

        answer = FinalAnswer(
            answer=str(payload.get("answer", "")).strip(),
            evidence_ids=evidence_ids,
            sources=list(dict.fromkeys(sources)),
            raw_output=payload,
        )
        debug_log("agentic", "RAG EVIDENCE -> DIRECT ANSWER", {"evidence_ids": answer.evidence_ids})
        return answer


def _validate_answer_payload(payload, claim_ids: set[str], evidence_ids: set[str]) -> None:
    if not isinstance(payload.get("answer"), str):
        raise ValueError("Answer-generation field 'answer' must be a string.")
    for field in ("evidence_ids", "sources"):
        if not isinstance(payload.get(field), list):
            raise ValueError(f"Answer-generation field '{field}' must be an array.")
    missing_evidence = {str(item) for item in payload["evidence_ids"]} - evidence_ids
    if missing_evidence:
        raise ValueError(f"Answer references missing evidence IDs: {sorted(missing_evidence)}")
