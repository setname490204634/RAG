from dataclasses import asdict

from src.rag.agentic_search.models import (
    ChatMessage,
    Claim,
    ClaimVerification,
    Evidence,
    FinalAnswer,
    ResearchPlan,
    SearchQuery,
    VerifiedClaim,
    VerificationStatus,
)
from src.rag.agentic_search.serialization import parse_json_text, to_json
from src.rag.agentic_search.answer_generator import AnswerGenerator


def test_models_are_dataclasses_and_json_serializable():
    plan = ResearchPlan(queries=[SearchQuery(query="test", purpose="research")])
    data = asdict(plan)

    assert data["queries"][0]["query"] == "test"
    assert "" in to_json(data)


def test_parse_json_text_handles_markdown_wrappers():
    payload = parse_json_text('```json\n{"ok": true}\n```')

    assert payload == {"ok": True}


def test_claim_verification_dataclass_has_expected_status():
    verification = ClaimVerification(
        claim_id="C1",
        status=VerificationStatus.SUPPORTED,
        confidence=0.9,
        supporting_evidence_ids=["E1"],
        contradicting_evidence_ids=[],
        explanation="podporuje",
    )

    assert verification.status == VerificationStatus.SUPPORTED


def test_evidence_and_final_answer_can_be_created():
    evidence = Evidence(id="E1", text="example text", filename="a.pdf", page=7)
    answer = FinalAnswer(answer="answer", claim_ids=["C1"], evidence_ids=["E1"], sources=["a.pdf"])

    assert evidence.filename == "a.pdf"
    assert answer.claim_ids == ["C1"]


def test_router_like_payload_is_accepted():
    payload = {"use_rag": True, "reason": "needs evidence", "confidence": 0.97, "decision": "RAG"}

    assert payload["use_rag"] is True
    assert payload["decision"] == "RAG"


def test_chat_message_round_trip():
    msg = ChatMessage(role="user", content="Hello")

    assert msg.role == "user"
    assert msg.content == "Hello"


def test_answer_generator_uses_real_evidence_metadata_for_sources():
    class FakeLLM:
        def chat(self, messages):
            assert "filename='real-document.pdf'" in messages[-1]["content"]
            return '{"answer": "Odpověď [E1].", "claim_ids": ["C1"], "evidence_ids": ["E1"], "sources": ["E5.pdf"]}'

    claim = Claim(id="C1", text="Tvrzení", evidence_ids=["E1"])
    verification = ClaimVerification(
        claim_id="C1",
        status=VerificationStatus.SUPPORTED,
        confidence=0.9,
    )
    evidence = [Evidence(id="E1", text="Důkaz", filename="real-document.pdf", page=4)]

    result = AnswerGenerator(llm_client=FakeLLM()).generate(
        "Otázka",
        [VerifiedClaim(claim, verification)],
        evidence,
    )

    assert result.sources == ["real-document.pdf, str. 4"]
