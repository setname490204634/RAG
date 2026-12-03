from __future__ import annotations

from .config import AgenticSearchConfig
from .llm_utils import call_llm_json
from .models import ChatMessage, ResearchPlan, SearchQuery
from .prompt_loader import load_prompt
from ..utils.debug import debug_log


class ResearchPlanner:
    def __init__(self, llm_client=None, config: AgenticSearchConfig | None = None):
        self.llm_client = llm_client
        self.config = config or AgenticSearchConfig()

    def plan(self, question: str, conversation: list[ChatMessage] | None = None) -> ResearchPlan:
        context = (conversation or [])
        prompt = load_prompt("research_planner") + "\n\n" + "User question:\n" + question + "\n\n" + "Context:\n" + "\n".join(f"{item.role}: {item.content}" for item in context[-10:])
        payload = call_llm_json(prompt, expected_key="queries", llm_client=self.llm_client, role="planner")

        queries = []
        for item in payload.get("queries", [])[: self.config.max_research_queries]:
            queries.append(SearchQuery(query=str(item.get("query", "")).strip(), purpose=str(item.get("purpose", "research"))))

        plan = ResearchPlan(queries=queries)
        debug_log("agentic", "PLANNER -> SEARCH", {"queries": [item.query for item in plan.queries]})
        return plan
