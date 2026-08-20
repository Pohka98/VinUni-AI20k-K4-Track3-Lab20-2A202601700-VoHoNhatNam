"""Analyst agent."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import trace_span
from multi_agent_research_lab.services.llm_client import LLMClient

_SYSTEM_PROMPT = (
    "You are a critical research analyst. Given research notes, extract the key claims, "
    "compare differing viewpoints, and flag any claim with weak or single-source evidence. "
    "Keep citations ([source_id]) from the notes intact when you reuse a claim."
)


class AnalystAgent(BaseAgent):
    """Turns research notes into structured insights."""

    name = "analyst"

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self._llm_client = llm_client or LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Populate `state.analysis_notes`."""

        if not state.research_notes:
            message = "analyst failed: no research_notes available, researcher must run first"
            state.errors.append(message)
            raise AgentExecutionError(message)

        error: Exception | None = None
        with trace_span("analyst.run", {}) as span:
            try:
                user_prompt = (
                    f"Research question: {state.request.query}\n\n"
                    f"Research notes:\n{state.research_notes}\n\n"
                    "Produce an analysis with: (1) key claims, (2) points of agreement/"
                    "disagreement across sources, (3) claims flagged as weak evidence."
                )
                response = self._llm_client.complete(_SYSTEM_PROMPT, user_prompt)
                state.analysis_notes = response.content
                state.agent_results.append(
                    AgentResult(
                        agent=AgentName.ANALYST,
                        content=response.content,
                        metadata={
                            "input_tokens": response.input_tokens,
                            "output_tokens": response.output_tokens,
                            "cost_usd": response.cost_usd,
                        },
                    )
                )
            except Exception as exc:  # noqa: BLE001
                error = exc
                span["attributes"]["error"] = str(exc)

        state.add_trace_event(
            span["name"], {**span["attributes"], "duration_seconds": span["duration_seconds"]}
        )
        if error is not None:
            message = f"analyst failed: {error}"
            state.errors.append(message)
            raise AgentExecutionError(message) from error

        return state
