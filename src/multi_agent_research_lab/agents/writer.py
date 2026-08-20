"""Writer agent."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import trace_span
from multi_agent_research_lab.services.llm_client import LLMClient

_SYSTEM_PROMPT = (
    "You are a technical writer. Synthesize the research notes and analysis into a clear, "
    "well-organized answer for the requested audience. Preserve [source_id] citations from "
    "the notes so claims stay traceable. End with a 'Sources' list of the citation ids used."
)


class WriterAgent(BaseAgent):
    """Produces final answer from research and analysis notes."""

    name = "writer"

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self._llm_client = llm_client or LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Populate `state.final_answer`."""

        if not state.research_notes or not state.analysis_notes:
            message = "writer failed: research_notes and analysis_notes are required first"
            state.errors.append(message)
            raise AgentExecutionError(message)

        error: Exception | None = None
        with trace_span("writer.run", {}) as span:
            try:
                user_prompt = (
                    f"Research question: {state.request.query}\n"
                    f"Audience: {state.request.audience}\n\n"
                    f"Research notes:\n{state.research_notes}\n\n"
                    f"Analysis notes:\n{state.analysis_notes}\n\n"
                    "Write the final answer now."
                )
                response = self._llm_client.complete(_SYSTEM_PROMPT, user_prompt)
                state.final_answer = response.content
                state.agent_results.append(
                    AgentResult(
                        agent=AgentName.WRITER,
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
            message = f"writer failed: {error}"
            state.errors.append(message)
            raise AgentExecutionError(message) from error

        return state
