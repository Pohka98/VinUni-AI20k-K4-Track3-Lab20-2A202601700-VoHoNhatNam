"""Researcher agent."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import trace_span
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.services.search_client import SearchClient

_SYSTEM_PROMPT = (
    "You are a meticulous research assistant. Read the provided source snippets and write "
    "concise research notes for the next analyst. Every factual claim must reference its "
    "source using the bracket format [source_id]. Do not invent sources or facts that are "
    "not supported by the provided snippets."
)


class ResearcherAgent(BaseAgent):
    """Collects sources and creates concise research notes."""

    name = "researcher"

    def __init__(
        self, search_client: SearchClient | None = None, llm_client: LLMClient | None = None
    ) -> None:
        self._search_client = search_client or SearchClient()
        self._llm_client = llm_client or LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Populate `state.sources` and `state.research_notes`."""

        error: Exception | None = None
        with trace_span("researcher.run", {"query": state.request.query}) as span:
            try:
                sources = self._search_client.search(
                    state.request.query, max_results=state.request.max_sources
                )
                if not sources:
                    raise AgentExecutionError(
                        f"No sources found for query: {state.request.query!r}"
                    )

                context = "\n\n".join(
                    f"[{doc.metadata.get('source_id', idx)}] {doc.title}\n{doc.snippet}"
                    for idx, doc in enumerate(sources)
                )
                user_prompt = (
                    f"Research question: {state.request.query}\n\n"
                    f"Source snippets:\n{context}\n\n"
                    "Write research notes (bullet points) capturing the key facts, with "
                    "[source_id] citations."
                )
                response = self._llm_client.complete(_SYSTEM_PROMPT, user_prompt)
                state.sources = sources
                state.research_notes = response.content
                state.agent_results.append(
                    AgentResult(
                        agent=AgentName.RESEARCHER,
                        content=response.content,
                        metadata={
                            "source_count": len(sources),
                            "input_tokens": response.input_tokens,
                            "output_tokens": response.output_tokens,
                            "cost_usd": response.cost_usd,
                        },
                    )
                )
                span["attributes"]["source_count"] = len(sources)
            except Exception as exc:  # noqa: BLE001 - convert to typed agent error
                error = exc
                span["attributes"]["error"] = str(exc)

        state.add_trace_event(
            span["name"], {**span["attributes"], "duration_seconds": span["duration_seconds"]}
        )
        if error is not None:
            message = f"researcher failed: {error}"
            state.errors.append(message)
            raise AgentExecutionError(message) from error

        return state
