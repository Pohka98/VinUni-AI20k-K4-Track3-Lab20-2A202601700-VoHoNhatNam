"""Unit tests for the worker agents and supervisor routing policy.

These use fake LLM/search clients (dependency-injected via each agent's constructor) so tests
stay fast and deterministic, independent of the offline-vs-OpenAI provider choice.
"""

import pytest

from multi_agent_research_lab.agents.analyst import AnalystAgent
from multi_agent_research_lab.agents.critic import CriticAgent
from multi_agent_research_lab.agents.researcher import ResearcherAgent
from multi_agent_research_lab.agents.supervisor import SupervisorAgent
from multi_agent_research_lab.agents.writer import WriterAgent
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.schemas import ResearchQuery, SourceDocument
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMResponse


class _FakeLLMClient:
    def __init__(self, content: str = "notes citing [s1]") -> None:
        self.content = content
        self.calls = 0

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls += 1
        return LLMResponse(content=self.content, input_tokens=10, output_tokens=5, cost_usd=0.001)


class _FailingLLMClient:
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        raise RuntimeError("provider unavailable")


class _FakeSearchClient:
    def __init__(self, sources: list[SourceDocument] | None = None) -> None:
        self.sources = (
            sources
            if sources is not None
            else [SourceDocument(title="Doc 1", snippet="snippet", metadata={"source_id": "s1"})]
        )

    def search(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        return self.sources


def _state(query: str = "Explain multi-agent systems") -> ResearchState:
    return ResearchState(request=ResearchQuery(query=query))


def test_researcher_populates_sources_and_notes() -> None:
    state = _state()
    agent = ResearcherAgent(search_client=_FakeSearchClient(), llm_client=_FakeLLMClient())
    result = agent.run(state)
    assert result.sources
    assert result.research_notes == "notes citing [s1]"
    assert result.agent_results[0].agent == "researcher"


def test_researcher_raises_and_records_error_on_no_sources() -> None:
    state = _state()
    agent = ResearcherAgent(
        search_client=_FakeSearchClient(sources=[]), llm_client=_FakeLLMClient()
    )
    with pytest.raises(AgentExecutionError):
        agent.run(state)
    assert state.errors


def test_researcher_raises_on_llm_failure() -> None:
    state = _state()
    agent = ResearcherAgent(search_client=_FakeSearchClient(), llm_client=_FailingLLMClient())
    with pytest.raises(AgentExecutionError):
        agent.run(state)
    assert "researcher failed" in state.errors[0]


def test_analyst_requires_research_notes_first() -> None:
    state = _state()
    with pytest.raises(AgentExecutionError):
        AnalystAgent(llm_client=_FakeLLMClient()).run(state)


def test_analyst_populates_analysis_notes() -> None:
    state = _state()
    state.research_notes = "some notes [s1]"
    result = AnalystAgent(llm_client=_FakeLLMClient("analysis [s1]")).run(state)
    assert result.analysis_notes == "analysis [s1]"


def test_writer_requires_notes_and_analysis() -> None:
    state = _state()
    state.research_notes = "notes"
    with pytest.raises(AgentExecutionError):
        WriterAgent(llm_client=_FakeLLMClient()).run(state)


def test_writer_populates_final_answer() -> None:
    state = _state()
    state.research_notes = "notes [s1]"
    state.analysis_notes = "analysis [s1]"
    result = WriterAgent(llm_client=_FakeLLMClient("final answer [s1]. Sources: s1")).run(state)
    assert result.final_answer == "final answer [s1]. Sources: s1"


def test_critic_flags_missing_citations() -> None:
    state = _state()
    state.sources = [SourceDocument(title="Doc", snippet="s", metadata={"source_id": "s1"})]
    state.final_answer = "This is a long claim sentence without any citation at all here."
    result = CriticAgent().run(state)
    assert "coverage" in result.critique_notes.lower()


def test_critic_flags_unknown_source_ids() -> None:
    state = _state()
    state.sources = [SourceDocument(title="Doc", snippet="s", metadata={"source_id": "s1"})]
    state.final_answer = "This claim cites a bogus source right here for testing purposes [zzz]."
    result = CriticAgent().run(state)
    assert "unknown" in result.critique_notes.lower()


def test_supervisor_routes_researcher_first() -> None:
    state = _state()
    result = SupervisorAgent().run(state)
    assert result.next_route == "researcher"
    assert result.route_history == ["researcher"]


def test_supervisor_routes_through_full_pipeline() -> None:
    state = _state()
    state.research_notes = "notes"
    state.sources = [SourceDocument(title="Doc", snippet="s")]
    assert SupervisorAgent().run(state).next_route == "analyst"

    state.analysis_notes = "analysis"
    assert SupervisorAgent().run(state).next_route == "writer"

    state.final_answer = "answer"
    assert SupervisorAgent().run(state).next_route == "critic"

    state.critique_notes = "ok"
    assert SupervisorAgent().run(state).next_route == "done"


def test_supervisor_stops_at_max_iterations() -> None:
    state = _state()
    state.iteration = 999
    assert SupervisorAgent().run(state).next_route == "done"


def test_supervisor_gives_up_after_repeated_researcher_failures() -> None:
    state = _state()
    state.errors = ["researcher failed: x", "researcher failed: y"]
    assert SupervisorAgent().run(state).next_route == "done"
