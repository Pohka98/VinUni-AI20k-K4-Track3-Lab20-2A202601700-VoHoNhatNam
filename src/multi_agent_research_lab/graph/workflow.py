"""LangGraph workflow: Supervisor routes to Researcher, Analyst, Writer, Critic."""

import logging
from collections.abc import Callable

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from multi_agent_research_lab.agents.analyst import AnalystAgent
from multi_agent_research_lab.agents.critic import CriticAgent
from multi_agent_research_lab.agents.researcher import ResearcherAgent
from multi_agent_research_lab.agents.supervisor import SupervisorAgent
from multi_agent_research_lab.agents.writer import WriterAgent
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.state import ResearchState

logger = logging.getLogger(__name__)

_ROUTES = ("researcher", "analyst", "writer", "critic")


class MultiAgentWorkflow:
    """Builds and runs the multi-agent graph.

    Keep orchestration here; keep agent internals in `agents/`.
    """

    def __init__(self) -> None:
        self._supervisor = SupervisorAgent()
        self._researcher = ResearcherAgent()
        self._analyst = AnalystAgent()
        self._writer = WriterAgent()
        self._critic = CriticAgent()
        self._graph = self.build()

    def build(self) -> CompiledStateGraph:  # type: ignore[type-arg]
        """Create the LangGraph graph: supervisor fans out to workers and loops back."""

        graph: StateGraph[ResearchState] = StateGraph(ResearchState)

        # langgraph's node-callable overloads don't resolve our node signature precisely enough
        # for mypy --strict; the runtime contract (state in, state out) is covered by tests.
        graph.add_node("supervisor", self._supervisor.run)
        graph.add_node("researcher", self._run_worker(self._researcher))  # type: ignore[arg-type]
        graph.add_node("analyst", self._run_worker(self._analyst))  # type: ignore[arg-type]
        graph.add_node("writer", self._run_worker(self._writer))  # type: ignore[arg-type]
        graph.add_node("critic", self._run_worker(self._critic))  # type: ignore[arg-type]

        graph.set_entry_point("supervisor")
        for route in _ROUTES:
            graph.add_edge(route, "supervisor")

        graph.add_conditional_edges(
            "supervisor",
            lambda state: state.next_route,
            {**{route: route for route in _ROUTES}, "done": END},
        )

        return graph.compile()

    @staticmethod
    def _run_worker(
        agent: ResearcherAgent | AnalystAgent | WriterAgent | CriticAgent,
    ) -> Callable[[ResearchState], ResearchState]:
        """Wrap an agent so a failed stage doesn't crash the graph.

        The agent already records the failure in `state.errors`; the supervisor's bounded
        retry/fallback policy (see `agents/supervisor.py`) decides what happens next.
        """

        def _node(state: ResearchState) -> ResearchState:
            try:
                return agent.run(state)
            except AgentExecutionError as exc:
                logger.warning("%s stage failed: %s", agent.name, exc)
                return state

        return _node

    def run(self, state: ResearchState) -> ResearchState:
        """Execute the graph and return final state."""

        result = self._graph.invoke(state, config={"recursion_limit": 100})
        return ResearchState.model_validate(result)
