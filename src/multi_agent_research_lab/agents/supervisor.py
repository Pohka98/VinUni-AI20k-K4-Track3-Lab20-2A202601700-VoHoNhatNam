"""Supervisor / router.

Routing policy (checked in order):

1. Hard stop once `max_iterations` is reached, whatever state we're in — the guardrail that
   keeps the graph from running forever.
2. If a worker has already failed twice for the current stage, stop instead of retrying a
   third time (bounded retry + fallback to a "done, but incomplete" state).
3. Otherwise route to the first stage whose output is still missing: researcher -> analyst ->
   writer -> critic -> done.
"""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import trace_span

MAX_RETRIES_PER_STAGE = 2


def _failure_count(state: ResearchState, agent_name: str) -> int:
    return sum(1 for err in state.errors if err.startswith(f"{agent_name} failed"))


class SupervisorAgent(BaseAgent):
    """Decides which worker should run next and when to stop."""

    name = "supervisor"

    def run(self, state: ResearchState) -> ResearchState:
        """Update `state.next_route` (and `state.route_history`) with the next route."""

        settings = get_settings()

        def _next_or_done(stage: str, agent_name: str) -> str:
            return "done" if _failure_count(state, agent_name) >= MAX_RETRIES_PER_STAGE else stage

        if state.iteration >= settings.max_iterations:
            next_route = "done"
        elif not state.research_notes or not state.sources:
            next_route = _next_or_done("researcher", "researcher")
        elif not state.analysis_notes:
            next_route = _next_or_done("analyst", "analyst")
        elif not state.final_answer:
            next_route = _next_or_done("writer", "writer")
        elif state.critique_notes is None:
            next_route = "critic"
        else:
            next_route = "done"

        attrs = {"next_route": next_route, "iteration": state.iteration}
        with trace_span("supervisor.run", attrs) as span:
            state.next_route = next_route
            state.record_route(next_route)

        state.add_trace_event(
            span["name"], {**span["attributes"], "duration_seconds": span["duration_seconds"]}
        )
        return state
