"""Critic agent: validates the final answer without calling an LLM.

Checks are cheap and deterministic on purpose: citation coverage and citation-id validity are
the two failure modes most worth catching before a report ships (see
`evaluation/benchmark.py::_citation_coverage`).
"""

import re

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import trace_span

_CITATION_RE = re.compile(r"\[([A-Za-z0-9_.\-]+)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class CriticAgent(BaseAgent):
    """Fact-checks citation coverage and flags unknown citation ids."""

    name = "critic"

    def run(self, state: ResearchState) -> ResearchState:
        """Validate final answer and append findings."""

        with trace_span("critic.run", {}) as span:
            findings: list[str] = []

            if not state.final_answer:
                findings.append("No final_answer to review.")
            else:
                known_ids = {
                    str(doc.metadata.get("source_id"))
                    for doc in state.sources
                    if doc.metadata.get("source_id") is not None
                }
                sentences = [s for s in _SENTENCE_SPLIT_RE.split(state.final_answer) if s.strip()]
                claim_sentences = [s for s in sentences if len(s.split()) > 4]
                cited_sentences = [s for s in claim_sentences if _CITATION_RE.search(s)]
                coverage = len(cited_sentences) / len(claim_sentences) if claim_sentences else 0.0

                unknown_ids = {
                    cid for s in sentences for cid in _CITATION_RE.findall(s)
                } - known_ids
                if unknown_ids:
                    findings.append(
                        f"Citations referencing unknown source ids: {sorted(unknown_ids)}"
                    )
                if coverage < 0.5:
                    findings.append(
                        f"Low citation coverage: {coverage:.0%} of substantive sentences "
                        "cite a source."
                    )
                if not findings:
                    findings.append(f"Citation coverage OK ({coverage:.0%}); no unknown ids.")

            critique = "\n".join(f"- {f}" for f in findings)
            state.critique_notes = critique
            state.agent_results.append(
                AgentResult(agent=AgentName.CRITIC, content=critique, metadata={})
            )
            span["attributes"]["findings"] = len(findings)

        state.add_trace_event(
            span["name"], {**span["attributes"], "duration_seconds": span["duration_seconds"]}
        )
        return state
