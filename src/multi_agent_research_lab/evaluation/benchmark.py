"""Benchmark: measures latency, cost, citation coverage, and failure rate."""

import re
from collections.abc import Callable
from time import perf_counter

from multi_agent_research_lab.core.schemas import BenchmarkMetrics, ResearchQuery
from multi_agent_research_lab.core.state import ResearchState

Runner = Callable[[str], ResearchState]

_CITATION_RE = re.compile(r"\[([A-Za-z0-9_.\-]+)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _citation_coverage(state: ResearchState) -> float | None:
    if not state.final_answer:
        return None
    sentences = [s for s in _SENTENCE_SPLIT_RE.split(state.final_answer) if len(s.split()) > 4]
    if not sentences:
        return None
    cited = sum(1 for s in sentences if _CITATION_RE.search(s))
    return cited / len(sentences)


def _estimated_cost(state: ResearchState) -> float | None:
    costs = [
        float(cost)
        for result in state.agent_results
        if (cost := result.metadata.get("cost_usd")) is not None
    ]
    return sum(costs) if costs else None


def _quality_score(state: ResearchState) -> float | None:
    """0-10 heuristic: rewards a complete answer with high citation coverage and no errors."""

    if not state.final_answer:
        return 0.0
    coverage = _citation_coverage(state) or 0.0
    score = 6.0 + coverage * 4.0
    score -= min(len(state.errors), 3) * 1.0
    return max(0.0, min(10.0, score))


def run_benchmark(
    run_name: str, query: str, runner: Runner
) -> tuple[ResearchState, BenchmarkMetrics]:
    """Run `runner(query)` once and compute latency, cost, quality, and coverage metrics."""

    started = perf_counter()
    failed = False
    try:
        state = runner(query)
    except Exception as exc:  # noqa: BLE001 - benchmark must not crash on a single failing run
        latency = perf_counter() - started
        empty_state = ResearchState(request=ResearchQuery(query=query))
        empty_state.errors.append(str(exc))
        metrics = BenchmarkMetrics(
            run_name=run_name,
            latency_seconds=latency,
            failure_rate=1.0,
            notes=f"runner raised: {exc}",
        )
        return empty_state, metrics
    latency = perf_counter() - started

    failed = not state.final_answer or bool(state.errors)
    metrics = BenchmarkMetrics(
        run_name=run_name,
        latency_seconds=latency,
        estimated_cost_usd=_estimated_cost(state),
        quality_score=_quality_score(state),
        citation_coverage=_citation_coverage(state),
        failure_rate=1.0 if failed else 0.0,
        notes=f"{len(state.errors)} error(s)" if state.errors else "",
    )
    return state, metrics
