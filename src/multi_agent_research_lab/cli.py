"""Command-line entrypoint for the lab starter."""

from pathlib import Path
from typing import Annotated

import typer
import yaml
from pydantic import ValidationError
from rich.console import Console
from rich.panel import Panel

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.schemas import AgentName, AgentResult, ResearchQuery
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.evaluation.benchmark import run_benchmark
from multi_agent_research_lab.evaluation.report import render_markdown_report
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from multi_agent_research_lab.observability.logging import configure_logging
from multi_agent_research_lab.observability.tracing import export_trace_json
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.services.search_client import SearchClient
from multi_agent_research_lab.services.storage import LocalArtifactStore

app = typer.Typer(help="Multi-Agent Research Lab starter CLI")
console = Console()

_BASELINE_SYSTEM_PROMPT = (
    "You are a single generalist research assistant. Given source snippets, research, analyze, "
    "and write the final answer yourself in one pass. Cite sources with [source_id]."
)


def _init() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)


def _parse_query(query: str) -> ResearchQuery:
    try:
        return ResearchQuery(query=query)
    except ValidationError as exc:
        console.print(
            Panel.fit(
                f"Invalid query: {exc.errors()[0]['msg']}",
                title="Input Error",
                style="red",
            )
        )
        raise typer.Exit(code=1) from exc


def run_baseline(query: str) -> ResearchState:
    """Single-agent baseline: one agent does search + analysis + writing in one LLM call."""

    state = ResearchState(request=_parse_query(query))
    search_client = SearchClient()
    llm_client = LLMClient()

    sources = search_client.search(state.request.query, max_results=state.request.max_sources)
    state.sources = sources
    if not sources:
        state.errors.append("baseline failed: no sources found")
        return state

    context = "\n\n".join(
        f"[{doc.metadata.get('source_id', idx)}] {doc.title}\n{doc.snippet}"
        for idx, doc in enumerate(sources)
    )
    user_prompt = (
        f"Research question: {state.request.query}\n"
        f"Audience: {state.request.audience}\n\n"
        f"Source snippets:\n{context}\n\n"
        "Write the final answer now."
    )
    try:
        response = llm_client.complete(_BASELINE_SYSTEM_PROMPT, user_prompt)
    except Exception as exc:  # noqa: BLE001
        state.errors.append(f"baseline failed: {exc}")
        return state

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
    return state


def run_multi_agent(query: str) -> ResearchState:
    state = ResearchState(request=_parse_query(query))
    return MultiAgentWorkflow().run(state)


@app.command()
def baseline(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
) -> None:
    """Run the single-agent baseline."""

    _init()
    state = run_baseline(query)
    if state.errors:
        console.print(Panel.fit("\n".join(state.errors), title="Baseline Errors", style="red"))
        raise typer.Exit(code=1)
    console.print(Panel.fit(state.final_answer or "", title="Single-Agent Baseline"))


@app.command("multi-agent")
def multi_agent(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
) -> None:
    """Run the multi-agent workflow."""

    _init()
    result = run_multi_agent(query)
    trace_path = export_trace_json(result.trace, Path("reports") / "trace_latest.json")
    console.print(result.model_dump_json(indent=2))
    console.print(Panel.fit(f"Trace written to {trace_path}", style="cyan"))


@app.command()
def benchmark(
    config_path: Annotated[
        str, typer.Option("--config", "-c", help="Path to lab config YAML")
    ] = "configs/lab_default.yaml",
    output: Annotated[
        str, typer.Option("--output", "-o", help="Relative path under reports/")
    ] = "benchmark_report.md",
) -> None:
    """Run baseline vs multi-agent over the configured queries and write a report."""

    _init()
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    queries: list[str] = config.get("benchmark", {}).get("queries", [])
    if not queries:
        console.print(Panel.fit("No benchmark queries configured.", style="red"))
        raise typer.Exit(code=1)

    metrics = []
    for idx, query in enumerate(queries):
        console.print(f"[bold]Query {idx + 1}/{len(queries)}[/bold]: {query}")
        _, baseline_metrics = run_benchmark(f"baseline-{idx + 1}", query, run_baseline)
        _, multi_metrics = run_benchmark(f"multi-agent-{idx + 1}", query, run_multi_agent)
        metrics.extend([baseline_metrics, multi_metrics])

    report = render_markdown_report(metrics)
    path = LocalArtifactStore().write_text(output, report)
    console.print(Panel.fit(f"Report written to {path}", title="Benchmark Complete"))
    console.print(report)


if __name__ == "__main__":
    app()
