"""Benchmark report rendering."""

from multi_agent_research_lab.core.schemas import BenchmarkMetrics


def render_markdown_report(metrics: list[BenchmarkMetrics]) -> str:
    """Render benchmark metrics to a markdown table plus a short comparison summary."""

    lines = [
        "# Benchmark Report",
        "",
        "| Run | Latency (s) | Cost (USD) | Quality | Citation cov. | Failure rate | Notes |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for item in metrics:
        cost = "" if item.estimated_cost_usd is None else f"{item.estimated_cost_usd:.4f}"
        quality = "" if item.quality_score is None else f"{item.quality_score:.1f}"
        citation = "" if item.citation_coverage is None else f"{item.citation_coverage:.0%}"
        failure = "" if item.failure_rate is None else f"{item.failure_rate:.0%}"
        lines.append(
            f"| {item.run_name} | {item.latency_seconds:.2f} | {cost} | {quality} "
            f"| {citation} | {failure} | {item.notes} |"
        )

    lines.extend(["", "## Summary", ""])
    scored = [m for m in metrics if m.quality_score is not None]
    if len(metrics) >= 2 and scored:
        best_quality = max(scored, key=lambda m: m.quality_score or 0)
        fastest = min(metrics, key=lambda m: m.latency_seconds)
        lines.append(
            f"- Highest quality: **{best_quality.run_name}** ({best_quality.quality_score:.1f}/10)."
        )
        lines.append(f"- Fastest: **{fastest.run_name}** ({fastest.latency_seconds:.2f}s).")
        if len(metrics) == 2:
            a, b = metrics[0], metrics[1]
            delta_s = b.latency_seconds - a.latency_seconds
            lines.append(f"- Latency delta ({b.run_name} vs {a.run_name}): {delta_s:+.2f}s.")
    else:
        lines.append("- Not enough runs to compare; run at least two variants.")

    return "\n".join(lines) + "\n"
