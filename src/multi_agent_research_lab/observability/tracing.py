"""Tracing hooks.

This file intentionally avoids binding to one provider. `trace_span` is a minimal local JSON
span recorder; swap it for LangSmith/Langfuse/OpenTelemetry spans by keeping the same context
manager interface (yield a dict, callers read `state.trace` either way).
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import Any


@contextmanager
def trace_span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
    """Minimal span context: measures duration and lets the caller attach attributes."""

    started = perf_counter()
    span: dict[str, Any] = {"name": name, "attributes": attributes or {}, "duration_seconds": None}
    try:
        yield span
    finally:
        span["duration_seconds"] = perf_counter() - started


def export_trace_json(trace: list[dict[str, Any]], path: Path) -> Path:
    """Write a state's accumulated trace events to a JSON file for later inspection."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace, indent=2, default=str), encoding="utf-8")
    return path
