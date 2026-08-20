"""LLM client abstraction.

Production note: agents should depend on this interface instead of importing an SDK directly.

Two providers are supported:

- ``openai``: real completions via the OpenAI SDK, used when ``OPENAI_API_KEY`` is set.
- ``offline``: a deterministic, zero-cost fallback used when no API key is configured, so the
  whole pipeline (and the offline research corpus in ``ai_agent_offline_research_corpus_v2/``)
  stays runnable without network access or billing. It performs extractive summarization over
  whatever context was placed in ``user_prompt`` rather than generative writing.
"""

import logging
import re
from dataclasses import dataclass

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from multi_agent_research_lab.core.config import get_settings

logger = logging.getLogger(__name__)

# Rough public pricing, USD per 1M tokens. Good enough for benchmark-report cost estimates.
_PRICING_PER_MILLION_TOKENS: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
}
_DEFAULT_PRICING = (0.50, 1.50)


@dataclass(frozen=True)
class LLMResponse:
    content: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


class LLMProviderError(Exception):
    """Raised when the underlying provider call fails after retries."""


def _estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    input_price, output_price = _PRICING_PER_MILLION_TOKENS.get(model, _DEFAULT_PRICING)
    return (input_tokens / 1_000_000) * input_price + (output_tokens / 1_000_000) * output_price


class LLMClient:
    """Provider-agnostic LLM client.

    Picks OpenAI when ``OPENAI_API_KEY`` is configured, otherwise falls back to a local
    offline provider so `baseline`/`multi-agent` CLI commands work without any API key.
    """

    def __init__(self) -> None:
        self._settings = get_settings()

    @property
    def is_offline(self) -> bool:
        return not self._settings.openai_api_key

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Return a model completion.

        Retries transient provider errors with exponential backoff; raises
        :class:`LLMProviderError` if all attempts fail.
        """

        if self.is_offline:
            return self._complete_offline(system_prompt, user_prompt)
        return self._complete_openai(system_prompt, user_prompt)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type(LLMProviderError),
        reraise=True,
    )
    def _complete_openai(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        try:
            from openai import APIError, APITimeoutError, OpenAI
        except ImportError as exc:  # pragma: no cover - guarded by pyproject extras
            raise LLMProviderError(
                "openai package not installed. Install with `pip install -e '.[llm]'`."
            ) from exc

        client = OpenAI(
            api_key=self._settings.openai_api_key, timeout=self._settings.timeout_seconds
        )
        try:
            response = client.chat.completions.create(
                model=self._settings.openai_model,
                temperature=0.2,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
        except (APIError, APITimeoutError) as exc:
            logger.warning("OpenAI call failed, will retry: %s", exc)
            raise LLMProviderError(str(exc)) from exc

        choice = response.choices[0].message.content or ""
        usage = response.usage
        input_tokens = usage.prompt_tokens if usage else None
        output_tokens = usage.completion_tokens if usage else None
        cost_usd = (
            _estimate_cost(self._settings.openai_model, input_tokens, output_tokens)
            if input_tokens is not None and output_tokens is not None
            else None
        )
        return LLMResponse(
            content=choice.strip(),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
        )

    def _complete_offline(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Deterministic extractive fallback: no network call, no cost.

        It takes the most information-dense sentences out of ``user_prompt`` (the caller is
        expected to embed retrieved context there) so downstream agents still receive a
        grounded, non-empty response.
        """

        content = _extractive_summary(user_prompt, max_sentences=6)
        input_tokens = _approx_token_count(system_prompt) + _approx_token_count(user_prompt)
        output_tokens = _approx_token_count(content)
        return LLMResponse(
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=0.0,
        )


def _approx_token_count(text: str) -> int:
    return max(1, len(text) // 4)


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_SCAFFOLD_PREFIXES = (
    "research question",
    "audience",
    "source snippets",
    "research notes",
    "analysis notes",
    "write ",
    "produce an analysis",
)


def _extractive_summary(text: str, max_sentences: int) -> str:
    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    sentences = [
        s
        for s in raw_sentences
        if not s.lower().startswith(_SCAFFOLD_PREFIXES) and "[source_id]" not in s
    ] or raw_sentences
    if not sentences:
        return "[offline-llm] No content available to summarize."

    # Prefer sentences that look information-dense: longer, and containing digits/citations.
    def score(sentence: str) -> float:
        length_score = min(len(sentence), 240) / 240
        signal_score = 0.3 if re.search(r"\d|\[source|\bID\b", sentence) else 0.0
        return length_score + signal_score

    ranked = sorted(sentences, key=score, reverse=True)[:max_sentences]
    ordered = [s for s in sentences if s in ranked][:max_sentences]
    return " ".join(ordered)
