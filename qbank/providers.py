"""Thin wrappers over the Groq, Claude and OpenAI APIs: prompt in, validated object out."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from .models import Limits

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODELS = {
    "Groq": "openai/gpt-oss-120b",  # an open model that Groq hosts; it does not use OpenAI's API
    "Claude": "claude-opus-5-6",
    "OpenAI": "gpt-6.3-astra",
}
KEY_VARIABLES = {"Groq": "GROQ_API_KEY", "Claude": "ANTHROPIC_API_KEY", "OpenAI": "OPENAI_API_KEY"}
MAX_OUTPUT_TOKENS = 16000
GROQ_URL = "https://api.groq.com/openai/v1"

# Requests left on the Groq key, from the latest reply. Shared by all users, like the key itself.
groq_usage: dict[str, str] = {}


class ProviderError(RuntimeError):
    """A failed call. `fatal` means that retrying with the same settings cannot help."""

    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


class Provider(Protocol):
    limits: Limits

    def ask(self, system: str, prompt: str, schema: type[T]) -> T: ...


def make_provider(name: str, api_key: str = "", model: str = "") -> Provider:
    key = api_key.strip() or os.environ.get(KEY_VARIABLES[name], "")
    if not key:
        raise ProviderError(
            f"No {name} API key. Set {KEY_VARIABLES[name]} on the server and restart the app.", fatal=True
        )
    cls = {"Groq": GroqProvider, "Claude": ClaudeProvider, "OpenAI": OpenAIProvider}[name]
    return cls(key, model.strip() or DEFAULT_MODELS[name])


def _explain(sdk, exc: Exception, name: str, model: str) -> ProviderError:
    """Both SDKs share these exception names; most specific first."""
    if isinstance(exc, (sdk.AuthenticationError, sdk.PermissionDeniedError)):
        return ProviderError(f"{name} rejected the API key.", fatal=True)
    if isinstance(exc, sdk.NotFoundError):
        return ProviderError(f"{name} has no model called '{model}' for this key.", fatal=True)
    if isinstance(exc, sdk.RateLimitError):
        return ProviderError(f"{name} rate limit or quota reached. Check your plan or try later.")
    if getattr(exc, "code", None) == "json_validate_failed":  # Groq: a retry often works
        return ProviderError(f"{name} returned an incomplete answer.")
    if isinstance(exc, sdk.BadRequestError):
        return ProviderError(f"{name} rejected the request: {exc.message}", fatal=True)
    if isinstance(exc, sdk.APIStatusError) and exc.status_code == 413:
        return ProviderError(f"The request was too large for your {name} plan.")
    if isinstance(exc, sdk.APIStatusError):
        return ProviderError(f"{name} returned an error (HTTP {exc.status_code}).")
    return ProviderError(f"Could not reach {name}. Check your internet connection.")


class ClaudeProvider:
    limits = Limits()

    def __init__(self, api_key: str, model: str):
        import anthropic

        self._sdk, self._model = anthropic, model
        self._client = anthropic.Anthropic(api_key=api_key)

    def ask(self, system: str, prompt: str, schema: type[T]) -> T:
        extra = {}
        if self._model in ("claude-opus-5-6", "claude-sonnet-5-6"):
            # If a safety classifier declines, let the API retry on a fallback model.
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        try:
            response = self._client.beta.messages.parse(
                model=self._model,
                max_tokens=MAX_OUTPUT_TOKENS,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_format=schema,
                **extra,
            )
        except self._sdk.APIError as exc:
            raise _explain(self._sdk, exc, "Claude", self._model) from exc
        except ValidationError as exc:
            raise ProviderError("Claude returned an incomplete answer.") from exc
        if response.stop_reason != "end_turn" or response.parsed_output is None:
            raise ProviderError(f"Claude returned no usable answer ({response.stop_reason}).")
        return response.parsed_output


def _record_groq_usage(response) -> None:
    """Runs after every Groq reply, including errors, and copies the allowance from its headers."""
    names = {"left": "remaining-requests", "limit": "limit-requests", "full_in": "reset-requests"}
    values = {key: response.headers.get(f"x-ratelimit-{name}") for key, name in names.items()}
    if all(values.values()):
        groq_usage.update(values, time=datetime.now().strftime("%H:%M"))


class GroqProvider:
    """Groq speaks the OpenAI chat format, so the OpenAI SDK is pointed at Groq's address.

    Sized for the free plan (8,000 tokens a minute, prompt and reply together): small requests,
    one at a time. When the minute's allowance runs out Groq says how long to wait, and the SDK
    waits and retries.
    """

    limits = Limits(batch_size=4, max_section=5000, workers=1, spread=False)
    max_output_tokens = 3500

    def __init__(self, api_key: str, model: str):
        import openai

        self._sdk, self._model = openai, model
        self._client = openai.OpenAI(
            api_key=api_key, base_url=GROQ_URL, max_retries=5,
            http_client=openai.DefaultHttpxClient(event_hooks={"response": [_record_groq_usage]}),
        )

    def check_usage(self) -> None:
        """Send the smallest possible request, only so that Groq reports what is left."""
        try:
            self._client.with_options(max_retries=0, timeout=10).chat.completions.create(
                model=self._model, messages=[{"role": "user", "content": "Hi"}], max_completion_tokens=1,
            )
        except self._sdk.APIError:
            pass  # only the display is affected; generating questions reports the real error

    def ask(self, system: str, prompt: str, schema: type[T]) -> T:
        extra = {"reasoning_effort": "low"} if "gpt-oss" in self._model else {}
        try:
            response = self._client.chat.completions.parse(
                model=self._model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                response_format=schema,
                max_completion_tokens=self.max_output_tokens,
                **extra,
            )
        except self._sdk.APIError as exc:
            raise _explain(self._sdk, exc, "Groq", self._model) from exc
        except (ValidationError, self._sdk.LengthFinishReasonError) as exc:
            raise ProviderError("Groq returned an incomplete answer.") from exc
        parsed = response.choices[0].message.parsed
        if parsed is None:
            raise ProviderError("Groq returned no usable answer.")
        return parsed


class OpenAIProvider:
    limits = Limits()

    def __init__(self, api_key: str, model: str):
        import openai

        self._sdk, self._model = openai, model
        self._client = openai.OpenAI(api_key=api_key)

    def ask(self, system: str, prompt: str, schema: type[T]) -> T:
        try:
            response = self._client.responses.parse(
                model=self._model,
                instructions=system,
                input=prompt,
                text_format=schema,
                max_output_tokens=MAX_OUTPUT_TOKENS,
                store=False,
            )
        except self._sdk.APIError as exc:
            raise _explain(self._sdk, exc, "OpenAI", self._model) from exc
        except ValidationError as exc:
            raise ProviderError("OpenAI returned an incomplete answer.") from exc
        if response.output_parsed is None:
            raise ProviderError(f"OpenAI returned no usable answer ({response.status}).")
        return response.output_parsed
