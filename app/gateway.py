"""LLM gateway: one interface for Google Gemini and Groq, with telemetry."""
from __future__ import annotations

import json
import re
import time
from typing import Any, Optional, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.telemetry import record_llm_call

PROVIDERS: dict[str, str] = {"gemini": "Google Gemini", "groq": "Groq"}
T = TypeVar("T", bound=BaseModel)


class GatewayError(RuntimeError):
    """Any provider, configuration or parsing failure."""


class GatewayAuthError(GatewayError):
    """Bad/missing API key or unknown model: retrying or degrading will not help."""


def _content_to_text(content: Any) -> str:
    """Normalise LangChain message content (str or list of parts) to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
        return "".join(parts)
    return str(content)


def strip_code_fences(text: str) -> str:
    """Remove a surrounding Markdown code fence, if any."""
    match = re.search(r"```[a-zA-Z]*\s*\n(.*?)```", text, re.S)
    return (match.group(1) if match else text).strip()


def extract_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating fences and chatter."""
    cleaned = strip_code_fences(text)
    for candidate in (cleaned, cleaned[cleaned.find("{"): cleaned.rfind("}") + 1]):
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, ValueError):
            continue
    raise GatewayError("Model did not return valid JSON.")


class LLMGateway:
    """Resolves provider / model / key and exposes `complete()` and `complete_model()`."""

    MAX_ATTEMPTS = 3

    def __init__(
        self,
        settings: Settings,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.provider = (provider or settings.llm_provider).lower()
        if self.provider not in PROVIDERS:
            raise GatewayError(f"Unknown provider '{self.provider}'. Use one of: {', '.join(PROVIDERS)}.")
        if self.provider == "gemini":
            self.model = model or settings.gemini_model
            self.api_key = api_key or settings.gemini_api_key
        else:
            self.model = model or settings.groq_model
            self.api_key = api_key or settings.groq_api_key
        self.temperature = settings.temperature
        self._llm: Any = None

    @property
    def label(self) -> str:
        return f"{PROVIDERS[self.provider]} · {self.model}"

    @property
    def has_key(self) -> bool:
        return bool(self.api_key)

    def _client(self) -> Any:
        if self._llm is not None:
            return self._llm
        if not self.has_key:
            raise GatewayAuthError(f"No API key configured for {PROVIDERS[self.provider]}.")
        try:
            if self.provider == "gemini":
                from langchain_google_genai import ChatGoogleGenerativeAI

                self._llm = ChatGoogleGenerativeAI(
                    model=self.model, google_api_key=self.api_key, temperature=self.temperature
                )
            else:
                from langchain_groq import ChatGroq

                self._llm = ChatGroq(model=self.model, api_key=self.api_key, temperature=self.temperature)
        except ImportError as exc:
            raise GatewayError(f"Provider package missing: {exc}") from exc
        return self._llm

    @staticmethod
    def _is_transient(exc: Exception) -> bool:
        text = str(exc).lower()
        return any(k in text for k in ("429", "rate", "timeout", "temporarily", "503", "overloaded", "unavailable"))

    @staticmethod
    def _explain(exc: Exception) -> GatewayError:
        text = str(exc)
        low = text.lower()
        if "model_not_found" in low or ("404" in low and "model" in low):
            return GatewayAuthError("That model doesn't exist or your key has no access to it. Pick another model in the sidebar.")
        if any(k in low for k in ("api key", "api_key", "401", "403", "permission", "unauthorized")):
            return GatewayAuthError("The provider rejected the API key. Check the key and model name.")
        if "429" in low or "rate" in low or "quota" in low:
            return GatewayError("The provider rate limit or quota was reached. Try again shortly.")
        return GatewayError(f"LLM call failed: {text[:300]}")

    def complete(self, system: str, user: str) -> str:
        """Send a system + user prompt and return the text reply."""
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = self._client()
        messages = [SystemMessage(content=system), HumanMessage(content=user)]
        last: Optional[Exception] = None
        for attempt in range(self.MAX_ATTEMPTS):
            started = time.perf_counter()
            try:
                reply = llm.invoke(messages)
                usage = getattr(reply, "usage_metadata", None) or {}
                record_llm_call(
                    provider=self.provider,
                    model=self.model,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    tokens_in=int(usage.get("input_tokens", 0)),
                    tokens_out=int(usage.get("output_tokens", 0)),
                )
                return _content_to_text(reply.content).strip()
            except Exception as exc:  # provider SDKs raise many exception types
                last = exc
                if not self._is_transient(exc) or attempt == self.MAX_ATTEMPTS - 1:
                    break
                time.sleep(1.5 * (attempt + 1))
        raise self._explain(last)  # type: ignore[arg-type]

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        return extract_json(self.complete(system, user))

    def complete_model(self, system: str, user: str, model_cls: type[T]) -> T:
        """Get a reply validated by a Pydantic model, with one automatic repair attempt."""
        try:
            return model_cls.model_validate(extract_json(self.complete(system, user)))
        except (GatewayAuthError, KeyboardInterrupt):
            raise
        except (GatewayError, ValidationError) as first:
            repair = (
                f"{user}\n\nYour previous reply was invalid ({str(first)[:200]}). "
                "Reply with ONLY a valid JSON object that follows the requested schema."
            )
            try:
                return model_cls.model_validate(extract_json(self.complete(system, repair)))
            except GatewayAuthError:
                raise
            except (GatewayError, ValidationError) as exc:
                raise GatewayError(f"Model returned invalid structured output: {str(exc)[:200]}") from exc
