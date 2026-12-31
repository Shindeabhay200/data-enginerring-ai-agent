"""Gemini API client wrapper using the official google-genai SDK.

Model Configuration:
    The active Gemini model is controlled by the ``GEMINI_MODEL`` environment
    variable and defaults to ``gemini-3.6-flash`` (a currently supported Flash
    model in the Gemini API; earlier ``gemini-2.5-flash`` / ``gemini-3.5-flash``
    aliases are deprecated and automatically rerouted).

    To switch models without editing code, update ``GEMINI_MODEL`` in ``.env``
    or export it in your shell:

        GEMINI_MODEL=gemini-3.6-flash

    Credentials are read strictly from ``GEMINI_API_KEY`` and are never
    hardcoded or written to logs.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from dotenv import load_dotenv
from google import genai

logger = logging.getLogger(__name__)

# Currently supported default Gemini model; override via GEMINI_MODEL env var.
DEFAULT_MODEL = "gemini-3.6-flash"
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_DELAY_SECONDS = 1.0


class GeminiClientError(Exception):
    """Base exception for Gemini client errors."""


class ConfigurationError(GeminiClientError):
    """Raised when required Gemini configuration or API keys are missing or invalid."""


class LLMAPIError(GeminiClientError):
    """Raised when a call to the Gemini API fails or returns an invalid response."""


def load_env_config() -> None:
    """Load environment variables from a local .env file if present."""
    load_dotenv(override=False)


def get_configured_model(default: str = DEFAULT_MODEL) -> str:
    """Return the configured Gemini model name from GEMINI_MODEL (or default)."""
    load_env_config()
    model = os.getenv("GEMINI_MODEL", "").strip()
    if model:
        logger.debug("Using GEMINI_MODEL from environment: %s", model)
        return model
    logger.debug("GEMINI_MODEL not set; falling back to default model: %s", default)
    return default


def is_api_key_configured() -> bool:
    """Return True if GEMINI_API_KEY is present and non-empty in the environment."""
    load_env_config()
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def _sanitize_error_message(message: str, api_key: str | None) -> str:
    """Ensure accidental API key substrings are redacted from logs and errors."""
    if api_key and api_key in message:
        return message.replace(api_key, "[REDACTED]")
    return message


class GeminiClient:
    """Thin, testable wrapper around the google-genai SDK client.

    API keys are loaded strictly from the GEMINI_API_KEY environment variable
    (or injected explicitly at runtime) and are never hardcoded or logged.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_delay_seconds: float = DEFAULT_RETRY_DELAY_SECONDS,
        client: Any | None = None,
    ) -> None:
        load_env_config()
        resolved_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        if client is None and not resolved_key:
            logger.error("GEMINI_API_KEY is missing from environment variables.")
            raise ConfigurationError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your Gemini API key."
            )

        self._api_key = resolved_key
        resolved_model = (model if model is not None else get_configured_model()).strip()
        if not resolved_model:
            raise ConfigurationError("Gemini model name must not be empty.")
        self.model = resolved_model
        self.max_retries = max(0, max_retries)
        self.retry_delay_seconds = max(0.0, retry_delay_seconds)

        if client is not None:
            self._client = client
            logger.debug("Initialized GeminiClient with injected SDK client (model=%s).", self.model)
        else:
            try:
                self._client = genai.Client(api_key=resolved_key)
                logger.info("Initialized google-genai Client successfully (model=%s).", self.model)
            except Exception as exc:
                safe_msg = _sanitize_error_message(str(exc), self._api_key)
                logger.exception("Failed to initialize google-genai Client: %s", safe_msg)
                raise ConfigurationError(f"Failed to initialize Gemini client: {safe_msg}") from exc

    def _call_model(self, prompt: str, system_instruction: str, model_name: str) -> str:
        """Invoke Gemini using the Interactions API (with GenerateContent fallback)."""
        if hasattr(self._client, "interactions"):
            interaction = self._client.interactions.create(
                model=model_name,
                system_instruction=system_instruction,
                input=prompt,
            )
            text = getattr(interaction, "output_text", None)
            if isinstance(text, str) and text.strip():
                return text.strip()
            raise LLMAPIError("Gemini returned an empty response from the Interactions API.")

        # Fallback for older google-genai SDK builds lacking client.interactions.
        from google.genai import types

        response = self._client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system_instruction),
        )
        text = getattr(response, "text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()
        raise LLMAPIError("Gemini returned an empty response.")

    def generate(
        self,
        prompt: str,
        system_instruction: str = "",
        model: str | None = None,
    ) -> str:
        """Generate a text response from Gemini with retry and error wrapping.

        Args:
            prompt: User prompt text sent to the model.
            system_instruction: System-level guidance for the model.
            model: Optional model override for this request.

        Returns:
            Non-empty response text from Gemini.

        Raises:
            ValueError: If prompt is empty or whitespace-only.
            LLMAPIError: If the API call fails after retries or returns empty text.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        model_name = (model or self.model).strip()
        if not model_name:
            raise ConfigurationError("Gemini model name must not be empty.")

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                logger.info(
                    "Calling Gemini model=%s attempt=%d/%d prompt_chars=%d",
                    model_name,
                    attempt + 1,
                    self.max_retries + 1,
                    len(prompt),
                )
                return self._call_model(
                    prompt=prompt.strip(),
                    system_instruction=system_instruction.strip(),
                    model_name=model_name,
                )
            except LLMAPIError as exc:
                last_error = exc
                logger.warning("Gemini returned invalid/empty response on attempt %d: %s", attempt + 1, exc)
                break
            except Exception as exc:
                last_error = exc
                safe_msg = _sanitize_error_message(str(exc), self._api_key)
                logger.warning(
                    "Gemini API call failed on attempt %d/%d: %s",
                    attempt + 1,
                    self.max_retries + 1,
                    safe_msg,
                )
                if attempt < self.max_retries and self.retry_delay_seconds > 0:
                    time.sleep(self.retry_delay_seconds * (2**attempt))

        safe_msg = _sanitize_error_message(str(last_error), self._api_key)
        raise LLMAPIError(f"Gemini API request failed: {safe_msg}") from last_error


_default_client: GeminiClient | None = None
_default_client_signature: tuple[str, str] | None = None


def _get_default_client() -> GeminiClient:
    """Return a cached GeminiClient, reinitializing if env key or model changes."""
    global _default_client, _default_client_signature
    load_env_config()
    current_key = os.getenv("GEMINI_API_KEY", "").strip()
    current_model = get_configured_model()
    signature = (current_key, current_model)

    if _default_client is None or _default_client_signature != signature:
        _default_client = GeminiClient(api_key=current_key, model=current_model)
        _default_client_signature = signature
    return _default_client


def generate_response(prompt: str) -> str:
    """Generate a text response from Gemini using environment configuration.

    Reads ``GEMINI_API_KEY`` and ``GEMINI_MODEL`` from environment variables
    (loading ``.env`` if present), initializes the ``google-genai`` client, and
    returns the generated text.

    To change the model, set ``GEMINI_MODEL`` in ``.env`` or your shell
    environment (defaults to ``gemini-3.6-flash``).

    Args:
        prompt: The text prompt to send to Gemini.

    Returns:
        The generated text response.

    Raises:
        ValueError: If ``prompt`` is empty or whitespace-only.
        ConfigurationError: If ``GEMINI_API_KEY`` is missing or client init fails.
        LLMAPIError: If the Gemini API request fails or returns empty text.
    """
    client = _get_default_client()
    return client.generate(prompt=prompt)
