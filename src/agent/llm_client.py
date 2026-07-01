"""Provider-agnostic chat-model factory.

Selected by env vars so the same agent code runs against Azure OpenAI, any
OpenAI-compatible endpoint (incl. local Ollama), or a deterministic mock.

* ``LLM_MODE=mock``  -> no model is created; the graph finalizes deterministically
  (whole pipeline runs with zero credentials — used for demos and tests).
* ``LLM_MODE=live``  -> a real chat model is created from ``LLM_PROVIDER``.
"""

from __future__ import annotations

import os


def get_mode() -> str:
    # Default to mock so a fresh clone runs end-to-end with zero credentials.
    return os.getenv("LLM_MODE", "mock").strip().lower()


def is_mock() -> bool:
    return get_mode() == "mock"


def _is_reasoning_model(name: str) -> bool:
    """gpt-5.x (except gpt-5-chat) and o-series are reasoning models."""
    n = (name or "").lower()
    if "chat" in n:  # gpt-5-chat is a standard (non-reasoning) chat model
        return False
    return n.startswith(("o1", "o3", "o4")) or n.startswith("gpt-5")


def _reasoning_effort() -> str:
    return (os.getenv("AZURE_OPENAI_REASONING_EFFORT")
            or os.getenv("LLM_REASONING_EFFORT") or "").strip()


def get_chat_model():
    """Return a LangChain chat model for the configured provider (live mode only)."""
    provider = os.getenv("LLM_PROVIDER", "azure").strip().lower()
    temperature = float(os.getenv("LLM_TEMPERATURE", "0"))

    if provider == "azure":
        from langchain_openai import AzureChatOpenAI

        missing = [k for k in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY") if not os.getenv(k)]
        if missing:
            raise RuntimeError(
                f"Azure OpenAI env vars missing: {', '.join(missing)}. "
                f"Set them in .env, or run with LLM_MODE=mock for a no-credential run."
            )
        deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.4")
        effort = _reasoning_effort()
        kwargs = dict(
            azure_deployment=deployment,
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2025-03-01-preview"),
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
        )
        if effort:
            kwargs["reasoning_effort"] = effort  # e.g. minimal | low | medium | high
        # Reasoning models (gpt-5.x with an effort level, o-series) reject `temperature`;
        # only send it for standard models or when reasoning is explicitly disabled ('none').
        if _is_reasoning_model(deployment) and effort.lower() != "none":
            pass  # omit temperature
        else:
            kwargs["temperature"] = temperature
        return AzureChatOpenAI(**kwargs)

    if provider in ("openai", "local"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            base_url=os.getenv("LLM_BASE_URL") or None,
            api_key=os.getenv("LLM_API_KEY", "not-needed"),
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            temperature=temperature,
        )

    raise ValueError(f"Unknown LLM_PROVIDER: {provider!r} (use azure | openai | local)")


def describe_config() -> str:
    """Short human-readable description of the active LLM configuration."""
    if is_mock():
        return "mock (deterministic, no credentials)"
    provider = os.getenv("LLM_PROVIDER", "azure").strip().lower()
    if provider == "azure":
        dep = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5.4")
        effort = _reasoning_effort()
        return f"azure:{dep}" + (f" (reasoning_effort={effort})" if effort else "")
    return f"{provider}:{os.getenv('LLM_MODEL', 'gpt-4o-mini')}"
