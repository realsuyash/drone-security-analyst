"""Optional LLM integration for summary generation and tool-calling Q&A.

Supports Anthropic (ANTHROPIC_API_KEY) and Google Gemini (GEMINI_API_KEY) via
REST APIs using `requests` so `requirements.txt` remains minimal. When no API
key is configured or an API call fails, callers gracefully fall back to
deterministic template/rule-based logic.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable

import requests

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_MODEL = "claude-3-5-haiku-latest"
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_URL_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


def _read_streamlit_secret(key: str) -> str | None:
    """Safely read a secret from st.secrets only when running inside Streamlit."""
    try:
        import streamlit as st
        from streamlit import runtime

        if not runtime.exists():
            return None
        value = st.secrets.get(key)
        return str(value).strip() if value else None
    except Exception:
        return None


def get_llm_config() -> tuple[str | None, str | None]:
    """Return (provider, api_key) for Anthropic or Gemini, or (None, None)."""
    for env_key, provider in (
        ("ANTHROPIC_API_KEY", "anthropic"),
        ("GEMINI_API_KEY", "gemini"),
    ):
        val = os.environ.get(env_key, "").strip() or _read_streamlit_secret(env_key)
        if val:
            return provider, val
    return None, None


def generate_text(prompt: str, system: str = "", timeout_s: int = 20) -> str | None:
    """Generate a single-turn text completion if an API key is available."""
    provider, api_key = get_llm_config()
    if not provider or not api_key:
        return None

    try:
        if provider == "anthropic":
            payload: dict[str, Any] = {
                "model": ANTHROPIC_MODEL,
                "max_tokens": 300,
                "messages": [{"role": "user", "content": prompt}],
            }
            if system:
                payload["system"] = system
            resp = requests.post(
                ANTHROPIC_URL,
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json=payload,
                timeout=timeout_s,
            )
            resp.raise_for_status()
            blocks = resp.json().get("content", [])
            texts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
            result = " ".join(t.strip() for t in texts if t.strip()).strip()
            return result or None

        if provider == "gemini":
            payload = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": 1024, "temperature": 0.2},
            }
            if system:
                payload["systemInstruction"] = {"parts": [{"text": system}]}
            resp = requests.post(
                GEMINI_URL_TEMPLATE.format(model=GEMINI_MODEL),
                params={"key": api_key},
                json=payload,
                timeout=timeout_s,
            )
            resp.raise_for_status()
            candidates = resp.json().get("candidates", [])
            if not candidates:
                return None
            parts = candidates[0].get("content", {}).get("parts", [])
            texts = [p.get("text", "") for p in parts if "text" in p]
            result = " ".join(t.strip() for t in texts if t.strip()).strip()
            return result or None
    except Exception:
        return None
    return None


def _run_anthropic_tools(
    api_key: str,
    question: str,
    system: str,
    tool_specs: list[dict[str, Any]],
    tool_executor: Callable[[str, dict[str, Any]], Any],
    timeout_s: int,
) -> tuple[str, list[str]] | None:
    """Run an Anthropic tool-use loop (up to 4 tool rounds)."""
    anthropic_tools = [
        {
            "name": spec["name"],
            "description": spec["description"],
            "input_schema": spec["parameters"],
        }
        for spec in tool_specs
    ]
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    tools_used: list[str] = []

    for _ in range(4):
        resp = requests.post(
            ANTHROPIC_URL,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": ANTHROPIC_MODEL,
                "max_tokens": 500,
                "system": system,
                "tools": anthropic_tools,
                "messages": messages,
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        content = data.get("content", [])
        tool_uses = [b for b in content if b.get("type") == "tool_use"]
        if not tool_uses:
            texts = [b.get("text", "") for b in content if b.get("type") == "text"]
            answer = "\n".join(t.strip() for t in texts if t.strip()).strip()
            return (answer, tools_used) if answer else None

        messages.append({"role": "assistant", "content": content})
        tool_results = []
        for tu in tool_uses:
            name = tu["name"]
            args = tu.get("input", {})
            tools_used.append(name)
            output = tool_executor(name, args)
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tu["id"],
                    "content": json.dumps(output, default=str),
                }
            )
        messages.append({"role": "user", "content": tool_results})
    return None


def _run_gemini_tools(
    api_key: str,
    question: str,
    system: str,
    tool_specs: list[dict[str, Any]],
    tool_executor: Callable[[str, dict[str, Any]], Any],
    timeout_s: int,
) -> tuple[str, list[str]] | None:
    """Run a Gemini function-calling loop (up to 4 tool rounds)."""
    declarations = [
        {
            "name": spec["name"],
            "description": spec["description"],
            "parameters": spec["parameters"],
        }
        for spec in tool_specs
    ]
    contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": question}]}]
    tools_used: list[str] = []

    for _ in range(4):
        resp = requests.post(
            GEMINI_URL_TEMPLATE.format(model=GEMINI_MODEL),
            params={"key": api_key},
            json={
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": contents,
                "tools": [{"functionDeclarations": declarations}],
                "generationConfig": {"maxOutputTokens": 1500, "temperature": 0.2},
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        candidates = resp.json().get("candidates", [])
        if not candidates:
            return None
        model_content = candidates[0].get("content", {})
        parts = model_content.get("parts", [])
        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not calls:
            texts = [p.get("text", "") for p in parts if "text" in p]
            answer = "\n".join(t.strip() for t in texts if t.strip()).strip()
            return (answer, tools_used) if answer else None

        contents.append({"role": "model", "parts": parts})
        response_parts = []
        for fc in calls:
            name = fc["name"]
            args = fc.get("args", {})
            tools_used.append(name)
            output = tool_executor(name, args)
            response_parts.append(
                {
                    "functionResponse": {
                        "name": name,
                        "response": {"result": output},
                    }
                }
            )
        contents.append({"role": "user", "parts": response_parts})
    return None


def run_tool_loop(
    question: str,
    system: str,
    tool_specs: list[dict[str, Any]],
    tool_executor: Callable[[str, dict[str, Any]], Any],
    timeout_s: int = 25,
) -> tuple[str, list[str], str] | None:
    """Execute tool-calling Q&A with Anthropic or Gemini; return (answer, tools_used, provider)."""
    provider, api_key = get_llm_config()
    if not provider or not api_key:
        return None
    try:
        if provider == "anthropic":
            res = _run_anthropic_tools(
                api_key, question, system, tool_specs, tool_executor, timeout_s
            )
            return (res[0], res[1], "anthropic") if res else None
        if provider == "gemini":
            res = _run_gemini_tools(
                api_key, question, system, tool_specs, tool_executor, timeout_s
            )
            return (res[0], res[1], "gemini") if res else None
    except Exception:
        return None
    return None
