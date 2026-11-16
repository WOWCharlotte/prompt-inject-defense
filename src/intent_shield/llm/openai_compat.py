from __future__ import annotations

import json
import re
from typing import Literal

from openai import OpenAI

from intent_shield.llm.base import BaseLLM, ResponseT


def _extract_json_object(text: str) -> str:
    """Extract a JSON object from plain, fenced, or weakly formatted output."""
    stripped = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        stripped = fenced.group(1).strip()

    try:
        json.loads(stripped)
        return stripped
    except json.JSONDecodeError:
        pass

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("LLM response does not contain a JSON object")
    candidate = stripped[start : end + 1]
    json.loads(candidate)
    return candidate


class OpenAICompatLLM(BaseLLM):
    """OpenAI-compatible client with Responses and Chat Completions backends.

    ``responses`` uses ``responses.parse`` and is intended for providers with
    structured-output support. ``chat`` validates JSON produced by a Chat
    Completions endpoint, which is compatible with local vLLM servers.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        protocol: Literal["responses", "chat"] = "responses",
    ):
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model
        self.protocol = protocol

    def chat_sync(self, messages: list[dict], temperature: float = 0.0) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content or ""

    def parse_sync(
        self,
        messages: list[dict],
        text_format: type[ResponseT],
        temperature: float = 0.0,
    ) -> tuple[ResponseT, str]:
        if self.protocol == "chat":
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                response_format={"type": "json_object"},
            )
            raw = response.choices[0].message.content or ""
            parsed = text_format.model_validate_json(_extract_json_object(raw))
            return parsed, raw

        response = self.client.responses.parse(
            model=self.model,
            input=messages,
            text_format=text_format,
            temperature=temperature,
        )
        if response.status != "completed":
            raise ValueError(f"Structured LLM response was not completed: {response.status}")
        parsed = response.output_parsed
        if parsed is None:
            raise ValueError("LLM returned no structured output (refusal or empty response)")
        return parsed, response.output_text
