from __future__ import annotations

import logging

from openai import OpenAI

from mama.settings import Settings

logger = logging.getLogger("mama.llm")


class OpenRouterClient:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.load()
        if not self.settings.openrouter_api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. "
                "In PowerShell: $env:OPENROUTER_API_KEY = 'your-key'"
            )
        self._client = OpenAI(
            base_url=self.settings.openrouter_base_url,
            api_key=self.settings.openrouter_api_key,
        )

    def chat(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> str:
        logger.debug("LLM request model=%s", self.settings.llm_model)
        response = self._client.chat.completions.create(
            model=self.settings.llm_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        message = response.choices[0].message.content
        if not message:
            raise RuntimeError("LLM returned empty content")
        return message.strip()