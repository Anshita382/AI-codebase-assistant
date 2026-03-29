from typing import AsyncGenerator
from openai import OpenAI, AsyncOpenAI
import httpx
import json
from app.config import get_settings


class LLMProvider:
    """Abstraction over OpenAI and local LLM (Ollama)."""

    def __init__(self):
        self.settings = get_settings()
        if self.settings.llm_provider == "openai":
            self.client = OpenAI(api_key=self.settings.openai_api_key)
            self.async_client = AsyncOpenAI(api_key=self.settings.openai_api_key)
        else:
            self.client = None
            self.async_client = None

    def complete(self, messages: list[dict], temperature: float = 0.2) -> str:
        """Synchronous completion."""
        if self.settings.llm_provider == "openai":
            resp = self.client.chat.completions.create(
                model=self.settings.llm_model,
                messages=messages,
                temperature=temperature,
                max_tokens=2000,
            )
            return resp.choices[0].message.content
        else:
            return self._local_complete(messages, temperature)

    async def stream(
        self, messages: list[dict], temperature: float = 0.2
    ) -> AsyncGenerator[str, None]:
        """Async streaming completion."""
        if self.settings.llm_provider == "openai":
            async for chunk in self._stream_openai(messages, temperature):
                yield chunk
        else:
            async for chunk in self._stream_local(messages, temperature):
                yield chunk

    async def _stream_openai(
        self, messages: list[dict], temperature: float
    ) -> AsyncGenerator[str, None]:
        stream = await self.async_client.chat.completions.create(
            model=self.settings.llm_model,
            messages=messages,
            temperature=temperature,
            max_tokens=2000,
            stream=True,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

    async def _stream_local(
        self, messages: list[dict], temperature: float
    ) -> AsyncGenerator[str, None]:
        """Stream from Ollama."""
        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream(
                "POST",
                f"{self.settings.local_llm_url}/api/chat",
                json={
                    "model": self.settings.llm_model,
                    "messages": messages,
                    "stream": True,
                    "options": {"temperature": temperature},
                },
            ) as resp:
                async for line in resp.aiter_lines():
                    if line:
                        data = json.loads(line)
                        if "message" in data and "content" in data["message"]:
                            yield data["message"]["content"]

    def _local_complete(self, messages: list[dict], temperature: float) -> str:
        resp = httpx.post(
            f"{self.settings.local_llm_url}/api/chat",
            json={
                "model": self.settings.llm_model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature},
            },
            timeout=60.0,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


# Singleton
_llm = None


def get_llm() -> LLMProvider:
    global _llm
    if _llm is None:
        _llm = LLMProvider()
    return _llm
