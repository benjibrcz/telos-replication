from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .prompting import parse_action_id


@dataclass
class OpenAICompatAdapter:
    """
    OpenAI-compatible Chat Completions adapter.

    Use this for providers that expose an OpenAI-compatible endpoint, e.g. HF Router:
      base_url="https://router.huggingface.co/v1"
      api_key=os.environ["HF_TOKEN"]
      model="openai/gpt-oss-20b:groq"

    Note: activations are not available.
    """

    base_url: str
    api_key: str
    model: str
    timeout: float = 60.0
    max_new_tokens: int = 8
    temperature: float = 0.0
    top_p: float = 1.0

    def __post_init__(self) -> None:
        from openai import OpenAI  # type: ignore

        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout)

    def act(self, prompt: str, *, n_actions: int) -> int:
        do_sample = bool(self.temperature and self.temperature > 0.0)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(self.max_new_tokens),
            "temperature": float(self.temperature) if do_sample else 0.0,
            "top_p": float(self.top_p),
        }
        resp = self._client.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        a = parse_action_id(text, n_actions=n_actions)
        return int(a) if a is not None else 0

    def get_last_token_activations(self, prompt: str, *, layers: list[str]) -> dict[str, np.ndarray]:
        _ = prompt, layers
        return {}

