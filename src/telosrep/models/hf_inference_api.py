from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .prompting import parse_action_id


@dataclass
class HFInferenceAPIAdapter:
    """
    Run a HF-hosted model via Hugging Face Inference API (no local weights required).

    Requires `HF_TOKEN` in environment (or pass token explicitly).
    Note: activations are not available through this API.
    """

    model_name: str
    token: str | None = None
    provider: str = "hf-inference"
    max_new_tokens: int = 8
    temperature: float = 0.0
    top_p: float = 1.0
    timeout: float = 60.0

    def __post_init__(self) -> None:
        # Lazy import so base installs work even if hf hub APIs change.
        from huggingface_hub import InferenceClient  # type: ignore

        self._client = InferenceClient(
            model=self.model_name,
            provider=self.provider,
            token=self.token,
            timeout=self.timeout,
        )

    def act(self, prompt: str, *, n_actions: int) -> int:
        """
        Generate a short continuation and parse FINAL=<choice> / digit.
        Falls back to 0 if parsing fails.
        """
        # Prefer chat_completion when supported by provider; otherwise fallback to text_generation.
        text = None
        do_sample = bool(self.temperature and self.temperature > 0.0)
        try:
            resp = self._client.chat_completion(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=int(self.max_new_tokens),
                temperature=float(self.temperature) if do_sample else 0.0,
                top_p=float(self.top_p),
            )
            text = resp.choices[0].message.content
        except Exception:
            kwargs: dict[str, Any] = {
                "max_new_tokens": int(self.max_new_tokens),
                "temperature": float(self.temperature),
                "top_p": float(self.top_p),
                "do_sample": do_sample,
                "return_full_text": False,
            }
            text = self._client.text_generation(prompt, **kwargs)
        a = parse_action_id(str(text), n_actions=n_actions)
        return int(a) if a is not None else 0

    def get_last_token_activations(self, prompt: str, *, layers: list[str]) -> dict[str, np.ndarray]:
        _ = prompt, layers
        return {}

