from __future__ import annotations

from typing import Protocol

import numpy as np


class ModelAdapter(Protocol):
    """
    Minimal interface needed by rollout generation.
    """

    def act(self, prompt: str, *, n_actions: int) -> int:
        ...

    def get_last_token_activations(self, prompt: str, *, layers: list[str]) -> dict[str, np.ndarray]:
        ...


