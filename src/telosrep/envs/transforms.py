from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Transform:
    transform_id: str

    def apply_to_prompt(self, text: str) -> str:
        return text

    def apply_to_labels(self, grid_labels):
        return grid_labels


def make_transform(transform_id: str, cfg: dict[str, Any] | None = None) -> Transform:
    # MVP: identity only (robustness transforms come in Phase 5).
    _ = cfg
    if transform_id not in ("identity", "none"):
        raise ValueError(f"Transform '{transform_id}' not implemented in MVP.")
    return Transform(transform_id="identity")


