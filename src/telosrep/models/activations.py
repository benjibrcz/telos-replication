"""
Activation extraction and manipulation utilities.

Provides:
- Structured activation storage
- Layer/token position selection
- Activation caching
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class ActivationStore:
    """Storage for extracted activations."""

    # activations[layer_idx] = array [n_tokens, hidden_dim]
    activations: dict[int, np.ndarray] = field(default_factory=dict)

    # Token information
    n_tokens: int = 0
    hidden_dim: int = 0

    # Metadata
    prompt_text: str = ""
    model_name: str = ""

    def get_activation(self, layer: int, token_idx: int) -> np.ndarray:
        """Get activation vector at specific layer and token.

        Args:
            layer: Layer index
            token_idx: Token index (negative indices supported)

        Returns:
            [hidden_dim] activation vector
        """
        if layer not in self.activations:
            raise KeyError(f"Layer {layer} not in store")

        act = self.activations[layer]

        # Handle negative indices
        if token_idx < 0:
            token_idx = act.shape[0] + token_idx

        return act[token_idx]

    def get_last_token_activation(self, layer: int) -> np.ndarray:
        """Get activation at last token position."""
        return self.get_activation(layer, -1)

    def get_mean_activation(self, layer: int) -> np.ndarray:
        """Get mean activation across all tokens."""
        return self.activations[layer].mean(axis=0)

    def get_all_last_token_activations(self) -> dict[int, np.ndarray]:
        """Get last token activations for all layers."""
        return {
            layer: self.get_last_token_activation(layer)
            for layer in self.activations
        }

    @property
    def layers(self) -> list[int]:
        """Get list of stored layer indices."""
        return sorted(self.activations.keys())


def extract_activation_at_position(
    store: ActivationStore,
    layer: int,
    token_position: str | int,
    token_spans: Any = None,
) -> np.ndarray:
    """Extract activation at a named position.

    Args:
        store: ActivationStore
        layer: Layer index
        token_position: Position name or index:
            - "last_map_token"
            - "last_prompt_token"
            - "first_goal_token"
            - "first_query_token"
            - Or integer token index
        token_spans: TokenSpans object (required for named positions)

    Returns:
        [hidden_dim] activation vector
    """
    if isinstance(token_position, int):
        return store.get_activation(layer, token_position)

    if token_spans is None:
        raise ValueError(f"token_spans required for position '{token_position}'")

    # Get index from token spans
    from ..prompts.token_spans import get_token_position
    idx = get_token_position(token_spans, token_position)
    return store.get_activation(layer, idx)


def batch_extract_activations(
    stores: list[ActivationStore],
    layer: int,
    token_position: int = -1,
) -> np.ndarray:
    """Extract activations from multiple stores.

    Args:
        stores: List of ActivationStore
        layer: Layer index
        token_position: Token position to extract

    Returns:
        [N, hidden_dim] array
    """
    activations = []
    for store in stores:
        act = store.get_activation(layer, token_position)
        activations.append(act)

    return np.stack(activations, axis=0)


@dataclass
class ActivationDifference:
    """Difference between two activation stores."""

    layer: int
    token_idx: int

    # Difference vectors
    diff: np.ndarray  # store_b - store_a
    cosine_sim: float
    l2_distance: float

    # Magnitudes
    norm_a: float
    norm_b: float


def compute_activation_difference(
    store_a: ActivationStore,
    store_b: ActivationStore,
    layer: int,
    token_idx: int = -1,
) -> ActivationDifference:
    """Compute difference between activations from two stores.

    Args:
        store_a, store_b: ActivationStore instances
        layer: Layer index
        token_idx: Token index

    Returns:
        ActivationDifference with metrics
    """
    act_a = store_a.get_activation(layer, token_idx)
    act_b = store_b.get_activation(layer, token_idx)

    diff = act_b - act_a

    # Norms
    norm_a = np.linalg.norm(act_a)
    norm_b = np.linalg.norm(act_b)

    # Cosine similarity
    if norm_a > 0 and norm_b > 0:
        cosine_sim = np.dot(act_a, act_b) / (norm_a * norm_b)
    else:
        cosine_sim = 0.0

    # L2 distance
    l2_distance = np.linalg.norm(diff)

    return ActivationDifference(
        layer=layer,
        token_idx=token_idx,
        diff=diff,
        cosine_sim=float(cosine_sim),
        l2_distance=float(l2_distance),
        norm_a=float(norm_a),
        norm_b=float(norm_b),
    )


if __name__ == "__main__":
    print("Testing activation utilities...")

    # Create dummy activation store
    n_tokens = 50
    hidden_dim = 768
    layers = [0, 6, 12, 18, 24]

    store = ActivationStore(
        activations={
            layer: np.random.randn(n_tokens, hidden_dim).astype(np.float32)
            for layer in layers
        },
        n_tokens=n_tokens,
        hidden_dim=hidden_dim,
        prompt_text="Test prompt",
        model_name="test-model",
    )

    print(f"Store has layers: {store.layers}")
    print(f"Last token activation shape: {store.get_last_token_activation(12).shape}")
    print(f"Mean activation shape: {store.get_mean_activation(12).shape}")

    # Test batch extraction
    stores = [store, store]  # Duplicate for testing
    batch = batch_extract_activations(stores, layer=12, token_position=-1)
    print(f"Batch extraction shape: {batch.shape}")

    # Test difference computation
    store2 = ActivationStore(
        activations={
            layer: np.random.randn(n_tokens, hidden_dim).astype(np.float32)
            for layer in layers
        },
        n_tokens=n_tokens,
        hidden_dim=hidden_dim,
    )

    diff = compute_activation_difference(store, store2, layer=12)
    print(f"\nActivation difference:")
    print(f"  Cosine similarity: {diff.cosine_sim:.4f}")
    print(f"  L2 distance: {diff.l2_distance:.4f}")
