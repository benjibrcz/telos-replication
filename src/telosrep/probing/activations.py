"""
Activation extraction for probing experiments.

Extracts residual stream activations from transformer models at specified layers
for the last token in the prompt (as described in Telos paper).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


@dataclass
class ActivationCache:
    """Cache for storing extracted activations."""

    # activations[layer_idx] = tensor of shape [seq_len, hidden_dim]
    activations: dict[int, torch.Tensor]
    tokens: list[int]
    text: str

    def get_last_token_activations(self, layer: int) -> np.ndarray:
        """Get activations for the last token at a specific layer."""
        if layer not in self.activations:
            raise KeyError(f"Layer {layer} not in cache. Available: {list(self.activations.keys())}")
        return self.activations[layer][-1].cpu().numpy()

    def get_all_last_token_activations(self) -> dict[int, np.ndarray]:
        """Get last token activations for all cached layers."""
        return {layer: self.get_last_token_activations(layer) for layer in self.activations}


class ActivationExtractor:
    """Extracts activations from HuggingFace transformer models."""

    def __init__(
        self,
        model_name_or_path: str,
        layers: list[int] | None = None,
        device: str = "auto",
        dtype: torch.dtype = torch.float16,
    ):
        """Initialize the activation extractor.

        Args:
            model_name_or_path: HuggingFace model name or path
            layers: List of layer indices to extract (default: all layers)
            device: Device to run on ("auto", "cpu", "cuda", etc.)
            dtype: Model dtype (default: float16)
        """
        if not HAS_TRANSFORMERS:
            raise ImportError("transformers library required for activation extraction")

        self.model_name = model_name_or_path
        self.layers = layers
        self.dtype = dtype

        # Determine device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=dtype,
            device_map=self.device if self.device != "cpu" else None,
        )

        if self.device == "cpu":
            self.model = self.model.to("cpu")

        self.model.eval()

        # Get model config
        self.n_layers = self.model.config.num_hidden_layers
        self.hidden_dim = self.model.config.hidden_size

        # If no layers specified, use all
        if self.layers is None:
            self.layers = list(range(self.n_layers))

        # Validate layers
        for layer in self.layers:
            if layer < 0 or layer >= self.n_layers:
                raise ValueError(f"Layer {layer} out of range [0, {self.n_layers})")

        # Set up hooks
        self._hooks = []
        self._activation_cache = {}

    def _get_hook(self, layer_idx: int) -> Callable:
        """Create a forward hook for a specific layer."""
        def hook(module, input, output):
            # output is tuple (hidden_states, ...) or just hidden_states
            if isinstance(output, tuple):
                hidden_states = output[0]
            else:
                hidden_states = output
            self._activation_cache[layer_idx] = hidden_states.detach()
        return hook

    def _register_hooks(self):
        """Register forward hooks on the model layers."""
        self._remove_hooks()

        # Access transformer layers (model-specific)
        # Try common patterns
        layers_module = None
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            layers_module = self.model.model.layers  # Llama, Mistral
        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            layers_module = self.model.transformer.h  # GPT-2
        elif hasattr(self.model, 'gpt_neox') and hasattr(self.model.gpt_neox, 'layers'):
            layers_module = self.model.gpt_neox.layers  # GPT-NeoX
        else:
            raise ValueError(f"Could not find layers module for model {self.model_name}")

        for layer_idx in self.layers:
            layer = layers_module[layer_idx]
            hook = layer.register_forward_hook(self._get_hook(layer_idx))
            self._hooks.append(hook)

    def _remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks = []

    def extract(self, text: str) -> ActivationCache:
        """Extract activations for a text prompt.

        Args:
            text: Input text prompt

        Returns:
            ActivationCache with activations for each requested layer
        """
        self._activation_cache = {}
        self._register_hooks()

        try:
            # Tokenize
            inputs = self.tokenizer(text, return_tensors="pt")
            input_ids = inputs["input_ids"].to(self.model.device)

            # Forward pass
            with torch.no_grad():
                _ = self.model(input_ids)

            # Copy activations
            activations = {}
            for layer_idx, act in self._activation_cache.items():
                activations[layer_idx] = act[0].clone()  # Remove batch dim

        finally:
            self._remove_hooks()

        return ActivationCache(
            activations=activations,
            tokens=input_ids[0].tolist(),
            text=text,
        )

    def extract_batch(self, texts: list[str]) -> list[ActivationCache]:
        """Extract activations for multiple prompts.

        Args:
            texts: List of input prompts

        Returns:
            List of ActivationCache, one per input
        """
        # For simplicity, process one at a time
        # Could be optimized with proper batching
        return [self.extract(text) for text in texts]


def extract_grid_activations(
    extractor: ActivationExtractor,
    grid: "Grid",
    layer: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract activations for a grid prompt and return with cell labels.

    Args:
        extractor: ActivationExtractor instance
        grid: Grid instance
        layer: Layer index to extract

    Returns:
        Tuple of (activations [hidden_dim], grid_labels [size, size])
        where grid_labels: 0=empty, 1=wall, 2=agent, 3=goal
    """
    from ..prompts.telos_prompt import render_grid_prompt

    # Generate prompt
    prompt = render_grid_prompt(grid)

    # Extract activations
    cache = extractor.extract(prompt.full_prompt)
    activations = cache.get_last_token_activations(layer)

    # Get grid labels
    grid_labels = grid.get_numpy_grid()

    return activations, grid_labels


if __name__ == "__main__":
    print("Activation extraction module loaded.")
    print(f"Transformers available: {HAS_TRANSFORMERS}")

    if HAS_TRANSFORMERS:
        print("\nTo use, create an ActivationExtractor:")
        print('  extractor = ActivationExtractor("Qwen/Qwen2.5-0.5B-Instruct", layers=[0, 12, 24])')
        print('  cache = extractor.extract("Your prompt here")')
        print('  last_token_act = cache.get_last_token_activations(12)')
