"""
Activation patching for causal intervention experiments.

Patches activations from one example into another to test
causal effects on beliefs and actions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass
class PatchConfig:
    """Configuration for activation patching."""

    layer: int
    token_idx: int | list[int]  # Single token or range
    patch_type: str = "replace"  # "replace", "add", "lerp"
    lerp_alpha: float = 1.0  # For lerp: 0=original, 1=patched


@dataclass
class PatchResult:
    """Result of an activation patching experiment."""

    # Configuration
    config: PatchConfig

    # Original outputs
    original_action: str | None
    original_action_dist: np.ndarray | None

    # Patched outputs
    patched_action: str | None
    patched_action_dist: np.ndarray | None

    # Changes
    action_changed: bool
    action_dist_shift: float  # KL or JS divergence

    # Optional: decoded beliefs
    original_belief: np.ndarray | None = None
    patched_belief: np.ndarray | None = None
    belief_shift: float = 0.0


def compute_distribution_shift(
    dist_a: np.ndarray,
    dist_b: np.ndarray,
    eps: float = 1e-10,
) -> float:
    """Compute Jensen-Shannon divergence between distributions."""
    p = dist_a + eps
    q = dist_b + eps
    p = p / p.sum()
    q = q / q.sum()

    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log2(p / m))
    kl_qm = np.sum(q * np.log2(q / m))

    return float(0.5 * (kl_pm + kl_qm))


class ActivationPatcher:
    """Performs activation patching on transformer models."""

    def __init__(self, model: Any, tokenizer: Any):
        """Initialize the patcher.

        Args:
            model: HuggingFace model
            tokenizer: HuggingFace tokenizer
        """
        self.model = model
        self.tokenizer = tokenizer

        self._hooks = []
        self._patch_cache = {}
        self._current_config = None

    def _find_layers_module(self):
        """Find the layers module in the model."""
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            return self.model.model.layers
        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            return self.model.transformer.h
        else:
            raise ValueError("Could not find layers module")

    def _make_patch_hook(self, layer_idx: int, patch_activations: np.ndarray):
        """Create a hook that patches activations."""
        import torch

        def hook(module, input, output):
            if isinstance(output, tuple):
                hidden = output[0]
                rest = output[1:]
            else:
                hidden = output
                rest = ()

            config = self._current_config
            if config is None:
                return output

            # Get token indices to patch
            if isinstance(config.token_idx, int):
                token_indices = [config.token_idx]
            else:
                token_indices = config.token_idx

            # Patch activations
            patched = hidden.clone()
            patch_tensor = torch.from_numpy(patch_activations).to(hidden.device).to(hidden.dtype)

            for i, tok_idx in enumerate(token_indices):
                if tok_idx < 0:
                    tok_idx = hidden.shape[1] + tok_idx

                if i < patch_tensor.shape[0]:
                    if config.patch_type == "replace":
                        patched[0, tok_idx] = patch_tensor[i]
                    elif config.patch_type == "add":
                        patched[0, tok_idx] = hidden[0, tok_idx] + patch_tensor[i]
                    elif config.patch_type == "lerp":
                        patched[0, tok_idx] = (
                            (1 - config.lerp_alpha) * hidden[0, tok_idx] +
                            config.lerp_alpha * patch_tensor[i]
                        )

            if rest:
                return (patched,) + rest
            return patched

        return hook

    def patch_and_run(
        self,
        prompt: str,
        patch_activations: np.ndarray,
        config: PatchConfig,
        max_new_tokens: int = 50,
    ) -> tuple[str, np.ndarray | None]:
        """Run forward pass with patched activations.

        Args:
            prompt: Input prompt
            patch_activations: Activations to patch in [n_tokens_to_patch, hidden_dim]
            config: Patch configuration
            max_new_tokens: Maximum tokens to generate

        Returns:
            Tuple of (generated_text, action_distribution)
        """
        import torch

        self._current_config = config

        # Register patch hook
        layers_module = self._find_layers_module()
        layer = layers_module[config.layer]

        hook = layer.register_forward_hook(
            self._make_patch_hook(config.layer, patch_activations)
        )
        self._hooks.append(hook)

        try:
            # Tokenize
            inputs = self.tokenizer(prompt, return_tensors="pt")
            input_ids = inputs["input_ids"].to(self.model.device)

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            # Decode
            generated = outputs[0][input_ids.shape[1]:]
            text = self.tokenizer.decode(generated, skip_special_tokens=True)

        finally:
            # Remove hook
            for hook in self._hooks:
                hook.remove()
            self._hooks = []
            self._current_config = None

        return text, None  # Action distribution requires logprobs


def run_patching_experiment(
    source_prompt: str,
    target_prompt: str,
    patcher: ActivationPatcher,
    source_activations: np.ndarray,
    config: PatchConfig,
) -> PatchResult:
    """Run a patching experiment.

    Patches activations from source into target and measures effect.

    Args:
        source_prompt: Source prompt (where activations come from)
        target_prompt: Target prompt (where activations are patched into)
        patcher: ActivationPatcher instance
        source_activations: Activations from source [n_tokens, hidden_dim]
        config: Patch configuration

    Returns:
        PatchResult with original and patched outputs
    """
    from .llm_client import parse_action_response, logprobs_to_action_distribution

    # Get original output (no patching)
    original_text, _ = patcher.patch_and_run(
        target_prompt,
        np.zeros_like(source_activations),  # Dummy - will be ignored
        PatchConfig(layer=config.layer, token_idx=[], patch_type="replace"),  # No-op
    )
    original_action, _ = parse_action_response(original_text)
    original_dist = logprobs_to_action_distribution(None)

    # Get patched output
    patched_text, _ = patcher.patch_and_run(
        target_prompt,
        source_activations,
        config,
    )
    patched_action, _ = parse_action_response(patched_text)
    patched_dist = logprobs_to_action_distribution(None)

    # Compute changes
    action_changed = original_action != patched_action
    dist_shift = compute_distribution_shift(original_dist, patched_dist)

    return PatchResult(
        config=config,
        original_action=original_action,
        original_action_dist=original_dist,
        patched_action=patched_action,
        patched_action_dist=patched_dist,
        action_changed=action_changed,
        action_dist_shift=dist_shift,
    )


if __name__ == "__main__":
    print("Activation patching module loaded.")
    print("\nExample usage:")
    print("  patcher = ActivationPatcher(model, tokenizer)")
    print("  result = run_patching_experiment(")
    print("      source_prompt, target_prompt,")
    print("      patcher, source_activations,")
    print("      PatchConfig(layer=12, token_idx=-1)")
    print("  )")
