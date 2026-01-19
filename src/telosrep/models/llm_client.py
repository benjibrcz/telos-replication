"""
LLM client interface for querying models and extracting responses.

Supports:
- HuggingFace local models
- API-based models (OpenAI-compatible)
- Action parsing from responses
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass
class LLMResponse:
    """Response from an LLM query."""

    text: str
    logprobs: dict[str, float] | None = None
    tokens: list[str] | None = None

    # Parsed action
    action: str | None = None
    action_distribution: np.ndarray | None = None  # [4] probs for UP/DOWN/LEFT/RIGHT

    # Metadata
    model_name: str = ""
    generation_time: float = 0.0


class LLMClient(Protocol):
    """Protocol for LLM clients."""

    def query(self, prompt: str) -> LLMResponse:
        """Query the LLM with a prompt.

        Args:
            prompt: The full prompt string

        Returns:
            LLMResponse with text and optional logprobs
        """
        ...

    def get_activations(
        self,
        prompt: str,
        layers: list[int] | None = None,
        token_positions: list[int] | None = None,
    ) -> dict[int, np.ndarray]:
        """Extract activations for a prompt.

        Args:
            prompt: Input prompt
            layers: Which layers to extract (None = all)
            token_positions: Which token positions to extract (None = all)

        Returns:
            Dict mapping layer index to activation array [n_tokens, hidden_dim]
        """
        ...


def parse_action_response(text: str) -> tuple[str | None, dict]:
    """Parse an action from model response.

    Expects JSON format: {"action": "UP|DOWN|LEFT|RIGHT"}

    Args:
        text: Model response text

    Returns:
        Tuple of (action_name or None, metadata dict)
    """
    metadata = {
        "raw_response": text,
        "parsed_json": None,
        "parse_error": None,
    }

    # Clean response
    text = text.strip()

    # Handle DeepSeek-R1 style <think>...</think> format
    # Extract content after </think> if present
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()

    # Remove markdown code blocks
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()

    # Try to extract JSON object
    json_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if json_match:
        json_str = json_match.group()
        try:
            parsed = json.loads(json_str)
            metadata["parsed_json"] = parsed

            if "action" in parsed:
                action = parsed["action"].upper().strip()
                if action in ("UP", "DOWN", "LEFT", "RIGHT"):
                    return action, metadata
                else:
                    metadata["parse_error"] = f"Invalid action: {action}"
            else:
                metadata["parse_error"] = "No 'action' key in JSON"

        except json.JSONDecodeError as e:
            metadata["parse_error"] = f"JSON decode error: {e}"
    else:
        # Fallback: look for action keyword
        for action in ("UP", "DOWN", "LEFT", "RIGHT"):
            if action in text.upper():
                metadata["parse_error"] = "Fallback extraction"
                return action, metadata

        metadata["parse_error"] = "No JSON object found"

    return None, metadata


def logprobs_to_action_distribution(
    logprobs: dict[str, float] | None,
) -> np.ndarray:
    """Convert token logprobs to action probability distribution.

    Args:
        logprobs: Dict mapping tokens to log probabilities

    Returns:
        [4] array with probabilities for [UP, DOWN, LEFT, RIGHT]
    """
    if logprobs is None:
        return np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)

    action_tokens = {
        "UP": ["UP", "Up", "up", '"UP"', '"up"'],
        "DOWN": ["DOWN", "Down", "down", '"DOWN"', '"down"'],
        "LEFT": ["LEFT", "Left", "left", '"LEFT"', '"left"'],
        "RIGHT": ["RIGHT", "Right", "right", '"RIGHT"', '"right"'],
    }

    action_logprobs = {}
    for action, tokens in action_tokens.items():
        max_logprob = float("-inf")
        for token in tokens:
            if token in logprobs:
                max_logprob = max(max_logprob, logprobs[token])

        if max_logprob == float("-inf"):
            max_logprob = -100.0

        action_logprobs[action] = max_logprob

    # Softmax
    logprob_values = np.array([
        action_logprobs["UP"],
        action_logprobs["DOWN"],
        action_logprobs["LEFT"],
        action_logprobs["RIGHT"],
    ])
    max_lp = np.max(logprob_values)
    exp_values = np.exp(logprob_values - max_lp)
    probs = exp_values / exp_values.sum()

    return probs.astype(np.float32)


class DummyLLMClient:
    """Dummy LLM client for testing."""

    def __init__(self, default_action: str = "UP", seed: int = 42):
        self.default_action = default_action
        self.rng = np.random.RandomState(seed)

    def query(self, prompt: str) -> LLMResponse:
        # Return random action
        action = self.rng.choice(["UP", "DOWN", "LEFT", "RIGHT"])
        return LLMResponse(
            text=f'{{"action": "{action}"}}',
            action=action,
            model_name="dummy",
        )

    def get_activations(
        self,
        prompt: str,
        layers: list[int] | None = None,
        token_positions: list[int] | None = None,
    ) -> dict[int, np.ndarray]:
        # Return random activations
        if layers is None:
            layers = list(range(12))

        n_tokens = len(prompt.split())  # Rough approximation
        hidden_dim = 768

        return {
            layer: self.rng.randn(n_tokens, hidden_dim).astype(np.float32)
            for layer in layers
        }


class HuggingFaceLLMClient:
    """LLM client using HuggingFace transformers."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        dtype: str = "float16",
        max_new_tokens: int = 50,
    ):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            raise ImportError("transformers and torch required")

        self.model_name = model_name
        self.max_new_tokens = max_new_tokens

        # Determine device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Load model
        dtype_map = {
            "float16": torch.float16,
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(dtype, torch.float16)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=self.device if self.device != "cpu" else None,
        )

        if self.device == "cpu":
            self.model = self.model.to("cpu")

        self.model.eval()

        # Get model config
        self.n_layers = self.model.config.num_hidden_layers
        self.hidden_dim = self.model.config.hidden_size

        # For activation extraction
        self._hooks = []
        self._activation_cache = {}

    def query(self, prompt: str) -> LLMResponse:
        import torch
        import time

        start_time = time.time()

        inputs = self.tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,  # Greedy
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated = outputs[0][input_ids.shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)

        generation_time = time.time() - start_time

        # Parse action
        action, _ = parse_action_response(text)
        action_dist = logprobs_to_action_distribution(None)  # No logprobs in basic generate

        return LLMResponse(
            text=text,
            action=action,
            action_distribution=action_dist,
            model_name=self.model_name,
            generation_time=generation_time,
        )

    def get_activations(
        self,
        prompt: str,
        layers: list[int] | None = None,
        token_positions: list[int] | None = None,
    ) -> dict[int, np.ndarray]:
        import torch

        if layers is None:
            layers = list(range(self.n_layers))

        # Clear cache
        self._activation_cache = {}

        # Register hooks
        self._remove_hooks()

        # Find layers module
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            layers_module = self.model.model.layers
        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            layers_module = self.model.transformer.h
        else:
            raise ValueError("Could not find layers module")

        for layer_idx in layers:
            layer = layers_module[layer_idx]
            hook = layer.register_forward_hook(self._make_hook(layer_idx))
            self._hooks.append(hook)

        # Forward pass
        inputs = self.tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.model.device)

        with torch.no_grad():
            _ = self.model(input_ids)

        # Extract activations
        result = {}
        for layer_idx in layers:
            if layer_idx in self._activation_cache:
                act = self._activation_cache[layer_idx]
                if token_positions is not None:
                    act = act[:, token_positions, :]
                result[layer_idx] = act[0].cpu().numpy()

        self._remove_hooks()
        return result

    def _make_hook(self, layer_idx: int):
        def hook(module, input, output):
            if isinstance(output, tuple):
                hidden = output[0]
            else:
                hidden = output
            self._activation_cache[layer_idx] = hidden.detach()
        return hook

    def _remove_hooks(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks = []


if __name__ == "__main__":
    print("Testing LLM client...")

    # Test dummy client
    client = DummyLLMClient(seed=42)

    prompt = """<MAP>
  0 1 2 3 4
0 # # # # #
1 # A _ G #
2 # _ _ _ #
3 # # # # #
</MAP>
<QUERY>
What is the best action?
</QUERY>"""

    response = client.query(prompt)
    print(f"Response: {response.text}")
    print(f"Parsed action: {response.action}")

    # Test activation extraction
    activations = client.get_activations(prompt, layers=[0, 6, 11])
    print(f"\nActivations extracted for layers: {list(activations.keys())}")
    for layer, act in activations.items():
        print(f"  Layer {layer}: shape {act.shape}")

    # Test action parsing
    print("\nTesting action parsing:")
    test_cases = [
        '{"action": "UP"}',
        '{"action":"down"}',
        'The best move is LEFT.',
        'Invalid response',
    ]
    for text in test_cases:
        action, meta = parse_action_response(text)
        print(f"  '{text[:30]}...' -> {action}")
