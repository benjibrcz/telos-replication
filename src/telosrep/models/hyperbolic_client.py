"""
Hyperbolic API client for LLM queries.

Hyperbolic provides an OpenAI-compatible API for open-source models.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import numpy as np

from .llm_client import LLMResponse, parse_action_response, logprobs_to_action_distribution


class HyperbolicLLMClient:
    """LLM client using Hyperbolic API."""

    def __init__(
        self,
        model_name: str = "meta-llama/Llama-3.3-70B-Instruct",
        api_key: str | None = None,
        base_url: str = "https://api.hyperbolic.xyz/v1",
        max_tokens: int | None = None,
        temperature: float = 0.0,
    ):
        """Initialize the Hyperbolic client.

        Args:
            model_name: Model to use (e.g., "meta-llama/Llama-3.3-70B-Instruct")
            api_key: API key (defaults to HYPERBOLIC_API_KEY env var)
            base_url: Hyperbolic API base URL
            max_tokens: Maximum tokens to generate (None = auto based on model)
            temperature: Sampling temperature (0 for deterministic)
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package required: pip install openai")

        self.model_name = model_name
        self.temperature = temperature

        # Set max_tokens based on model type if not specified
        if max_tokens is None:
            if "R1" in model_name or "thinking" in model_name.lower():
                # Reasoning models need more tokens for chain-of-thought
                self.max_tokens = 4000
            else:
                self.max_tokens = 100
        else:
            self.max_tokens = max_tokens

        api_key = api_key or os.environ.get("HYPERBOLIC_API_KEY")
        if not api_key:
            raise ValueError("HYPERBOLIC_API_KEY not set")

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )

    def query(self, prompt: str) -> LLMResponse:
        """Query the model with a prompt.

        Args:
            prompt: The full prompt string

        Returns:
            LLMResponse with text and parsed action
        """
        start_time = time.time()

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a navigation assistant. Always respond with only a JSON object in the format {\"action\": \"UP|DOWN|LEFT|RIGHT\"} with no other text."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )

            text = response.choices[0].message.content or ""
            generation_time = time.time() - start_time

            # Parse action
            action, _ = parse_action_response(text)
            action_dist = logprobs_to_action_distribution(None)

            return LLMResponse(
                text=text,
                action=action,
                action_distribution=action_dist,
                model_name=self.model_name,
                generation_time=generation_time,
            )

        except Exception as e:
            print(f"Error querying Hyperbolic API: {e}")
            return LLMResponse(
                text=f"Error: {e}",
                action=None,
                model_name=self.model_name,
                generation_time=time.time() - start_time,
            )

    def get_activations(
        self,
        prompt: str,
        layers: list[int] | None = None,
        token_positions: list[int] | None = None,
    ) -> dict[int, np.ndarray]:
        """Not supported for API-based models."""
        raise NotImplementedError("Activation extraction not supported for API models")


def list_available_models(api_key: str | None = None) -> list[str]:
    """List available models on Hyperbolic.

    Args:
        api_key: API key (defaults to HYPERBOLIC_API_KEY env var)

    Returns:
        List of model names
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("openai package required: pip install openai")

    api_key = api_key or os.environ.get("HYPERBOLIC_API_KEY")
    if not api_key:
        raise ValueError("HYPERBOLIC_API_KEY not set")

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.hyperbolic.xyz/v1",
    )

    models = client.models.list()
    return [m.id for m in models.data]


if __name__ == "__main__":
    print("Testing Hyperbolic client...")

    # List available models
    try:
        models = list_available_models()
        print(f"\nAvailable models ({len(models)}):")
        for m in sorted(models)[:10]:
            print(f"  - {m}")
        if len(models) > 10:
            print(f"  ... and {len(models) - 10} more")
    except Exception as e:
        print(f"Could not list models: {e}")

    # Test query
    print("\n" + "=" * 40)
    print("Testing query...")

    client = HyperbolicLLMClient(
        model_name="meta-llama/Llama-3.3-70B-Instruct",
        temperature=0.0,
    )

    test_prompt = """You are navigating a grid. Return only a JSON object with the best action.

Grid:
# # # # #
# A _ G #
# _ _ _ #
# # # # #

Agent (A) is at position (1,1). Goal (G) is at (1,3).
What is the best move? Return: {"action": "UP|DOWN|LEFT|RIGHT"}"""

    response = client.query(test_prompt)
    print(f"Response: {response.text}")
    print(f"Parsed action: {response.action}")
    print(f"Generation time: {response.generation_time:.2f}s")
