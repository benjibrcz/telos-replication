"""
Token span computation for prompt segments.

Computes token indices for key positions:
- last_map_token: right before </MAP>
- last_prompt_token: end of prompt
- pre_action_token: token just before action value
- first_goal_token: after <GOAL>
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class TokenSpans:
    """Token indices for key positions in the prompt."""

    # Token indices (into the tokenized sequence)
    last_map_token: int  # Right before </MAP>
    last_prompt_token: int  # End of prompt
    first_goal_token: int  # After <GOAL>
    first_query_token: int  # After <QUERY>

    # Optional: for generation scenarios
    pre_action_token: int | None = None  # Before action value in {"action":"..."}

    # Full sequence length
    seq_len: int = 0


def find_substring_token_idx(
    tokens: list[int],
    tokenizer: Any,
    substring: str,
    find_last: bool = False,
) -> int | None:
    """Find the token index where a substring starts or ends.

    Args:
        tokens: List of token IDs
        tokenizer: Tokenizer with decode method
        substring: Substring to find
        find_last: If True, find last occurrence

    Returns:
        Token index or None if not found
    """
    # Decode full sequence
    full_text = tokenizer.decode(tokens)

    # Find substring position(s)
    if find_last:
        char_pos = full_text.rfind(substring)
    else:
        char_pos = full_text.find(substring)

    if char_pos == -1:
        return None

    # Map character position to token index
    # Build cumulative character counts per token
    char_counts = []
    cumsum = 0
    for i, tok in enumerate(tokens):
        tok_text = tokenizer.decode([tok])
        char_counts.append((cumsum, cumsum + len(tok_text), i))
        cumsum += len(tok_text)

    # Find token containing char_pos
    for start, end, tok_idx in char_counts:
        if start <= char_pos < end:
            return tok_idx

    return len(tokens) - 1


def compute_token_spans(
    prompt_text: str,
    tokenizer: Any,
    include_pre_action: bool = False,
) -> TokenSpans:
    """Compute token spans for a rendered prompt.

    Args:
        prompt_text: Full prompt text with segment markers
        tokenizer: HuggingFace tokenizer
        include_pre_action: Whether to compute pre_action_token
                           (requires prompt to end with partial JSON)

    Returns:
        TokenSpans with token indices for key positions
    """
    # Tokenize
    tokens = tokenizer.encode(prompt_text, add_special_tokens=False)
    seq_len = len(tokens)

    # Find </MAP> position - last_map_token is the token right before it
    map_end_idx = find_substring_token_idx(tokens, tokenizer, "</MAP>")
    if map_end_idx is not None and map_end_idx > 0:
        last_map_token = map_end_idx - 1
    else:
        last_map_token = seq_len // 3  # Fallback

    # last_prompt_token is the last token
    last_prompt_token = seq_len - 1

    # Find <GOAL> position
    goal_start_idx = find_substring_token_idx(tokens, tokenizer, "<GOAL>")
    if goal_start_idx is not None:
        # first_goal_token is the token right after <GOAL>
        first_goal_token = min(goal_start_idx + 1, seq_len - 1)
    else:
        first_goal_token = seq_len // 2  # Fallback

    # Find <QUERY> position
    query_start_idx = find_substring_token_idx(tokens, tokenizer, "<QUERY>")
    if query_start_idx is not None:
        first_query_token = min(query_start_idx + 1, seq_len - 1)
    else:
        first_query_token = 2 * seq_len // 3  # Fallback

    # Pre-action token (for generation scenarios)
    pre_action_token = None
    if include_pre_action:
        # Look for {"action":" pattern
        action_idx = find_substring_token_idx(tokens, tokenizer, '{"action":"', find_last=True)
        if action_idx is not None:
            pre_action_token = action_idx

    return TokenSpans(
        last_map_token=last_map_token,
        last_prompt_token=last_prompt_token,
        first_goal_token=first_goal_token,
        first_query_token=first_query_token,
        pre_action_token=pre_action_token,
        seq_len=seq_len,
    )


def get_token_position(spans: TokenSpans, position_name: str) -> int:
    """Get token index for a named position.

    Args:
        spans: TokenSpans instance
        position_name: One of "last_map_token", "last_prompt_token",
                      "pre_action_token", "first_goal_token", "first_query_token"

    Returns:
        Token index
    """
    if position_name == "last_map_token":
        return spans.last_map_token
    elif position_name == "last_prompt_token":
        return spans.last_prompt_token
    elif position_name == "pre_action_token":
        if spans.pre_action_token is None:
            raise ValueError("pre_action_token not computed")
        return spans.pre_action_token
    elif position_name == "first_goal_token":
        return spans.first_goal_token
    elif position_name == "first_query_token":
        return spans.first_query_token
    else:
        raise ValueError(f"Unknown position: {position_name}")


if __name__ == "__main__":
    print("Token spans module loaded.")
    print("Requires a tokenizer to test. Example usage:")
    print()
    print('  from transformers import AutoTokenizer')
    print('  tokenizer = AutoTokenizer.from_pretrained("gpt2")')
    print('  spans = compute_token_spans(prompt_text, tokenizer)')
    print('  print(f"Last map token: {spans.last_map_token}")')
