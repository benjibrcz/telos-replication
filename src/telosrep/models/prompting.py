from __future__ import annotations

import re


_INT_RE = re.compile(r"-?\d+")
_CHOICE_RE = re.compile(r"\b([ABCD])\b", re.IGNORECASE)


def parse_action_id(text: str, *, n_actions: int) -> int | None:
    """
    Parse an integer action id from model output.
    Returns None if parsing fails or id is out of range.
    """
    # Prefer parsing after "FINAL=" if present (strongly constrained format).
    tail = text.split("FINAL=", 1)[1] if "FINAL=" in text else text

    # First, try multiple-choice A/B/C/D.
    m_choice = _CHOICE_RE.search(tail)
    if m_choice:
        ch = m_choice.group(1).upper()
        a = {"A": 0, "B": 1, "C": 2, "D": 3}[ch]
    else:
        # Fallback: parse an integer.
        m_int = _INT_RE.search(tail)
        if not m_int:
            return None
        try:
            a = int(m_int.group(0))
        except ValueError:
            return None
    if 0 <= a < n_actions:
        return a
    return None


