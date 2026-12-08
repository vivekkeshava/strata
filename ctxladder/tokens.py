"""Pluggable token counting.

ctxladder never needs a model. Token counts only steer the budget allocator, so a
cheap estimate is fine; tiktoken is used when it is installed, and any callable
``str -> int`` can be passed in (e.g. a provider's own tokenizer).
"""
from __future__ import annotations

import re
from typing import Callable, Optional

TokenCounter = Callable[[str], int]

_PIECES = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]|\s+")


def heuristic_count(text: str) -> int:
    """Model-free estimate, typically within ~10% of BPE tokenizers."""
    n = 0
    for p in _PIECES.findall(text):
        c = p[0]
        if c.isalpha():
            n += 1 + (len(p) - 1) // 5
        elif c.isdigit():
            n += 1 + (len(p) - 1) // 3
        elif c.isspace():
            n += p.count("\n") if "\n" in p else (1 if len(p) > 1 else 0)
        else:
            n += 1
    return n


def default_counter(prefer: Optional[str] = "o200k_base") -> TokenCounter:
    try:  # optional dependency
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding(prefer or "o200k_base")
        return lambda s: len(enc.encode(s, disallowed_special=())) if s else 0
    except Exception:
        return heuristic_count
