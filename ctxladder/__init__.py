"""ctxladder: LLM-agnostic, model-free, reversible context compaction.

    from ctxladder import compact, Store
    res = compact(messages, ratio=0.4, store=Store("ctxladder.json"))
    client.chat.completions.create(model=..., messages=res.messages)
"""
from .core import CompactResult, compact
from .store import RECALL_TOOL_ANTHROPIC, RECALL_TOOL_OPENAI, Store
from .tokens import default_counter, heuristic_count


def compact_text(text: str, ratio: float = 0.4, query: str = "", **kw) -> str:
    """Compact a single blob (e.g. a tool output) — usable as a shell pipe filter."""
    msgs = [{"role": "tool", "content": text}, {"role": "user", "content": query or "."}]
    res = compact(msgs, ratio=ratio, query=query or None, protect_recent=0, **kw)
    return res.messages[0]["content"]


__all__ = ["compact", "compact_text", "CompactResult", "Store", "RECALL_TOOL_OPENAI",
           "RECALL_TOOL_ANTHROPIC", "default_counter", "heuristic_count"]
__version__ = "0.1.0"
