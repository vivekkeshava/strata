"""Thin, optional wrappers. The core never imports any provider SDK.

    client = wrap_openai(OpenAI(), ratio=0.4)       # any OpenAI-compatible endpoint
    client = wrap_anthropic(Anthropic(), lam=0.004)

Both rewrite ``messages`` right before the request, add the ``ctxladder_recall``
tool when something was elided, and expose ``client.ctxladder_store`` so your
tool loop can answer recall calls with ``store.recall(ref, grep)``.
"""
from __future__ import annotations

from typing import Any

from .core import compact
from .store import RECALL_TOOL_ANTHROPIC, RECALL_TOOL_OPENAI, Store


def _wrap(create, tool, store: Store, system_kw: bool, opts: dict):
    def wrapped(*args: Any, **kwargs: Any):
        msgs = kwargs.get("messages")
        if msgs:
            if system_kw and isinstance(kwargs.get("system"), str):
                pass  # Anthropic system prompt is separate and never compacted
            res = compact(msgs, store=store, **opts)
            kwargs["messages"] = res.messages
            if res.refs:
                tools = list(kwargs.get("tools") or [])
                if not any((t.get("name") or t.get("function", {}).get("name")) == "ctxladder_recall"
                           for t in tools):
                    tools.append(tool)
                kwargs["tools"] = tools
        return create(*args, **kwargs)
    return wrapped


def wrap_openai(client: Any, store: Store = None, **opts: Any) -> Any:
    store = store or Store()
    comp = client.chat.completions
    comp.create = _wrap(comp.create, RECALL_TOOL_OPENAI, store, False, opts)
    client.ctxladder_store = store
    return client


def wrap_anthropic(client: Any, store: Store = None, **opts: Any) -> Any:
    store = store or Store()
    client.messages.create = _wrap(client.messages.create, RECALL_TOOL_ANTHROPIC, store, True, opts)
    client.ctxladder_store = store
    return client
