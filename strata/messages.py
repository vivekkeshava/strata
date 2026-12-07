"""Provider-neutral view of a conversation.

Accepts OpenAI-style (``content`` str / text parts, ``role: tool``) and
Anthropic-style (content blocks: text / tool_use / tool_result) messages and
exposes every compressible text span as a :class:`Unit` with a path that lets us
write the compacted text back without changing the message structure. Tool
calls, images and other blocks are left untouched, so the result is always a
valid request for the same provider.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, List, Tuple

Path = Tuple[Any, ...]


@dataclass
class Unit:
    msg_index: int
    role: str          # system | user | assistant | tool
    text: str
    path: Path         # keys from messages[msg_index] to the string
    tool_name: str = ""
    meta: dict = field(default_factory=dict)


def _tool_names(messages: List[dict]) -> dict:
    names = {}
    for m in messages:
        for tc in m.get("tool_calls") or []:
            fn = (tc.get("function") or {}).get("name", "")
            names[tc.get("id")] = fn
        if isinstance(m.get("content"), list):
            for b in m["content"]:
                if isinstance(b, dict) and b.get("type") == "tool_use":
                    names[b.get("id")] = b.get("name", "")
    return names


def extract_units(messages: List[dict]) -> List[Unit]:
    names = _tool_names(messages)
    units: List[Unit] = []
    for i, m in enumerate(messages):
        role = m.get("role", "user")
        c = m.get("content")
        if role == "tool":
            tname = names.get(m.get("tool_call_id"), m.get("name", ""))
        else:
            tname = ""
        if isinstance(c, str):
            units.append(Unit(i, role, c, ("content",), tname))
        elif isinstance(c, list):
            for j, b in enumerate(c):
                if not isinstance(b, dict):
                    continue
                t = b.get("type")
                if t == "text" and isinstance(b.get("text"), str):
                    units.append(Unit(i, role, b["text"], ("content", j, "text"), tname))
                elif t == "tool_result":
                    tn = names.get(b.get("tool_use_id"), "")
                    inner = b.get("content")
                    if isinstance(inner, str):
                        units.append(Unit(i, "tool", inner, ("content", j, "content"), tn))
                    elif isinstance(inner, list):
                        for k, ib in enumerate(inner):
                            if isinstance(ib, dict) and ib.get("type") == "text":
                                units.append(Unit(i, "tool", ib.get("text", ""),
                                                  ("content", j, "content", k, "text"), tn))
    return units


def apply_units(messages: List[dict], replacements: List[Tuple[Unit, str]]) -> List[dict]:
    out = copy.deepcopy(messages)
    for u, text in replacements:
        node = out[u.msg_index]
        for key in u.path[:-1]:
            node = node[key]
        node[u.path[-1]] = text
    return out


def fixed_text(messages: List[dict]) -> str:
    """Text we never rewrite (tool call arguments, tool_use inputs)."""
    import json

    parts = []
    for m in messages:
        for tc in m.get("tool_calls") or []:
            parts.append(json.dumps(tc.get("function", {})))
        if isinstance(m.get("content"), list):
            for b in m["content"]:
                if isinstance(b, dict) and b.get("type") == "tool_use":
                    parts.append(json.dumps(b.get("input", {})) + b.get("name", ""))
    return "\n".join(parts)
