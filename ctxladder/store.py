"""Content-addressed store of originals, so compaction is reversible.

Elided content carries ``ref=<id>`` markers. Expose :data:`RECALL_TOOL_OPENAI`
or :data:`RECALL_TOOL_ANTHROPIC` to the model and route calls to
:meth:`Store.recall` to let it pull back anything it needs.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, Optional


class Store:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.data: Dict[str, str] = {}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.data = json.load(f)

    def put(self, ref: str, text: str) -> None:
        self.data.setdefault(ref, text)

    def recall(self, ref: str, grep: Optional[str] = None, max_chars: Optional[int] = None) -> str:
        text = self.data.get(ref.strip())
        if text is None:
            return f"[ctxladder: unknown ref {ref}]"
        if grep:
            rx = re.compile(grep, re.I)
            text = "\n".join(l for l in text.splitlines() if rx.search(l))
        return text if max_chars is None or len(text) <= max_chars else text[:max_chars] + "\n…[truncated]"

    def save(self) -> None:
        if self.path:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f)
            os.replace(tmp, self.path)


_DESC = ("Retrieve content that was elided from the conversation to save tokens. "
         "Pass the ref id shown in a '[... ref=<id> ...]' marker. Optionally pass "
         "`grep` (regex) to fetch only matching lines.")
_PARAMS = {"type": "object",
           "properties": {"ref": {"type": "string"}, "grep": {"type": "string"}},
           "required": ["ref"]}
RECALL_TOOL_OPENAI = {"type": "function",
                      "function": {"name": "ctxladder_recall", "description": _DESC, "parameters": _PARAMS}}
RECALL_TOOL_ANTHROPIC = {"name": "ctxladder_recall", "description": _DESC, "input_schema": _PARAMS}
