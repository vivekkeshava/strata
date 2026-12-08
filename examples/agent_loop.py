"""A complete agent loop with ctxladder compaction + recall (OpenAI-compatible API).

    pip install openai git+https://github.com/vivekkeshava/ctxladder
    OPENAI_API_KEY=... python examples/agent_loop.py

Works with any OpenAI-compatible endpoint (vLLM, Ollama, OpenRouter, ...) via base_url.
The same pattern applies to Anthropic with RECALL_TOOL_ANTHROPIC.
"""
import json
import subprocess

from openai import OpenAI

from ctxladder import RECALL_TOOL_OPENAI, Store, compact

MODEL = "gpt-4o-mini"
client = OpenAI()
store = Store("ctxladder_store.json")

SHELL_TOOL = {"type": "function", "function": {
    "name": "shell", "description": "Run a read-only shell command.",
    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}}

messages = [{"role": "system", "content": "You are a careful engineering assistant."},
            {"role": "user", "content": "Look at the last 200 lines of /var/log/system.log and tell "
                                        "me if anything unusual happened."}]

for _ in range(8):
    res = compact(messages, store=store)            # adaptive; add budget= for a hard ceiling
    tools = [SHELL_TOOL] + ([RECALL_TOOL_OPENAI] if res.refs else [])
    reply = client.chat.completions.create(model=MODEL, messages=res.messages, tools=tools).choices[0].message
    messages.append(reply.model_dump(exclude_none=True))   # keep the FULL history; compact per call
    if not reply.tool_calls:
        print(reply.content)
        print(f"\n[ctxladder] last call: {res.tokens_before} -> {res.tokens_after} tokens, levels={res.levels}")
        break
    for call in reply.tool_calls:
        args = json.loads(call.function.arguments)
        if call.function.name == "ctxladder_recall":
            out = store.recall(args["ref"], args.get("grep"), max_chars=20000)
        else:
            out = subprocess.run(args["cmd"], shell=True, capture_output=True, text=True).stdout
        messages.append({"role": "tool", "tool_call_id": call.id, "content": out})

store.save()
