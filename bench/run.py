"""Benchmark: full context vs RTK vs Headroom vs ctxladder (vs a sliding-window baseline).

Metrics per method, over all scenarios:
  tokens     - tiktoken o200k over an identical transcript rendering
  survival   - share of gold answers still literally present in the context
  qa         - share of questions a reader LLM answers correctly from it
  latency    - compression wall time

  python bench/run.py [--no-llm] [--model haiku] [--methods a,b]
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tiktoken

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from ctxladder import compact  # noqa: E402

HEADROOM_PY = os.environ.get("HEADROOM_PY",
                             os.path.expanduser("~/.local/pipx/venvs/headroom-ai/bin/python"))
# Any command that reads a prompt on stdin and prints the answer works as the reader.
DEFAULT_READER = ("claude -p --model {model} --tools '' --setting-sources '' "
                  "--system-prompt 'You are a precise reading-comprehension assistant.'")
READER = DEFAULT_READER
CACHE = HERE / ".llm_cache.json"
_LOCK = threading.Lock()
enc = tiktoken.get_encoding("o200k_base")
ntok = lambda s: len(enc.encode(s, disallowed_special=()))


# ------------------------------------------------------------------ message building
def to_openai(msgs, variant):
    """Corpus -> OpenAI chat format with real tool_calls. variant: raw | rtk."""
    out, k = [], 0
    for m in msgs:
        if m["role"] == "tool":
            k += 1
            cid = f"call_{k}"
            out.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": m["name"], "arguments": "{}"}}]})
            body = m["raw"] if variant == "raw" or m.get("rtk") is None else m["rtk"]
            out.append({"role": "tool", "tool_call_id": cid, "content": body})
        else:
            out.append(dict(m))
    return out


def text_of(c):
    if isinstance(c, str) or c is None:
        return c or ""
    return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in c)


def render(msgs):
    parts = []
    for i, m in enumerate(msgs):
        if m.get("tool_calls"):
            calls = ", ".join(tc["function"]["name"] + "()" for tc in m["tool_calls"])
            parts.append(f"[#{i} assistant → tool call: {calls}]")
            continue
        parts.append(f"[#{i} {m['role']}]\n{text_of(m.get('content'))}")
    return "\n\n".join(parts)


# ------------------------------------------------------------------ methods
def m_full(msgs):
    return to_openai(msgs, "raw"), 0.0


def m_rtk(msgs):
    return to_openai(msgs, "rtk"), 0.0  # RTK cost is paid at command time; captured already


def _headroom(msgs, **kw):
    req = {"messages": msgs, "kwargs": {"model": "claude-sonnet-4-5-20250929", **kw}}
    r = subprocess.run([HEADROOM_PY, str(HERE / "hr_compress.py")], input=json.dumps(req),
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    d = json.loads(r.stdout)
    return d["messages"], d["ms"]


def m_headroom(msgs):
    return _headroom(to_openai(msgs, "raw"))


def m_headroom_aggr(msgs):
    return _headroom(to_openai(msgs, "raw"), compress_user_messages=True, protect_recent=2,
                     target_ratio=0.25)


def _ladder(msgs, variant="raw", **kw):
    t0 = time.perf_counter()
    res = compact(to_openai(msgs, variant), count=ntok, **kw)
    return res.messages, (time.perf_counter() - t0) * 1000


def m_ladder(msgs):
    return _ladder(msgs)


def m_ladder25(msgs):
    return _ladder(msgs, ratio=0.25)


def m_ladder10(msgs):
    return _ladder(msgs, ratio=0.10)


def m_rtk_ladder(msgs):
    return _ladder(msgs, "rtk")


METHODS = {"full": m_full, "rtk": m_rtk, "headroom": m_headroom, "headroom_aggr": m_headroom_aggr,
           "ctxladder": m_ladder, "ctxladder@25%": m_ladder25, "ctxladder@10%": m_ladder10,
           "rtk+ctxladder": m_rtk_ladder}


def truncate_to(msgs_full, budget):
    """Sliding window baseline: drop the oldest messages until under budget."""
    msgs = list(msgs_full)
    while len(msgs) > 1 and ntok(render(msgs)) > budget:
        msgs.pop(0)
        while msgs and msgs[0]["role"] == "tool":
            msgs.pop(0)
    return msgs


# ------------------------------------------------------------------ scoring
def hit(gold, text):
    for g in gold:
        if re.search(r"(?<![\w])" + re.escape(g) + r"(?![\d])", text, re.I):
            return True
    return False


PROMPT = """Below is the transcript of an earlier AI-agent working session. Some content in it may have been \
abbreviated by a context-compression system. Using ONLY the transcript, answer the questions. Keep each \
answer short (a value, name or identifier). If the transcript does not contain the answer, reply "unknown".
Respond with a JSON object mapping question number (string) to answer, and nothing else.

<transcript>
{t}
</transcript>

Questions:
{q}"""


RECALL_NOTE = """
Some elided content carries a marker like ref=<id>. If an answer needs elided content, instead of answering you may reply with ONLY lines of the form: RECALL <id> <regex>   (at most 3 lines). The matching original lines will then be provided."""


def ask(prompt, model, trial=0):
    key = hashlib.sha256((model + prompt + (f"#t{trial}" if trial else "")).encode()).hexdigest()
    with _LOCK:
        cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    if key in cache:
        return cache[key]
    for attempt in range(3):
        r = subprocess.run(READER.format(model=model), shell=True,
                           input=prompt, capture_output=True, text=True, timeout=300,
                           cwd=str(HERE))
        out = r.stdout.strip()
        if "RECALL " in out and "{" not in out:
            ans = {"_recall": re.findall(r"RECALL\s+(\w+)\s*(.*)", out)}
            with _LOCK:
                cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
                cache[key] = ans
                CACHE.write_text(json.dumps(cache))
            return ans
        mt = re.search(r"\{.*\}", out, re.S)
        if mt:
            try:
                ans = json.loads(mt.group(0))
                with _LOCK:
                    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
                    cache[key] = ans
                    CACHE.write_text(json.dumps(cache))
                return ans
            except Exception:
                pass
        time.sleep(2)
    return {"_error": out[-300:]}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--methods", default=",".join(list(METHODS) + ["window"]))
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--corpus", default="corpus", help="corpus (dev) or heldout")
    ap.add_argument("--reader-cmd", default=DEFAULT_READER,
                    help="shell command: prompt on stdin -> answer on stdout; {model} is substituted")
    ap.add_argument("--query-aware", action="store_true",
                    help="put the questions in the final user turn BEFORE compaction")
    ap.add_argument("--recall", action="store_true", help="let the reader RECALL refs (ctxladder store)")
    a = ap.parse_args()
    global READER
    READER = a.reader_cmd
    methods = a.methods.split(",")
    if not os.path.exists(HEADROOM_PY):
        methods = [m for m in methods if not m.startswith("headroom")]
        print("headroom not found (set HEADROOM_PY) - skipping", file=sys.stderr)
    corpus = json.loads((HERE / f"{a.corpus}.json").read_text())

    if a.query_aware:
        for sc in corpus.values():
            qs = "\n".join(f"{i + 1}. {qa['q']}" for i, qa in enumerate(sc["qa"]))
            sc["messages"] = sc["messages"][:-1] + [{"role": "user", "content": "Answer these:\n" + qs}]
    tag = a.corpus + "_" + a.model + ("_qaware" if a.query_aware else "") + ("_recall" if a.recall else "")
    from ctxladder.core import _ref
    stores = {}
    for sname, sc in corpus.items():
        stores[sname] = {}
        for m in sc["messages"]:
            for v in (m.get("raw"), m.get("rtk"), m.get("content")):
                if isinstance(v, str):
                    stores[sname][_ref(v)] = v
    rows = {}       # (method, scenario) -> dict
    for sname, sc in corpus.items():
        ctxladder_tokens = None
        for meth in methods:
            if meth == "window":
                continue
            msgs, ms = METHODS[meth](sc["messages"])
            t = render(msgs)
            rows[(meth, sname)] = {"text": t, "tokens": ntok(t), "ms": ms}
            if meth == "ctxladder":
                ctxladder_tokens = ntok(t)
        if "window" in methods:
            budget = ctxladder_tokens or ntok(render(to_openai(sc["messages"], "raw"))) // 4
            t = render(truncate_to(to_openai(sc["messages"], "raw"), budget))
            rows[("window", sname)] = {"text": t, "tokens": ntok(t), "ms": 0.0}
        for meth in methods:
            r = rows[(meth, sname)]
            r["survival"] = [hit(qa["a"], r["text"]) for qa in sc["qa"]]

    if not a.no_llm:
        def solve(job):
            (meth, sname), prompt, trial = job
            use_recall = a.recall and "ctxladder" in meth
            p = prompt + (RECALL_NOTE if use_recall else "")
            ans = ask(p, a.model, trial)
            if "_recall" in ans and use_recall:
                got = []
                for ref, rx in ans["_recall"][:3]:
                    text = stores[sname].get(ref, "")
                    try:
                        lines = [l for l in text.splitlines() if re.search(rx.strip() or ".", l, re.I)]
                    except re.error:
                        lines = [l for l in text.splitlines() if rx.strip() in l]
                    got.append(f"[recalled ref={ref} /{rx.strip()}/]\n" + "\n".join(lines[:60]))
                ans = ask(prompt + "\n\nRecalled content:\n" + "\n\n".join(got) +
                          "\n\nNow answer all questions as JSON.", a.model, trial)
                ans["_recalled"] = True
            return ans

        jobs = []
        for (meth, sname), r in rows.items():
            qs = "\n".join(f"{i + 1}. {qa['q']}" for i, qa in enumerate(corpus[sname]["qa"]))
            for t in range(a.trials):
                jobs.append(((meth, sname), PROMPT.format(t=r["text"], q=qs), t))
        with ThreadPoolExecutor(8) as ex:
            answers = list(ex.map(solve, jobs))
        for (key, _, t), ans in zip(jobs, answers):
            qa = corpus[key[1]]["qa"]
            rows[key].setdefault("answers", []).append(ans)
            rows[key].setdefault("qa", []).extend(
                hit(q["a"], str(ans.get(str(i + 1), ""))) for i, q in enumerate(qa))

    # ---------------- report
    scen = list(corpus)
    full_tok = sum(rows[("full", s)]["tokens"] for s in scen) if "full" in methods else None
    lines = [f"Corpus: {a.corpus} · Reader: {a.model} · trials: {a.trials} · query-aware: {a.query_aware} · recall: {a.recall}", "",
             f"| method | tokens | saved vs full | fact survival | QA accuracy | compress ms |",
             "|---|---:|---:|---:|---:|---:|"]
    summary = {}
    for meth in methods:
        tok = sum(rows[(meth, s)]["tokens"] for s in scen)
        surv = [x for s in scen for x in rows[(meth, s)]["survival"]]
        qa = [x for s in scen for x in rows[(meth, s)].get("qa", [])]
        ms = sum(rows[(meth, s)]["ms"] for s in scen)
        saved = f"{100 * (1 - tok / full_tok):.1f}%" if full_tok else "-"
        qa_s = f"{100 * sum(qa) / len(qa):.1f}% ({sum(qa)}/{len(qa)})" if qa else "-"
        lines.append(f"| {meth} | {tok:,} | {saved} | {100 * sum(surv) / len(surv):.1f}% | {qa_s} | {ms:.0f} |")
        summary[meth] = {"tokens": tok, "survival": sum(surv) / len(surv),
                         "qa": (sum(qa) / len(qa)) if qa else None, "ms": ms}
    per = ["", "Per-scenario tokens / QA correct:", "",
           "| scenario | " + " | ".join(methods) + " |", "|---|" + "---:|" * len(methods)]
    for s in scen:
        cells = []
        for meth in methods:
            r = rows[(meth, s)]
            q = f" · {sum(r['qa']) / a.trials:.1f}/{len(r['qa']) // a.trials}" if "qa" in r else f" · surv {sum(r['survival'])}/{len(r['survival'])}"
            cells.append(f"{r['tokens']:,}{q}")
        per.append(f"| {s} | " + " | ".join(cells) + " |")
    report = "\n".join(lines + per)
    print(report)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / f"report_{tag}.md").write_text(report + "\n")
    (out / f"details_{tag}.json").write_text(json.dumps(
        {f"{m}|{s}": {k: v for k, v in r.items() if k != "text"} for (m, s), r in rows.items()}, indent=1))
    for (m, s), r in rows.items():
        (out / "contexts").mkdir(exist_ok=True)
        (out / "contexts" / f"{a.corpus}__{s}__{m.replace('%', 'pct').replace('+', '_')}.txt").write_text(r["text"])


if __name__ == "__main__":
    main()
