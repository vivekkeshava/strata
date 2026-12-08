<div align="center">

# ctxladder

**Adaptive context compaction for LLM apps and agents.**
Model-free · provider-agnostic · reversible · ~15–25 ms per conversation · zero dependencies

[Quick start](#quick-start) · [Why adaptive](#why-adaptive) · [How it works](#how-it-works) · [Benchmarks](#benchmarks) · [Limitations](#limitations--roadmap)

<img src="docs/heldout.svg" alt="Held-out benchmark: tokens saved vs questions answered correctly for ctxladder, Headroom, RTK, full context and a sliding window" width="920">

</div>

Agent transcripts are mostly redundancy: 700-line access logs where one line matters, JSON
dumps of 240 near-identical records, the same file read three times, assistant filler repeated
every turn. ctxladder rewrites a chat transcript just before it is sent to **any** model, so you pay
for the information, not the bulk. It needs no model, no GPU and no API key.

## Quick start

```bash
pip install git+https://github.com/vivekkeshava/ctxladder       # + [tiktoken] for exact counts
```

```python
from ctxladder import compact, Store

store = Store("ctxladder_store.json")           # keeps originals, so compaction is reversible
res = compact(messages, store=store)            # adaptive: sizes itself to the content
print(res.tokens_before, "->", res.tokens_after, res.levels)

client.chat.completions.create(model=MODEL, messages=res.messages)   # any provider
```

Works on OpenAI-style messages (`role: tool`, `tool_calls`) and Anthropic content blocks
(`tool_use` / `tool_result`). Tool calls, images and message structure are never altered, so the
result is always a valid request for the same API.

**Drop-in wrappers** compact every request and add a `ctxladder_recall` tool when something was elided:

```python
from ctxladder.adapters import wrap_openai, wrap_anthropic
client = wrap_openai(OpenAI())          # or wrap_anthropic(Anthropic())
# in your tool loop:  client.ctxladder_store.recall(ref, grep)
```

**CLI:**

```bash
ctxladder compact convo.json -o out.json --store s.json         # adaptive
ctxladder compact convo.json --ratio 0.25                       # with a 25% ceiling
kubectl get pods -o json | ctxladder pipe --query "crashloop"   # any text, as a pipe filter
ctxladder recall 3fa9c2b1 --store s.json --grep ERROR           # bring elided content back
```

See [`examples/agent_loop.py`](examples/agent_loop.py) for a complete tool loop with recall.

## Why adaptive

Most compactors take a fixed ratio ("keep 30%") or a fixed rule ("summarize when full"). The
right size depends on the content. A 30k-token log with one interesting line should shrink by
97%; a 2k-token config the user is editing shouldn't shrink at all.

ctxladder prices tokens instead. It keeps adding detail while the information gained per extra
token is worth it (`lam`, default `0.004`), and never thins any message below a quality floor
(`min_fidelity`, default `0.5`) unless a hard ceiling forces it. Each conversation gets the size
its content deserves:

| on the held-out set | full | ctxladder adaptive | saved |
|---|---:|---:|---:|
| Java service log with 3 stack traces | 17,504 | 3,639 | 79% |
| `git log --stat` + grep + find + file read | 10,253 | 6,776 | 34% |
| support chat (14 turns) | 596 | 489 | 18% |

Budgets are **ceilings, not targets**. `compact(msgs, ratio=0.25)` uses at most 25% and may stop
earlier. Pass `fill=True` to spend the whole budget. Setting `budget=` to your model's remaining
context window is the intended production setup.

## How it works

```
messages ──► units ──► fidelity ladder per unit ──► global allocator ──► compacted messages
                        L0  verbatim                    value / token      + Store(ref → original)
                        L1  structural (no info lost)   knapsack over
                        L2  salient ~45%                the WHOLE
                        L3  salient ~20%                conversation
                        SKEL record headers only
                        DUP/SUP repeat / superseded
                        L4  one-line gist + ref
```

1. **Ladder.** Every text span gets several renditions, each with a token cost and a fidelity
   score: the share of its *novel* salient content still present.
2. **Weights.** Each message is weighted by role, recency, relevance to the latest user turn,
   and whether later turns refer to its identifiers.
3. **Allocation.** A greedy multiple-choice knapsack picks one rendition per message for the
   *whole* conversation, by marginal value per token.

The model-free signals behind the scores:

| signal | what it catches |
|---|---|
| **Anomaly-preserving folding** | Log lines are grouped by template (numbers, hashes, timestamps masked). The fold keeps outliers: a lone `502` among `200`s, a `9431ms` among `40ms`, rare templates. |
| **JSON → tables** | Arrays of records become header + rows. Constant columns are hoisted, categorical columns get counts (`status{active:239,suspended:1}`), and rows with rare values or numeric extremes are flagged. |
| **Surprise weighting** | "error/failed" only counts if it's rare *in that output*, so a git log full of "fix: … failed" doesn't drown everything else. |
| **Record skeletons** | Repeated record structure (commits, failure lists) can collapse to each record's header block. |
| **Pins** | User directives ("must", "never", "we decided…") survive at every level. |
| **Cross-message dedup** | Repeated sentences and outputs lose value after first appearance. Re-read files keep the latest copy plus the diff of older ones. |
| **Reversibility** | Elisions carry `ref=` ids, and `Store.recall(ref, grep)` returns the original. |

### Compared to existing tools

| | approach | decides per | needs a model | reversible |
|---|---|---|---|---|
| [RTK](https://github.com/rtk-ai/rtk) | filters each CLI command's output | command | no | partly (tee log) |
| [Headroom](https://github.com/chopratejas/headroom) | content-aware transforms per message | message | optional | yes (CCR) |
| [LLMLingua](https://github.com/microsoft/LLMLingua) | token pruning by small-LM perplexity | token | yes | no |
| summarizing compaction (`/compact`, MemGPT, LangChain) | an LLM writes a summary | whole history | yes | no |
| **ctxladder** | multi-resolution ladder + global value/token allocation | **conversation** | **no** | **yes** |

These compose. RTK at the shell, ctxladder over the transcript, and a summarizer for truly long
horizons can all run together.

## Benchmarks

**Setup.** Agent sessions are built from real command output on pinned public repos (Flask,
OpenAlgo) and real pytest runs, plus planted facts. Gold answers are computed from the data.
Each method's output is rendered to an identical transcript and counted with tiktoken
`o200k_base`. Claude Haiku answers from the compressed transcript, 3 trials per question. RTK is
applied at the command level, the way it's used (`rtk git log`, `rtk pytest`, `rtk log`,
`rtk json`, `rtk read`). Headroom uses its in-process `compress()` with defaults.

### Held-out set (the headline)

7 sessions and 126 answers per method, built **after** ctxladder's code was frozen (git tag
[`heldout-freeze`](https://github.com/vivekkeshava/ctxladder/tree/heldout-freeze)) and never used for tuning (the project was named Strata then; the rename changed names only). It covers `git log --stat`,
`git show` diffs, Java stack traces, nested Kubernetes JSON, CSV, a support chat with a corrected
fact, and an iterative debug loop.

| method | tokens | saved | QA (blind) | QA (next question known) |
|---|---:|---:|---:|---:|
| full context | 60,392 | — | 99.2% | 98.4% |
| RTK | 27,859 | 53.9% | 74.6% | 73.8% |
| Headroom | 32,481 | 46.2% | **80.2%** | 79.4% |
| **ctxladder (adaptive)** | **17,973** | **70.2%** | 77.0% | **89.7%** † |
| ctxladder ≤25% | 8,930 | 85.2% | 73.8% | 77.0% |
| ctxladder ≤10% | 3,893 | 93.6% | 59.5% | 61.9% |
| sliding window | 4,510 | 92.5% | 19.0% | 38.9% |

† ctxladder spends 27,213 tokens (55.3% saved) when it knows the question: relevance raises the
value of related content.

**Reading it straight:**

- **Blind:** Headroom is 3 points more accurate while ctxladder sends 42% fewer tokens.
- **Question known:** ctxladder wins on both axes, +10 points over Headroom with more tokens saved.
- **With one recall round:** ctxladder goes to 80.2%, and ctxladder ≤10% to 69.8%.

<details>
<summary><b>Dev set</b> (6 sessions; used during development, so optimistic)</summary>

| method | tokens | saved | QA (blind) | QA (question known) | QA (blind + recall) |
|---|---:|---:|---:|---:|---:|
| full context | 89,268 | — | 99.1% | 100% | 99.1% |
| RTK | 16,387 | 81.6% | 73.1% | 75.0% | — |
| Headroom | 31,724 | 64.5% | 85.2% | 86.1% | — |
| **ctxladder (adaptive)** | 18,949 | 78.8% | **92.6%** | **97.2%** | 93.5% |
| ctxladder ≤25% | 10,519 | 88.2% | 69.4% | 83.3% | 88.9% |
| ctxladder ≤10% | 6,564 | 92.6% | 70.4% | 74.1% | 85.2% |
| sliding window | 5,943 | 93.3% | 33.3% | 30.6% | — |

The drop from 92.6% (dev) to 77.0% (held-out) on blind QA is the overfitting the held-out set was
built to expose. Trust the held-out numbers.
</details>

**Speed** (all 7 held-out sessions, Apple M-series laptop): ctxladder ~95 ms total, Headroom ~2 s, RTK free
at read time (it runs with the command).

**Reproduce:**

```bash
pip install -e ".[dev]"
python bench/build_corpus.py && python bench/build_heldout.py   # fetches pinned public repos
python bench/run.py --corpus heldout --trials 3 [--query-aware] [--recall]
python bench/run.py --reader-cmd "your-llm-cli --model {model}"  # any stdin→stdout LLM as reader
```

RTK must be on `PATH` when building corpora. Headroom is optional (`HEADROOM_PY=/path/to/python`).

## Limitations & roadmap

Found by the held-out set, not fixed yet (fixing them needs a fresh held-out set to measure honestly):

- **Diffs.** `git show` headers (author, stats) aren't treated as structural, and thinned diffs
  can't answer "how many lines/files changed". Planned: diff-aware L1 with per-file numstat.
- **Nested JSON.** Objects with nested lists (Kubernetes) become cells of JSON text, so rare
  values inside them aren't flagged. Planned: flatten to dotted paths before profiling.
- **CSV / TSV / Markdown tables** are treated as text, without column profiles or outlier rows.
  Planned: parse delimited text with the same table path as JSON.
- **Reader variance.** 3 trials of one small reader model. Results with stronger readers will
  differ.
- The benchmark is small (13 sessions, 234 answers per method per mode). PRs adding scenarios are
  very welcome.

## API

```python
compact(messages, *,
        budget=None,          # int: token ceiling for compressible text
        ratio=None,           # float: ceiling as a fraction of the original
        fill=False,           # spend the whole ceiling instead of stopping adaptively
        lam=0.004,            # price of a token: lower keeps more
        min_fidelity=0.5,     # adaptive quality floor per message
        query=None,           # what the next call is about (default: last user turn)
        protect_recent=2,     # last N messages are never thinned below L1
        count=None,           # str -> int token counter (default: tiktoken if installed, else heuristic)
        store=None)           # Store for originals / recall
-> CompactResult(messages, tokens_before, tokens_after, levels, refs, over_budget, elapsed_ms)

compact_text(text, ratio=0.4, query="")   # single blob
Store(path).recall(ref, grep=None)        # original (or matching lines) for a ref
RECALL_TOOL_OPENAI / RECALL_TOOL_ANTHROPIC   # tool schemas to expose recall to the model
```

## Development

```bash
pip install -e ".[dev]" && pytest -q     # 23 tests
```

MIT licensed.
