# Strata

**LLM-agnostic, model-free, reversible context compaction.**
Strata shrinks a chat transcript (OpenAI or Anthropic message format) before it is sent to *any*
model, while trying to keep everything an answer might hinge on. It has no runtime dependencies
(tiktoken is optional), runs in ~25 ms per conversation, and never calls an LLM.

```python
from strata import compact, Store

store = Store("strata_store.json")          # originals, so nothing is lost for good
res = compact(messages, store=store)        # adaptive mode (default)
res = compact(messages, ratio=0.25)         # or: hard budget, 25% of original
res = compact(messages, budget=8000)        # or: absolute token budget
client.chat.completions.create(model=..., messages=res.messages)
```

```bash
python -m strata compact convo.json -o out.json --store s.json      # messages JSON
some-command | python -m strata pipe --ratio 0.3 --query "why fail"  # any text
python -m strata recall 3fa9c2b1 --store s.json --grep ERROR         # undo elision
```

Drop-in wrappers: `strata.adapters.wrap_openai(client)` / `wrap_anthropic(client)`. They compact
each request and add a `strata_recall` tool whenever something was elided.

## How it differs from existing tools

| | approach | unit of decision | needs a model | reversible |
|---|---|---|---|---|
| **RTK** | per-command output filters (`rtk git log`, `rtk pytest`…) | one command's output | no | partial (tee log) |
| **Headroom** | per-message content transforms (JSON crusher, ML “Kompress”, CCR) | one message | optional | yes (CCR) |
| **LLMLingua / Selective Context** | token pruning by small-LM perplexity | tokens | yes | no |
| **Summarizing compaction** (Claude Code `/compact`, MemGPT, LangChain summary memory) | LLM writes a summary | whole history | yes (expensive) | no |
| **Strata** | **multi-resolution ladder per message + global budget allocation** | **whole conversation** | **no** | **yes** |

The core idea: every compressible span gets a **fidelity ladder** of renditions:

| level | what it is |
|---|---|
| L0 | verbatim |
| L1 | *structural*: no information removed, only redundancy (ANSI/progress bars, JSON → table with constant columns hoisted, Drain-style log template folding) |
| L2 / L3 | salient extracts (~45% / ~20%), with `…[+n ref=…]` markers and a line count |
| SKEL | for repeated records (git log, failure lists): every record's header, bodies dropped |
| DUP / SUP | exact repeat, or superseded earlier version of a later copy (only its differing lines kept) |
| L4 | one-line gist with ref |

Each rendition has a token cost and a **fidelity**: the share of the unit's *novel salience* it
keeps. Every message has an importance weight (role, recency, relevance to the current query,
whether later turns refer to its anchors). A greedy **multiple-choice knapsack** then picks one
rendition per message for the whole conversation. With a budget it maximises value within it.
Without one it buys tokens while their marginal value exceeds a price `lam`, never going below
`min_fidelity`. So a 30k-token log can drop to 1k while a short user instruction stays verbatim.

Signals that make this work without a model:

- **Anomaly-preserving folding.** Lines are grouped by template (numbers, hashes and timestamps
  masked), but outliers are kept: a lone `502` among `200`s, a `9431ms` among `40ms`, rare
  templates.
- **Table profiles.** Categorical columns keep value counts (`status{active:239,suspended:1}`), and
  rows with rare values or numeric extremes are flagged, so aggregates and needles survive
  thinning.
- **Surprise-weighted cues.** "error/failed" only scores if it's rare *in that output*, so a git
  log full of "fix: … failed" commits doesn't drown everything else.
- **Pins.** User directives ("must", "never", "we decided…") are kept at every level.
- **Cross-message dedup.** Repeated sentences or outputs lose value after their first appearance.
  Re-read files keep the latest copy plus the diff of older ones.
- **Reversibility.** Originals go to a content-addressed `Store`, and markers carry `ref=` ids the
  model can recall with the `strata_recall` tool.

## Benchmark (vs RTK and Headroom)

`bench/` builds 6 agent sessions from **real command output** (git log/grep/find/file reads on a
real repo, a real pytest run) plus planted facts (incident logs, API JSON, config edits, a long
planning chat). There are 36 questions whose gold answers are computed from the data. Each method's
output is rendered to the same transcript and token-counted with tiktoken `o200k_base`. Claude
Haiku answers the questions from the compressed transcript, 3 trials each (108 answers per method).
RTK is applied at the command level, the way it's actually used (`rtk git log`, `rtk pytest`,
`rtk log`, `rtk json`, `rtk read`).

**Query-blind** (compaction happens before the questions are known, the "memory" case):

| method | tokens | saved | fact survival | QA accuracy |
|---|---:|---:|---:|---:|
| full context | 89,281 | 0% | 100% | 99.1% |
| RTK | 16,446 | 81.6% | 77.8% | 71.3% |
| Headroom | 31,737 | 64.5% | 83.3% | 85.2% |
| **Strata (adaptive)** | **18,962** | **78.8%** | **97.2%** | **92.6%** |
| Strata @25% budget | 13,826 | 84.5% | 75.0% | 72.2% |
| Strata @10% budget | 7,627 | 91.5% | 66.7% | 64.8% |
| RTK → Strata | 13,567 | 84.8% | 77.8% | 72.2% |
| sliding window (same tokens as Strata) | 5,943 | 93.3% | 36.1% | 33.3% |

**Query-aware** (questions are the latest user turn when compaction runs, the agent-loop case):
Strata 97.2% QA at 72.5% saved. Headroom gets 86.1% at 64.1%, RTK 75.0% at 81.2%, full context
100%.

**With recall** (the reader may request `ref`s once): Strata@25% goes from 72.2% to **91.7%** and
Strata@10% from 64.8% to **79.6%**. Each recall costs an extra round trip.

Compression time over all 6 sessions: Strata ~155 ms, Headroom ~1–2 s (in-process `compress()`),
RTK free at read time.

Reproduce: `python bench/build_corpus.py && python bench/run.py --trials 3 [--query-aware] [--recall]`
(reports land in `bench/results/`).

### Honest caveats

- 6 scenarios / 36 questions is a small benchmark, and I built it while developing Strata. Several
  heuristics (table profiles, record skeletons) were added after seeing failures on it. The
  failures were generic (aggregates over thinned tables, record binding in git log), but a held-out
  corpus is the next thing to add.
- RTK is a different kind of tool: it is a command proxy whose summaries are designed for "did it
  pass/fail?". It is excellent on pytest output but drops needles in logs and JSON. Strata stacked
  after RTK can't recover what RTK already removed.
- Headroom's CCR retrieval was not exercised in the recall run, which only tested Strata's store.
- Hard budgets (`ratio=0.1`) trade accuracy for tokens like any lossy method. Adaptive mode is the
  recommended default.

## Layout

```
strata/
  core.py        compact(): unit extraction, weighting, dedup, knapsack allocation
  ladder.py      fidelity ladder per unit
  structural.py  lossless-ish L1 transforms (JSON tables, template folding, cleanup)
  analyze.py     content detection, anchors, salience, record detection
  messages.py    OpenAI/Anthropic message adapters (tool calls untouched)
  store.py       content-addressed originals + recall tool schemas
  adapters.py    wrap_openai / wrap_anthropic
tests/           pytest suite (22 tests)
bench/           corpus builder, runner, Headroom shim, results
```
