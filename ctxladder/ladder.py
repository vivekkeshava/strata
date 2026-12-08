"""Build the fidelity ladder for one unit.

Every unit gets a set of renditions, from verbatim down to a one-line gist.
Each rendition carries its token cost and its *fidelity*: the share of the
unit's salience mass (see ``analyze.line_score``) that it still contains. The
allocator then trades fidelity against tokens across the whole conversation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List

from .analyze import (_DIRECTIVE, _ERR, line_score, record_headers, split_segments,
                      surprise_weight)
from .structural import structural
from .tokens import TokenCounter


_TABLE_HEAD = re.compile(r"^(?:[\w.-]+: )?\[\d+ rows\]")


@dataclass
class Rendition:
    level: str      # L0 verbatim, L1 structural, L2/L3 salient extracts, L4 gist, DUP/SUP
    text: str
    tokens: int
    fidelity: float


def _fid(scores: List[float], chosen) -> float:
    """Share of the unit's *novel* salience that `chosen` keeps. Segments at the
    0.05 floor (blank, noise, already said earlier) carry nothing to lose."""
    total = sum(max(0.0, x - 0.05) for x in scores)
    if total <= 1e-9:
        return 1.0
    return sum(max(0.0, scores[i] - 0.05) for i in chosen) / total


def _select(segs: List[str], scores: List[float], seg_tok: List[int], target: int,
            ref: str, joiner: str) -> (str, float):
    order = sorted(range(len(segs)), key=lambda i: (-scores[i], i))
    chosen, used = set(), 0
    for i in order:
        if used >= target and chosen:
            break
        if scores[i] <= 0.05:
            continue
        chosen.add(i)
        used += seg_tok[i]
    out, last, first_marker = [], -1, True
    if joiner == "\n" and len(segs) >= 8:
        out.append(f"[{len(segs)} lines total, {len(chosen)} shown]")
    for i in sorted(chosen):
        gap = i - last - 1
        if gap > 0:
            out.append(f"…[+{gap} ref={ref}]" if first_marker else f"…[+{gap}]")
            first_marker = False
        out.append(segs[i])
        last = i
    tail = len(segs) - 1 - last
    if tail > 0:
        out.append(f"…[+{tail} ref={ref}]" if first_marker else f"…[+{tail}]")
    return joiner.join(out), _fid(scores, chosen)


def build_ladder(text: str, kind: str, ref: str, label: str, count: TokenCounter,
                 query: Dict[str, float], pins: List[str] = (),
                 seen: set = None) -> (List[Rendition], float):
    """Returns (renditions sorted by decreasing tokens, salience mass)."""
    l0 = Rendition("L0", text, count(text), 1.0)
    flagged: set = set()
    l1_text = structural(text, kind, flagged)
    l1_text = re.sub(r"…\[(\d+ [^\]\n]*)\]", lambda m: f"…[{m.group(1)} ref={ref}]", l1_text, count=1)
    l1 = Rendition("L1", l1_text, count(l1_text), 0.995)
    segs = split_segments(l1_text, kind)
    joiner = " " if (kind == "prose" and "\n" not in l1_text) else "\n"
    n = len(segs)
    ew, dw = surprise_weight(segs, _ERR), surprise_weight(segs, _DIRECTIVE)
    scores = [line_score(s, i, n, kind, query, ew, dw) for i, s in enumerate(segs)]
    rec = record_headers(segs) if kind != "json" else {}
    for i, b in rec.items():
        scores[i] += b
    # table headers are structural: always keep
    for i, sg in enumerate(segs):
        if _TABLE_HEAD.match(sg):
            scores[i] = 50.0
            if i + 1 < n:
                scores[i + 1] = 50.0
    if n > 1 and segs[0].startswith("{") and segs[0].endswith("}"):
        scores[0] += 5.0     # top-level JSON scalars (page, total, ...)
    for i, s in enumerate(segs):
        if seen is not None and len(s.strip()) >= 30:
            key = " ".join(s.split()).lower()
            if key in seen:          # already said earlier in the conversation
                scores[i] = 0.05
                continue
            seen.add(key)
        if s in flagged:
            scores[i] += 6.0
        if any(p in s for p in pins):
            scores[i] += 25.0
    mass = sum(max(0.0, x - 0.05) for x in scores)
    seg_tok = [count(s) + 1 for s in segs]

    ladder = [l0, l1]
    if n > 3:
        for lvl, frac in (("L2", 0.45), ("L3", 0.2)):
            t, fid = _select(segs, scores, seg_tok, int(l1.tokens * frac), ref, joiner)
            ladder.append(Rendition(lvl, t, count(t), fid * 0.99))
    if len(rec) >= 10:
        # skeleton: every record's header block, bodies dropped (auto "--oneline")
        keep = set(rec) | {i for i, s in enumerate(segs) if s in flagged}
        t, _ = _select(segs, [scores[i] if i in keep else 0.0 for i in range(n)], seg_tok,
                       10 ** 9, ref, joiner)
        fid = _fid(scores, keep)
        ladder.append(Rendition("SKEL", t, count(t), fid * 0.99))
    # gist: header + the two most salient segments, clipped
    top = sorted(range(n), key=lambda i: (-scores[i], i))[:2]
    keys = [segs[i].strip()[:160] for i in sorted(top) if segs[i].strip()]
    gist = f"[{label} ref={ref} ~{l0.tokens}tok elided] " + " ⏐ ".join(keys)
    gfid = _fid(scores, top)
    ladder.append(Rendition("L4", gist, count(gist), min(gfid, 0.98) * 0.9))

    # keep only renditions that are meaningfully cheaper than the next richer one
    ladder = [r for r in ladder if r.level == "L0" or r.tokens < l0.tokens]
    ladder.sort(key=lambda r: -r.tokens)
    pruned: List[Rendition] = []
    for r in ladder:
        if not pruned or r.tokens <= pruned[-1].tokens * 0.9:
            pruned.append(r)
        elif r.fidelity > pruned[-1].fidelity:
            pruned[-1] = r
    return pruned, mass
