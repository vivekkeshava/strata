"""compact(): conversation-level, budget-aware, reversible compaction."""
from __future__ import annotations

import hashlib
import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .analyze import Idf, anchors, detect_kind, terms, _DIRECTIVE
from .ladder import Rendition, build_ladder
from .messages import Unit, apply_units, extract_units, fixed_text
from .store import Store
from .tokens import TokenCounter, default_counter

ROLE_WEIGHT = {"system": 3.0, "user": 1.6, "assistant": 1.0, "tool": 0.9}


@dataclass
class Plan:
    unit: Unit
    kind: str
    ref: str
    ladder: List[Rendition]
    weight: float
    floor: int            # index of the cheapest rendition allowed
    choice: int = 0


@dataclass
class CompactResult:
    messages: List[dict]
    tokens_before: int
    tokens_after: int
    levels: Dict[str, int] = field(default_factory=dict)
    refs: List[str] = field(default_factory=list)
    over_budget: bool = False
    elapsed_ms: float = 0.0

    @property
    def ratio(self) -> float:
        return self.tokens_after / self.tokens_before if self.tokens_before else 1.0


def _ref(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:8]


def _norm_lines(text: str) -> set:
    return {l.strip() for l in text.splitlines() if l.strip()}


def compact(messages: List[dict], *, budget: Optional[int] = None, ratio: Optional[float] = None,
            lam: float = 0.004, min_fidelity: float = 0.5, fill: bool = False, query: Optional[str] = None, protect_recent: int = 2,
            min_unit_tokens: int = 60, count: Optional[TokenCounter] = None,
            store: Optional[Store] = None) -> CompactResult:
    """Compact a chat transcript.

    Adaptive by default: ctxladder keeps buying detail (upgrading renditions)
    while the value gained per extra token is above ``lam``, so each
    conversation gets the size its content deserves. Lower ``lam`` = keep more.
    No unit drops below ``min_fidelity`` (share of its novel salient content
    kept) unless a ceiling forces it, so large outputs get thinned, not gisted.

    budget / ratio: an optional *ceiling* (absolute tokens, or a fraction of
        the original). Adaptive mode may stop well below it.
    fill: spend the whole ceiling instead of stopping at ``lam``.
    query: what the next model call is about; defaults to the last user turn.
    store: where originals go so elided content can be recalled losslessly.
    """
    t0 = time.perf_counter()
    count = count or default_counter()
    store = store if store is not None else Store()
    units = extract_units(messages)
    if not units:
        return CompactResult(messages, 0, 0)
    n_msgs = len(messages)

    if query is None:
        query = next((u.text for u in reversed(units) if u.role == "user"), "")
    idf = Idf(l for u in units for l in u.text.splitlines())
    qterms = {t: idf(t) for t in set(terms(query))}
    qmax = max(qterms.values(), default=1.0)
    qterms = {t: v / qmax for t, v in qterms.items()}

    # user directives are pinned: they survive into every rendition of the unit
    pins: Dict[int, List[str]] = {}
    for k, u in enumerate(units):
        if u.role == "user":
            ps = [s.strip() for s in u.text.replace("\n", ". ").split(". ")
                  if _DIRECTIVE.search(s) and 8 < len(s.strip()) < 300]
            if ps:
                pins[k] = ps

    later_text = [""] * len(units)
    acc = ""
    for k in range(len(units) - 1, -1, -1):
        later_text[k] = acc
        acc = units[k].text[:20000] + "\n" + acc[:200000]

    last_user = max((k for k, u in enumerate(units) if u.role == "user"), default=-1)
    plans: List[Plan] = []
    seen_segments: set = set()
    for k, u in enumerate(units):
        kind = detect_kind(u.text)
        ref = _ref(u.text)
        store.put(ref, u.text)
        label = f"{u.role}:{u.tool_name or kind}"
        ladder, mass = build_ladder(u.text, kind, ref, label, count, qterms, pins.get(k, ()),
                                     seen_segments if u.role != "system" else None)
        age = n_msgs - 1 - u.msg_index
        recency = 0.45 + 0.55 * math.exp(-age / 12.0)
        anc = anchors(u.text)
        reused = (sum(1 for a in anc if a in later_text[k]) / len(anc)) if anc else 0.0
        qrel = 0.0
        if qterms:
            ut = set(terms(u.text))
            qrel = sum(v for t, v in qterms.items() if t in ut) / sum(qterms.values())
        weight = ROLE_WEIGHT.get(u.role, 1.0) * recency * (1 + 2.5 * qrel) * (1 + 0.5 * reused)
        weight *= math.sqrt(max(mass, 1.0))
        protected = (u.role == "system" or u.msg_index >= n_msgs - protect_recent
                     or k == last_user or ladder[0].tokens < min_unit_tokens)
        floor = 0
        if protected:  # never below structural level
            floor = max(i for i, r in enumerate(ladder) if r.level in ("L0", "L1"))
        else:
            floor = len(ladder) - 1
        plans.append(Plan(u, kind, ref, ladder, weight, floor))

    _dedupe(plans, count)

    before = sum(p.ladder[0].tokens for p in plans)
    for p in plans:
        p.choice = p.floor
    target = budget if budget is not None else (int(before * ratio) if ratio is not None else None)
    if min_fidelity > 0:
        floors = [p.choice for p in plans]
        for p in plans:
            ok = [i for i, r in enumerate(p.ladder) if r.fidelity >= min_fidelity]
            if ok:
                p.choice = min(p.choice, max(ok))
        if target is not None and sum(p.ladder[p.choice].tokens for p in plans) > target:
            for p, f in zip(plans, floors):   # quality floor doesn't fit: let the ceiling win
                p.choice = f
    used = sum(p.ladder[p.choice].tokens for p in plans)
    _allocate(plans, target, None if fill else lam, used)

    reps = [(p.unit, p.ladder[p.choice].text) for p in plans if p.choice != 0]
    out = apply_units(messages, reps)
    after = sum(p.ladder[p.choice].tokens for p in plans)
    fixed = count(fixed_text(messages))
    levels: Dict[str, int] = {}
    for p in plans:
        lv = p.ladder[p.choice].level
        levels[lv] = levels.get(lv, 0) + 1
    refs = sorted({p.ref for p in plans if p.ladder[p.choice].text != p.unit.text and "ref=" in p.ladder[p.choice].text})
    return CompactResult(out, before + fixed, after + fixed, levels, refs,
                         over_budget=target is not None and after > target,
                         elapsed_ms=(time.perf_counter() - t0) * 1000)


def _dedupe(plans: List[Plan], count: TokenCounter) -> None:
    """Exact repeats and superseded near-duplicates (e.g. a file read twice)
    get an extra, very cheap rendition that points at the later copy."""
    seen: Dict[str, int] = {}
    linesets = [(_norm_lines(p.unit.text) if p.ladder[0].tokens >= 80 else None) for p in plans]
    for k in range(len(plans) - 1, -1, -1):
        p = plans[k]
        if p.ladder[0].tokens < 80:
            continue
        h = _ref(p.unit.text.strip())
        if h in seen:
            j = plans[seen[h]].unit.msg_index
            t = f"[identical to message #{j} ref={p.ref}]"
            p.ladder.append(Rendition("DUP", t, count(t), 0.97))
            if p.floor == len(p.ladder) - 2:
                p.floor += 1
            continue
        seen[h] = k
        a = linesets[k]
        for m in range(k + 1, len(plans)):
            b = linesets[m]
            if not b or plans[m].unit.role != p.unit.role or plans[m].kind != p.kind:
                continue
            inter = len(a & b)
            if inter / max(1, len(a | b)) >= 0.6:
                only = [l for l in p.unit.text.splitlines() if l.strip() and l.strip() not in b][:15]
                t = (f"[earlier version of message #{plans[m].unit.msg_index} ref={p.ref}; "
                     f"lines not in the later copy:]\n" + "\n".join(only))
                fid = min(0.95, 0.6 + 0.4 * inter / max(1, len(a)))
                r = Rendition("SUP", t, count(t), fid)
                if r.tokens < p.ladder[-1].tokens or r.fidelity > p.ladder[-1].fidelity:
                    p.ladder.append(r)
                    p.ladder.sort(key=lambda x: -x.tokens)
                    if p.floor != 0 and p.ladder[p.floor].level not in ("L0", "L1"):
                        p.floor = len(p.ladder) - 1
                break


def _allocate(plans: List[Plan], target: Optional[int], lam: Optional[float], used: int) -> None:
    """Greedy multiple-choice knapsack on value-per-token.

    value(unit, rendition) = weight(unit) * fidelity(rendition). Each step takes
    the single upgrade with the best marginal value per extra token, anywhere
    in the conversation.
    """
    def best_step(i: int, cap: Optional[int] = None):
        p = plans[i]
        cur = p.ladder[p.choice]
        best = None
        for j in range(p.choice - 1, -1, -1):
            r = p.ladder[j]
            dt = r.tokens - cur.tokens
            dv = p.weight * (r.fidelity - cur.fidelity)
            if dt <= 0:
                if dv >= 0:
                    return (float("inf"), j, dt)
                continue
            if dv <= 0 or (cap is not None and dt > cap):
                continue
            g = dv / dt
            if best is None or g > best[0]:
                best = (g, j, dt)
        return best

    heap = []
    for i in range(len(plans)):
        s = best_step(i)
        if s:
            heapq.heappush(heap, (-s[0], i, s[1], s[2]))
    while heap:
        g, i, j, dt = heapq.heappop(heap)
        p = plans[i]
        if j >= p.choice:  # stale
            continue
        cur_best = best_step(i, cap=None if target is None else max(dt, 0))
        if not cur_best or cur_best[1] != j:
            if cur_best:
                heapq.heappush(heap, (-cur_best[0], i, cur_best[1], cur_best[2]))
            continue
        if lam is not None and -g < lam:
            break
        if target is not None and used + dt > target:
            # doesn't fit: try a smaller upgrade of the same unit
            s = best_step(i, cap=target - used)
            if s:
                heapq.heappush(heap, (-s[0], i, s[1], s[2]))
            continue
        p.choice = j
        used += dt
        s = best_step(i)
        if s:
            heapq.heappush(heap, (-s[0], i, s[1], s[2]))
