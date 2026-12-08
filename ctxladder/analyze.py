"""Model-free content analysis: type detection, anchors, line salience."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Set

# ---------------------------------------------------------------- anchors
# "Anchors" are the high-entropy tokens that answers usually hinge on: paths,
# hashes, versions, numbers with units, error codes, identifiers, URLs.
_ANCHOR_RES = [
    re.compile(r"https?://[^\s)\"'>]+"),
    re.compile(r"(?:[\w.-]+/)+[\w.-]+"),                                   # paths
    re.compile(r"\b[\w-]+\.(?:py|js|ts|tsx|jsx|go|rs|java|kt|rb|php|c|cc|cpp|h|hpp|cs|swift|"
               r"json|ya?ml|toml|ini|cfg|md|sql|sh|env|lock|txt|log|html|css)\b"),
    re.compile(r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\b"),   # hashes
    re.compile(r"\bv?\d+\.\d+(?:\.\d+)+\b"),                               # versions
    re.compile(r"\b\d+(?:\.\d+)?\s?(?:ms|s|sec|m|h|KB|MB|GB|TB|kb|mb|gb|%|px|req/s|rps)\b"),
    re.compile(r"(?<=[:=])\d{2,5}\b"),                                     # ports / values
    re.compile(r"\b[A-Z][A-Z0-9]{1,}[-_]\d{2,}\b"),                        # ERR-1234, E_404
    re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b"),                              # snake_case
    re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+\b"),                  # CamelCase
    re.compile(r"`[^`\n]{2,60}`"),
]


def anchors(text: str) -> Set[str]:
    out: Set[str] = set()
    for rx in _ANCHOR_RES:
        out.update(m.group(0).strip("`") for m in rx.finditer(text))
    return {a for a in out if len(a) >= 3}


# ---------------------------------------------------------------- detection
_JSONISH = re.compile(r"^\s*[\[{]")
_DIFF = re.compile(r"^(?:@@ |\+\+\+ |--- |diff --git )", re.M)
_TS = re.compile(r"^\s*\[?\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}|^\s*\w{3} \d{1,2} \d{2}:\d{2}:\d{2}"
                 r"|^\s*\d{2}:\d{2}:\d{2}|^\s*(?:INFO|DEBUG|WARN|WARNING|ERROR|TRACE)\b", re.M)
_CODE = re.compile(r"^\s*(?:def |class |import |from \S+ import|function |const |let |var |"
                   r"public |private |func |fn |#include|package |return |if \(|for \()", re.M)
_TEST = re.compile(r"\b(?:passed|failed|PASS|FAIL|ok|FAILED|PASSED|test_\w+|Tests?:)\b")


def detect_kind(text: str) -> str:
    lines = text.splitlines() or [""]
    n = len(lines)
    if _JSONISH.match(text):
        import json

        try:
            json.loads(text)
            return "json"
        except Exception:
            pass
    if len(_DIFF.findall(text)) >= 2:
        return "diff"
    if "Traceback (most recent call last)" in text and n < 40:
        return "trace"
    if len(_TEST.findall(text)) >= max(3, n // 15):
        return "test"
    if len(_TS.findall(text)) >= max(3, n // 3):
        return "log"
    if len(_CODE.findall(text)) >= max(2, n // 12):
        return "code"
    if n >= 5 and sum(1 for l in lines if "/" in l and " " not in l.strip()) > n * 0.6:
        return "listing"
    return "prose" if n < 8 or sum(len(l) for l in lines) / n > 60 else "text"


# ---------------------------------------------------------------- salience
_ERR = re.compile(r"\b(?:error|errors|fail|failed|failure|failures|exception|traceback|fatal|panic|"
                  r"denied|refused|timeout|timed out|not found|undefined|cannot|can't|unable|"
                  r"invalid|warning|warn|critical|assert\w*|segfault|oom|killed|deprecated)\b", re.I)
_DIRECTIVE = re.compile(r"\b(?:must|never|always|don't|do not|should|make sure|remember|important|"
                        r"decided|decision|we'll|we will|let's use|use \w+ instead|prefer|require[sd]?|"
                        r"constraint|deadline|note that|todo|fixme|root cause|because)\b", re.I)
_SUMMARY = re.compile(r"(?:\b\d+\s+(?:passed|failed|errors?|warnings?|skipped|tests?|files?|"
                      r"insertions?|deletions?|changed)\b|\b(?:total|summary|result)s?\b)", re.I)
_SIG = re.compile(r"^\s*(?:async\s+)?(?:def|class|function|func|fn|interface|struct|enum|"
                  r"export|public|private|protected|impl|module)\b")
_NOISE = re.compile(r"^[\s\-=_*#~.·|+]*$")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}|\d{2,}")
STOP = set("""the and for that this with from have has had was were are you your our not but
can will would could should into about what which when where who how why its it's they them
then than there here also just only some any all please let lets need want make sure get got
use using used one two does did done been being more most very much many each other""".split())


def terms(text: str) -> List[str]:
    return [w for w in (t.lower() for t in _WORD.findall(text)) if w not in STOP]


class Idf:
    def __init__(self, docs: Iterable[str]):
        df: Counter = Counter()
        n = 0
        for d in docs:
            n += 1
            df.update(set(terms(d)))
        self.n = max(n, 1)
        self.df = df

    def __call__(self, term: str) -> float:
        return math.log(1 + self.n / (1 + self.df.get(term, 0)))


def line_score(line: str, pos: int, total: int, kind: str,
               query: Dict[str, float], err_w: float = 3.0, dir_w: float = 3.0) -> float:
    s = line.strip()
    if not s or _NOISE.match(s):
        return 0.05
    score = 0.5
    if _ERR.search(s):
        score += err_w
    if kind in ("prose", "text") and _DIRECTIVE.search(s):
        score += dir_w
    if _SUMMARY.search(s):
        score += 1.5
    if kind == "code" and _SIG.match(line):
        score += 2.0
    score += min(3.0, 0.8 * len(anchors(s)))
    if query:
        hit = sum(query.get(t, 0.0) for t in set(terms(s)))
        score += min(6.0, 2.0 * hit)
    if pos < 2 or pos >= total - 2:
        score += 1.0
    return score


def split_segments(text: str, kind: str) -> List[str]:
    """Lines for structured content, sentences for long prose."""
    if kind == "prose" and text.count("\n") < 3 and len(text) > 200:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'(\[])", text)
        return [p for p in parts if p]
    return text.split("\n")


def surprise_weight(segs: List[str], rx, base: float = 3.0) -> float:
    """A cue is informative only if it's rare *in this document*: 'failed' in
    one line of a test log matters; in every commit message of a git log it doesn't."""
    if not segs:
        return base
    frac = sum(1 for s in segs if rx.search(s)) / len(segs)
    return base * max(0.1, 1.0 - 4.0 * frac)


def record_headers(segs: List[str], depth: int = 4) -> Dict[int, float]:
    """Detect repeated record structure (git log, stack of failures, ...) and
    return a boost for each record's first few lines."""
    from .structural import template

    firsts: Dict[str, List[int]] = {}
    for i, s in enumerate(segs):
        if s and not s[0].isspace():
            firsts.setdefault(template(s.split(None, 1)[0]), []).append(i)
    n = len(segs)
    cands = [(v[0], v) for v in firsts.values() if 5 <= len(v) <= n / 2.5]
    if not cands:
        return {}
    starts = min(cands)[1]
    if (starts[-1] - starts[0]) / max(1, len(starts) - 1) < 2.5:
        return {}
    boost: Dict[int, float] = {}
    bounds = starts + [n]
    for a, b in zip(bounds, bounds[1:]):
        k = 0
        for i in range(a, b):
            if segs[i].strip():
                boost[i] = 5.0 if k == 0 else 4.0
                k += 1
                if k >= depth:
                    break
    return boost
