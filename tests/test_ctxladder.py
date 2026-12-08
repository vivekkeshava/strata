import json
import random
import subprocess
import sys

import pytest

from ctxladder import Store, compact, compact_text, heuristic_count
from ctxladder.analyze import anchors, detect_kind
from ctxladder.structural import compact_json, fold
from ctxladder.adapters import wrap_openai


def access_log(n=400, seed=0):
    rnd = random.Random(seed)
    lines = [f"2026-12-01T10:{i // 60 % 60:02d}:{i % 60:02d}Z INFO GET /api/items/{i} 200 {rnd.randint(20, 60)}ms"
             for i in range(n)]
    if n < 300:
        return "\n".join(lines)
    lines[137] = lines[137].replace(f"/api/items/137 200", "/api/checkout/137 500")
    lines[250] = lines[250].rsplit(" ", 1)[0] + " 9431ms"
    return "\n".join(lines)


def convo():
    rows = [{"id": i, "name": f"user{i}", "status": "suspended" if i == 77 else "active",
             "region": "us-east-1"} for i in range(200)]
    return [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Check the logs. Remember: the deploy port must be 8443 and never "
                                    "touch the migrations folder."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_log", "arguments": "{\"f\":\"a.log\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": access_log()},
        {"role": "assistant", "content": "One 500 on checkout. Fetching users next."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c2", "type": "function", "function": {"name": "users_api", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": json.dumps(rows)},
        {"role": "user", "content": "Ok, summarize what you found."},
    ]


# ------------------------------------------------------------------ structure
def test_openai_structure_and_tool_calls_preserved():
    msgs = convo()
    res = compact(msgs, ratio=0.1)
    assert len(res.messages) == len(msgs)
    for a, b in zip(msgs, res.messages):
        assert a["role"] == b["role"]
        assert a.get("tool_calls") == b.get("tool_calls")
        assert a.get("tool_call_id") == b.get("tool_call_id")
    assert msgs[3]["content"] == access_log()  # input not mutated


def test_anthropic_blocks():
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "read it"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "cat", "input": {"p": "x"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                      "content": [{"type": "text", "text": access_log()}]}]},
        {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
        {"role": "user", "content": "thanks"},
    ]
    res = compact(msgs, ratio=0.2)
    out = res.messages
    assert out[1] == msgs[1]
    assert out[2]["content"][0]["type"] == "tool_result"
    assert res.tokens_after < res.tokens_before * 0.3


# ------------------------------------------------------------------ fidelity
def test_fold_keeps_anomalies():
    out = "\n".join(fold(access_log().split("\n")))
    assert "/api/checkout/137 500" in out
    assert "9431ms" in out
    assert len(out) < len(access_log()) * 0.2


def test_json_table_is_lossless():
    rows = [{"id": i, "v": i * 3, "tag": "a,b" if i == 5 else "x", "k": "same"} for i in range(20)]
    out = compact_json(rows)
    assert "all:k=same" in out
    for r in rows:
        assert f"{r['id']},{r['v']}," in out
    assert '"a,b"' in out


def test_needles_survive_default_mode():
    res = compact(convo())
    blob = json.dumps(res.messages)
    for needle in ["checkout/137", "9431ms", "user77", "suspended", "8443", "migrations"]:
        assert needle in blob, needle
    assert res.tokens_after < res.tokens_before * 0.25


def test_pins_survive_extreme_budget():
    msgs = convo()
    msgs[1]["content"] = ("Some long preamble about the project and its history. " * 20 +
                          "Remember: the deploy port must be 8443. " + "More filler text here. " * 20)
    msgs += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "next step?"}]
    res = compact(msgs, budget=300)
    assert "8443" in json.dumps(res.messages)


def test_query_awareness():
    msgs = convo()
    msgs[-1]["content"] = "Which user is suspended?"
    res = compact(msgs, ratio=0.08)
    assert "user77" in res.messages[6]["content"]


# ------------------------------------------------------------------ budget & dedup
@pytest.mark.parametrize("ratio", [0.5, 0.25, 0.1])
def test_budget_respected(ratio):
    res = compact(convo(), ratio=ratio)
    compressible_before = res.tokens_before
    assert res.tokens_after <= compressible_before * ratio + 60  # + fixed tool-call text
    assert not res.over_budget


def test_duplicate_reads_collapsed():
    cfg = "\n".join(f"setting_{i} = {i}" for i in range(80))
    cfg2 = cfg.replace("setting_40 = 40", "setting_40 = 4000")
    msgs = [{"role": "user", "content": "tune config"},
            {"role": "tool", "content": cfg},
            {"role": "assistant", "content": "editing"},
            {"role": "tool", "content": cfg},
            {"role": "assistant", "content": "edited"},
            {"role": "tool", "content": cfg2},
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": "what next"}]
    res = compact(msgs)
    assert res.messages[1]["content"].startswith("[identical to message #3")
    assert "earlier version" in res.messages[3]["content"]
    assert "setting_40 = 40" in res.messages[3]["content"]   # the diff line is retained
    assert "setting_40 = 4000" in res.messages[5]["content"]


def test_recall_roundtrip(tmp_path):
    st = Store(str(tmp_path / "s.json"))
    res = compact(convo(), ratio=0.05, store=st)
    st.save()
    assert res.refs
    st2 = Store(str(tmp_path / "s.json"))
    originals = [st2.recall(r) for r in res.refs]
    assert access_log() in originals
    assert "9431ms" in st2.recall(res.refs[0] if access_log() == originals[0] else res.refs[1], grep="9431")


def test_deterministic():
    a = compact(convo(), ratio=0.2).messages
    b = compact(convo(), ratio=0.2).messages
    assert a == b


# ------------------------------------------------------------------ misc
def test_detect_and_anchors():
    assert detect_kind(json.dumps({"a": [1, 2]})) == "json"
    assert detect_kind(access_log()) == "log"
    assert detect_kind("def f():\n    return 1\nclass A:\n    pass\nimport os\n") == "code"
    a = anchors("see src/app/main.py at commit 3fa9c2b1, v1.2.3, took 340ms, ERR-4041")
    assert {"src/app/main.py", "3fa9c2b1", "v1.2.3", "340ms", "ERR-4041"} <= a


def test_heuristic_counter_close_to_bpe():
    tiktoken = pytest.importorskip("tiktoken")
    enc = tiktoken.get_encoding("o200k_base")
    text = access_log(200) + json.dumps(convo()) + "plain English prose about some topic. " * 50
    h, t = heuristic_count(text), len(enc.encode(text))
    assert 0.75 < h / t < 1.3


def test_compact_text_pipe():
    out = compact_text(access_log(), ratio=0.2, query="checkout errors")
    assert "checkout/137" in out


def test_cli(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(convo()))
    r = subprocess.run([sys.executable, "-m", "ctxladder", "compact", str(p), "--ratio", "0.2",
                        "--store", str(tmp_path / "s.json")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert len(json.loads(r.stdout)) == len(convo())
    assert "saved" in r.stderr


def test_openai_adapter_adds_recall_tool():
    seen = {}

    class Comp:
        def create(self, **kw):
            seen.update(kw)
            return "ok"

    class Chat:
        completions = Comp()

    class Client:
        chat = Chat()

    c = wrap_openai(Client(), ratio=0.1)
    assert c.chat.completions.create(model="m", messages=convo()) == "ok"
    assert any(t["function"]["name"] == "ctxladder_recall" for t in seen["tools"])
    assert len(json.dumps(seen["messages"])) < len(json.dumps(convo())) * 0.3


# ------------------------------------------------------------------ regressions found while benchmarking
def test_interleaved_log_groups_and_keeps_rare_lines():
    rnd = random.Random(3)
    paths = ["/a", "/b", "/c", "/d"]
    lines = [f"2026-01-01T00:00:{i % 60:02d}Z INFO GET {rnd.choice(paths)} 200 {rnd.randint(10, 50)}ms"
             for i in range(500)]
    lines[200] = "2026-01-01T00:00:20Z INFO GET /checkout 502 31ms"
    lines[300] = lines[300].rsplit(" ", 1)[0] + " 9999ms"
    from ctxladder.structural import structural
    out = structural("\n".join(lines), "log")
    assert "/checkout 502" in out and "9999ms" in out
    assert len(out) < len("\n".join(lines)) * 0.1


def test_table_profile_and_flagged_rows_survive_thinning():
    rows = [{"id": i, "name": f"n{i:03d}", "plan": ["free", "pro"][i % 2], "status": "active",
             "bal": float(i % 50)} for i in range(200)]
    rows[33]["status"] = "suspended"
    rows[150]["bal"] = 99999.0
    res = compact([{"role": "user", "content": "load"}, {"role": "tool", "content": json.dumps({"users": rows})},
                   {"role": "assistant", "content": "ok"}, {"role": "user", "content": "go on"}], ratio=0.12)
    t = res.messages[1]["content"]
    assert "status{active:199,suspended:1}" in t
    assert "n033" in t and "n150" in t


def test_min_fidelity_prevents_gisting_large_outputs():
    big = json.dumps([{"id": i, "v": f"value-{i}", "k": i % 7} for i in range(400)])
    msgs = [{"role": "user", "content": "x"}, {"role": "tool", "content": big},
            {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
    lo = compact(msgs, lam=1.0, min_fidelity=0.5).messages[1]["content"]
    gist = compact(msgs, lam=1.0, min_fidelity=0.0).messages[1]["content"]
    assert len(lo) > len(gist)
    assert "elided]" in gist


def test_repeated_sentences_are_discounted():
    fluff = "This is a generic filler sentence that says nothing new at all. " * 3
    msgs = [{"role": "user", "content": "plan it. We must use port 8443."}]
    for _ in range(4):
        msgs += [{"role": "assistant", "content": fluff * 2}, {"role": "user", "content": "ok"}]
    msgs += [{"role": "assistant", "content": "done"}, {"role": "user", "content": "continue"}]
    res = compact(msgs)
    assert res.tokens_after < res.tokens_before * 0.6
    assert "8443" in json.dumps(res.messages)


def test_adaptive_ceiling_never_exceeds_and_can_stop_early():
    loose = compact(convo(), ratio=0.9)
    natural = compact(convo())
    assert loose.tokens_after == natural.tokens_after       # ceiling above natural size: adaptive stops
    filled = compact(convo(), ratio=0.9, fill=True)
    assert filled.tokens_after > natural.tokens_after        # fill spends it
    tight = compact(convo(), ratio=0.1)
    assert tight.tokens_after <= tight.tokens_before * 0.1 + 60
    impossible = compact(convo(), ratio=0.02)   # recent turns are protected: reported, not mangled
    assert impossible.over_budget
