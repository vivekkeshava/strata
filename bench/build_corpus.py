"""Build the benchmark corpus from REAL command output + planted facts.

Each tool message stores the raw output and the output of the same command
run through RTK (RTK works at the command level, so that's the fair way to
apply it). Gold answers are computed from the captured data, not hand-written.

Scenarios are *query-blind*: the session ends with a generic turn, and the
eval questions are asked only after compaction — the realistic "memory" case
where the compactor can't know what will be asked later.
"""
import json
import os
import random
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
DATA = HERE / "data"
CACHE = HERE / ".cache"
OPENALGO = ("https://github.com/marketcalls/openalgo", "f07c112e9a8f853e44dd39dbdf2c61ac00b9d1f7")


def fetch_repo(url, sha, depth=120):
    """Shallow-fetch a public repo at a pinned commit, so the corpus is reproducible."""
    dest = CACHE / url.rstrip("/").split("/")[-1]
    if not (dest / ".git").exists():
        dest.mkdir(parents=True, exist_ok=True)
        for cmd in (["git", "init", "-q"], ["git", "fetch", "-q", "--depth", str(depth), url, sha],
                    ["git", "checkout", "-q", "FETCH_HEAD"]):
            subprocess.run(cmd, cwd=dest, check=True)
    return dest


REPO = None  # set in main()
SAMPLE = HERE / "fixtures" / "sampleproj"
ENV = dict(os.environ, PATH=f"{HERE.parent / '.venv/bin'}:{os.environ['PATH']}", NO_COLOR="1")
rnd = random.Random(42)


def sh(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True, env=ENV)
    out = r.stdout + r.stderr
    out = re.sub(r"\[full output: [^\]]*\]\n?", "", out).strip()
    # normalise machine-specific paths so the corpus is identical everywhere
    out = out.replace(str(HERE.parent / ".venv"), "/work/venv").replace(str(HERE.parent), "/work/strata")
    return out.replace(os.path.expanduser("~"), "/home/user")


def tool(name, raw_cmd, rtk_cmd, cwd):
    return {"role": "tool", "name": name, "raw": sh(raw_cmd, cwd), "rtk": sh(rtk_cmd, cwd) if rtk_cmd else None}


def U(t): return {"role": "user", "content": t}
def A(t): return {"role": "assistant", "content": t}


CONT = U("Thanks. Let's keep going with the next task when you're ready.")


# ------------------------------------------------------------------ S1 tests
def s1():
    m = [U("The invoicing tests in sampleproj are failing. Constraints: do not modify anything in the "
           "tests/ directory, and we decided to use Decimal for all money math going forward."),
         tool("bash", "python -m pytest -v", "rtk pytest -v", SAMPLE),
         A("Three failures. The rounding one looks like float banker's rounding; the tax one is a missing "
           "region default; invoice_total is downstream of rounding. Let me read calc.py."),
         tool("read", "cat calc.py", "rtk read calc.py", SAMPLE),
         A("round_money uses round() on floats and tax() indexes the rates dict directly. I'll switch "
           "round_money to Decimal quantize with ROUND_HALF_UP and use rates.get(region, 0)."),
         U("Sounds good, go ahead."), A("Done — both changes applied to calc.py."), CONT]
    qa = [("Which test checked half-up rounding and failed in the first test run? Give the test function name.",
           ["test_round_money_half_up"]),
          ("In the failing invoice_total test, what value did the code actually return?", ["23.87"]),
          ("Which region code caused the KeyError in the tax test?", ["OR"]),
          ("How many tests passed in the first test run?", ["27"]),
          ("Which directory must not be modified?", ["tests"]),
          ("What is the tax rate for TX in calc.py?", ["0.0625"])]
    return m, qa


# ------------------------------------------------------------------ S2 incident
def s2():
    DATA.mkdir(exist_ok=True)
    lines, rid = [], {}
    paths = ["/api/items", "/api/cart", "/api/search", "/api/user/profile", "/api/orders"]
    for i in range(700):
        p = rnd.choice(paths)
        ms = rnd.randint(18, 95)
        st = 200
        if i == 412:
            p, st = "/api/checkout/confirm", 502
        if i == 233:
            p, ms = "/api/search", 9431
        lines.append(f"2026-12-01T14:{i // 60 % 60:02d}:{i % 60:02d}Z INFO req={1000 + i} GET {p} {st} {ms}ms "
                     f"ua=Mozilla/5.0")
    (DATA / "access.log").write_text("\n".join(lines) + "\n")
    app = []
    for i in range(260):
        app.append(f"2026-12-01T14:{i // 60 % 60:02d}:{(i * 7) % 60:02d}Z INFO worker-{i % 4} heartbeat ok queue_depth={rnd.randint(0, 9)}")
    app[171] = "2026-12-01T14:02:51Z ERROR worker-3 db: connection pool exhausted (max_size=20, waiting=57)"
    app[172] = "2026-12-01T14:02:51Z WARN worker-3 retrying in 2500ms"
    (DATA / "app.log").write_text("\n".join(app) + "\n")
    metrics = {"service": "shop-api", "window": "14:00-14:12", "p50_ms": 41, "p99_ms": 2210,
               "error_rate": 0.0014, "hosts": [{"host": f"ip-10-0-3-{h}", "cpu": rnd.randint(20, 60),
                                                 "mem_mb": rnd.randint(900, 1400), "az": "us-east-1b"}
                                                for h in range(30)]}
    metrics["hosts"][17]["cpu"] = 99
    (DATA / "metrics.json").write_text(json.dumps(metrics, indent=2))
    m = [U("We had an incident on shop-api around 14:00 UTC. Please investigate. The on-call channel is "
           "#inc-shop-0412 and remember we must not restart the primary database."),
         tool("bash", f"cat {DATA}/access.log", f"rtk log {DATA}/access.log", DATA),
         A("The access log is mostly healthy 200s. Let me check the application log."),
         tool("bash", f"cat {DATA}/app.log", f"rtk log {DATA}/app.log", DATA),
         A("There is something in the app log. Pulling host metrics too."),
         tool("bash", f"cat {DATA}/metrics.json", f"rtk json {DATA}/metrics.json", DATA),
         A("I have a picture of what happened; writing it up."), CONT]
    qa = [("Which request path returned a 5xx status code in the access log?", ["/api/checkout/confirm"]),
          ("What was the status code of that failing request?", ["502"]),
          ("What was the latency in ms of the slowest request in the access log?", ["9431"]),
          ("What was the max_size of the database connection pool according to the error?", ["20"]),
          ("Which host had 99% CPU?", ["ip-10-0-3-17"]),
          ("What is the on-call channel?", ["#inc-shop-0412", "inc-shop-0412"])]
    return m, qa


# ------------------------------------------------------------------ S3 repo
def s3():
    log = sh("git log -n 50 --no-color", REPO)
    commits = re.findall(r"^commit ([0-9a-f]{40})\nAuthor: (.+?) <[^>]*>\nDate:.*?\n\n    (.+?)$",
                         log, re.M | re.S)
    h30, _, subj30 = commits[30]
    _, a12, subj12 = commits[12]
    grep_cmd = "grep -rn 'def place_order' --include='*.py' services broker | head -40"
    g = sh(grep_cmd, REPO)
    pick = g.splitlines()[20]
    gfile, gline = pick.split(":")[0], pick.split(":")[1]
    find_raw = sh("find broker/zerodha -name '*.py' | sort", REPO)
    nfiles = len(find_raw.splitlines())
    target = "services/place_order_service.py"
    src = (REPO / target).read_text()
    defs = re.findall(r"^def (\w+)", src, re.M)
    m = [U("I want to understand how order placement works in the openalgo repo before we refactor it. "
           "Keep the public REST API unchanged."),
         tool("bash", "git log -n 50 --no-color", "rtk git log -n 50", REPO),
         A("Recent history is mostly UI and trading fixes. Searching for the order placement entry point."),
         tool("bash", grep_cmd, grep_cmd + " | rtk pipe -f grep", REPO),
         A("Each broker has its own place_order. Listing the zerodha broker package."),
         tool("bash", "find broker/zerodha -name '*.py' | sort", "rtk find broker/zerodha -name '*.py'", REPO),
         A("Now reading the service layer."),
         tool("read", f"cat {target}", f"rtk read {target}", REPO),
         A("The service validates the order, resolves the broker module dynamically and calls its "
           "place_order."), CONT]
    qa = [(f"What is the (short or full) commit hash of the commit with subject: \"{subj30.strip()}\"?",
           [h30[:7]]),
          (f"Who authored the commit with subject: \"{subj12.strip()}\"?", [a12.strip()]),
          (f"According to the grep results, at what line number is place_order defined in {gfile}?",
           [gline]),
          ("How many .py files are in broker/zerodha according to the find output?", [str(nfiles)]),
          (f"Name the last top-level function (def) defined in {target}.", [defs[-1]]),
          ("What must stay unchanged during the refactor?", ["REST API", "public API"])]
    return m, qa


# ------------------------------------------------------------------ S4 data
def s4():
    first = ["Ava", "Liam", "Noah", "Mia", "Zoe", "Eli", "Ivy", "Leo", "Ada", "Kai", "Uma", "Rex"]
    users = []
    for i in range(240):
        users.append({"id": 5000 + i, "name": f"{first[i % 12]} {chr(65 + i % 26)}{i:03d}",
                      "email": f"user{i}@example.com", "plan": rnd.choice(["free", "pro", "team"]),
                      "status": "active", "balance": round(rnd.uniform(0, 900), 2),
                      "region": "eu-west-1", "created": f"2025-{1 + i % 12:02d}-{1 + i % 28:02d}"})
    users[143]["status"] = "suspended"
    users[201]["balance"] = 15873.42
    for i in (12, 99, 180):
        users[i]["plan"] = "enterprise"
    orders = [{"order_id": f"ORD-{80000 + i}", "user_id": 5000 + rnd.randint(0, 239),
               "amount": round(rnd.uniform(5, 300), 2), "status": "paid", "currency": "EUR"}
              for i in range(150)]
    orders[66]["status"] = "refunded"
    (DATA / "users.json").write_text(json.dumps({"page": 1, "total": len(users), "users": users}, indent=2))
    (DATA / "orders.json").write_text(json.dumps(orders, indent=2))
    m = [U("Pull the users and orders from the admin API dumps and help me with a churn analysis. "
           "All currency figures must be reported in EUR."),
         tool("bash", f"cat {DATA}/users.json", f"rtk json {DATA}/users.json", DATA),
         A("Got 240 users. Fetching orders."),
         tool("bash", f"cat {DATA}/orders.json", f"rtk json {DATA}/orders.json", DATA),
         A("Loaded both datasets. Ready for the analysis."), CONT]
    qa = [("Which user (name) has status 'suspended'?", [users[143]["name"]]),
          ("What is the name of the user with the highest balance?", [users[201]["name"]]),
          ("How many users are on the enterprise plan?", ["3", "three"]),
          ("Which order id has status 'refunded'?", [orders[66]["order_id"]]),
          ("What is the user id of the user named " + users[60]["name"] + "?", [str(users[60]["id"])]),
          ("In which currency must figures be reported?", ["EUR"])]
    return m, qa


# ------------------------------------------------------------------ S5 long chat
def s5():
    fluff = ("That makes sense. There are a few trade-offs worth weighing here, including operational "
             "complexity, team familiarity, and the cost of migrating later if requirements change. In "
             "general I'd lean towards the simplest option that meets the stated needs, and revisit once "
             "we have real usage data. ")
    install = "\n".join([f"Collecting pkg{i}==1.{i}.0\n  Downloading pkg{i}-1.{i}.0-py3-none-any.whl "
                         f"({rnd.randint(10, 900)} kB)\n     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ "
                         f"100% 0:00:00" for i in range(60)]) + "\nSuccessfully installed " + \
        " ".join(f"pkg{i}-1.{i}.0" for i in range(60))
    m = [U("Let's plan the new billing service. First: we will use PostgreSQL 16 as the primary database."),
         A(fluff * 3 + "Postgres 16 is a solid default."),
         U("For caching, don't use Redis because of the license change — we'll use Valkey instead."),
         A(fluff * 3 + "Valkey is a drop-in replacement."),
         U("The service must listen on port 8443 behind the internal load balancer."),
         A(fluff * 2),
         {"role": "tool", "name": "bash", "raw": install, "rtk": None},
         A("Dependencies are installed. " + fluff * 2),
         U("Hard deadline for the MVP is January 15th, and the infra budget is capped at $4,000 per month."),
         A(fluff * 3),
         U("The team lead for this project is Morgan Ito; route design reviews to them."),
         A(fluff * 3),
         U("Also, webhooks should retry with exponential backoff, max 6 attempts."),
         A(fluff * 3), CONT]
    qa = [("Which database and version did we choose?", ["PostgreSQL 16", "Postgres 16"]),
          ("What are we using instead of Redis?", ["Valkey"]),
          ("What port must the service listen on?", ["8443"]),
          ("What is the MVP deadline?", ["January 15", "Jan 15", "January 15th"]),
          ("What is the monthly infra budget cap?", ["4,000", "4000"]),
          ("What is the max number of webhook retry attempts?", ["6", "six"])]
    return m, qa


# ------------------------------------------------------------------ S6 config edits
def s6():
    base = ["# service config", "server:", "  host: 0.0.0.0", "  port: 9090", "  workers: 8",
            "database:", "  max_connections: 100", "  timeout_s: 30", "  ssl_mode: require"]
    base += [f"feature_{i}:\n  enabled: {str(i % 3 == 0).lower()}\n  rollout_pct: {(i * 13) % 100}"
             for i in range(40)]
    v1 = "\n".join(base)
    v2 = v1.replace("max_connections: 100", "max_connections: 250")
    v3 = v2.replace("feature_21:\n  enabled: true", "feature_21:\n  enabled: false")
    for n, v in (("v1", v1), ("v2", v2), ("v3", v3)):
        (DATA / f"config_{n}.yaml").write_text(v + "\n")
    m = [U("Tune the service config for the load test. Don't change the server port."),
         tool("read", f"cat {DATA}/config_v1.yaml", f"rtk read {DATA}/config_v1.yaml", DATA),
         A("Raising database.max_connections."),
         tool("read", f"cat {DATA}/config_v2.yaml", f"rtk read {DATA}/config_v2.yaml", DATA),
         A("Now disabling feature_21 which is known to be slow under load."),
         tool("read", f"cat {DATA}/config_v3.yaml", f"rtk read {DATA}/config_v3.yaml", DATA),
         A("Config is ready."), CONT]
    qa = [("What is the current value of database.max_connections?", ["250"]),
          ("What was max_connections before it was changed?", ["100"]),
          ("Which feature was disabled?", ["feature_21"]),
          ("What is rollout_pct for feature_37?", [str((37 * 13) % 100)]),
          ("What server port is configured?", ["9090"]),
          ("What is the database ssl_mode?", ["require"])]
    return m, qa


def main():
    global REPO
    REPO = fetch_repo(*OPENALGO)
    DATA.mkdir(exist_ok=True)
    out = {}
    for name, fn in [("s1_tests", s1), ("s2_incident", s2), ("s3_repo", s3), ("s4_data", s4),
                     ("s5_longchat", s5), ("s6_config", s6)]:
        msgs, qa = fn()
        out[name] = {"messages": msgs, "qa": [{"q": q, "a": a} for q, a in qa]}
    (HERE / "corpus.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        n_tool = sum(1 for m in v["messages"] if m["role"] == "tool")
        print(k, len(v["messages"]), "msgs", n_tool, "tool", len(v["qa"]), "qa")


if __name__ == "__main__":
    main()
