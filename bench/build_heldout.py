"""HELD-OUT benchmark corpus.

Written after Strata's heuristics were frozen and never used to tune them.
It deliberately uses different repos, formats and failure modes from the dev
corpus (build_corpus.py): `git log --stat`, `git show` diffs, Java stack traces,
nested Kubernetes JSON, CSV, a support chat with a *corrected* fact, and an
iterative debug loop whose test runs supersede each other.
"""
import json
import random
import re
import shutil
from pathlib import Path

from build_corpus import CACHE, DATA, HERE, SAMPLE, A, U, fetch_repo, sh, tool

FLASK = ("https://github.com/pallets/flask", "49943b5a94413a530761350f04e896f76e8d620e")
rnd = random.Random(2027)
HD = DATA / "heldout"
CONT = U("Great, thanks. Hold on to all of that; I'll come back with follow-ups.")


# ------------------------------------------------------------------ H1 flask exploration
def h1(repo):
    log = sh("git log -n 60 --stat --no-color", repo)
    commits = re.split(r"(?m)^commit ", log)[1:]
    def parse(c):
        sha = c.split("\n", 1)[0].strip()
        subj = re.search(r"\n\n    (.+)", c).group(1).strip()
        files = re.search(r"(\d+) files? changed", c)
        return sha, subj, int(files.group(1)) if files else None
    parsed = [parse(c) for c in commits]
    sha47, subj47, _ = parsed[47]
    multi = [p for p in parsed[10:40] if p[2] and p[2] >= 2]
    _, subjm, nfm = multi[len(multi) // 2]
    grep_cmd = "grep -n '    def ' src/flask/app.py"
    g = sh(grep_cmd, repo)
    mk = next(l for l in g.splitlines() if "def make_response" in l)
    nfind = len(sh("find tests -name '*.py' | sort", repo).splitlines())
    cfg = (repo / "src/flask/config.py").read_text()
    defs = re.findall(r"^\s*def (\w+)", cfg, re.M)
    m = [U("I'm onboarding onto the Flask codebase. Whatever we change must stay compatible with "
           "Python 3.9."),
         tool("bash", "git log -n 60 --stat --no-color", "rtk git log -n 60 --stat", repo),
         A("Recent history skimmed. Let me look at the methods on the Flask app class."),
         tool("bash", grep_cmd, grep_cmd + " | rtk pipe -f grep", repo),
         A("Now the test layout."),
         tool("bash", "find tests -name '*.py' | sort", "rtk find tests -name '*.py'", repo),
         A("And the config module."),
         tool("read", "cat src/flask/config.py", "rtk read src/flask/config.py", repo),
         A("Config is a dict subclass with loaders for files, env vars, objects and mappings."), CONT]
    qa = [(f'What is the commit hash (short or full) of the commit titled "{subj47}"?', [sha47[:7]]),
          (f'How many files were changed in the commit titled "{subjm}"?', [str(nfm)]),
          ("On which line of src/flask/app.py is make_response defined (per the grep output)?",
           [mk.split(":")[0]]),
          ("How many .py files are under tests/ according to the find output?", [str(nfind)]),
          ("What is the name of the last method defined in src/flask/config.py?", [defs[-1]]),
          ("Which Python version must changes stay compatible with?", ["3.9"])]
    return m, qa


# ------------------------------------------------------------------ H2 java service log
def h2():
    L = []
    t = 0
    def ts():
        nonlocal t
        t += rnd.randint(1, 4)
        return f"2027-03-02 09:{t // 60 % 60:02d}:{t % 60:02d}.{rnd.randint(0, 999):03d}"
    npe = ["java.lang.NullPointerException: Cannot invoke \"com.acme.cart.Item.getSku()\" because \"item\" is null",
           "\tat com.acme.cart.CartService.total(CartService.java:88)",
           "\tat com.acme.cart.CartController.checkout(CartController.java:41)",
           "\tat org.springframework.web.servlet.FrameworkServlet.service(FrameworkServlet.java:897)",
           "\tat java.base/java.lang.Thread.run(Thread.java:833)"]
    for i in range(420):
        r = rnd.random()
        if i in (60, 190, 333):
            L.append(f"{ts()} ERROR [http-nio-8080-exec-{rnd.randint(1, 9)}] c.a.c.CartController - request failed")
            L.extend(npe)
        elif i == 271:
            L.append(f"{ts()} ERROR [pool-3-thread-7] c.a.p.PaymentWorker - charge failed for order 99812")
            L += ["com.acme.payments.PaymentException: gateway call failed",
                  "\tat com.acme.payments.PaymentWorker.process(PaymentWorker.java:57)",
                  "\tat java.base/java.util.concurrent.ThreadPoolExecutor.runWorker(ThreadPoolExecutor.java:1136)",
                  "Caused by: java.net.SocketTimeoutException: Read timed out",
                  "\tat java.base/java.net.SocketInputStream.socketRead0(Native Method)",
                  "\tat com.acme.payments.GatewayClient.charge(GatewayClient.java:212)",
                  "\t... 4 more"]
        elif r < 0.15 or i == 145:
            ms = 9120 if i == 145 else rnd.randint(300, 900)
            L.append(f"{ts()} WARN  [db-pool-{rnd.randint(1, 4)}] c.a.d.QueryLogger - slow query took {ms}ms "
                     f"table=orders")
        else:
            L.append(f"{ts()} INFO  [http-nio-8080-exec-{rnd.randint(1, 9)}] c.a.w.AccessLog - "
                     f"{rnd.choice(['GET', 'POST'])} /api/{rnd.choice(['cart', 'items', 'user'])} 200")
    HD.mkdir(parents=True, exist_ok=True)
    (HD / "service.log").write_text("\n".join(L) + "\n")
    m = [U("The cart-service in staging is throwing errors. Investigate service.log. Don't redeploy "
           "anything until we know the root cause."),
         tool("bash", f"cat {HD}/service.log", f"rtk log {HD}/service.log", HD),
         A("There are a few distinct problems in that log. Let me summarize them in a moment."), CONT]
    qa = [("What is the root-cause exception class of the payment failure (the 'Caused by')?",
           ["SocketTimeoutException", "java.net.SocketTimeoutException"]),
          ("At which line of GatewayClient.java did it occur?", ["212"]),
          ("Which thread logged the payment failure?", ["pool-3-thread-7"]),
          ("How many times did the NullPointerException occur?", ["3", "three"]),
          ("What was the slowest query time in ms?", ["9120"]),
          ("Which order id failed to be charged?", ["99812"])]
    return m, qa


# ------------------------------------------------------------------ H3 kubernetes
def h3():
    items = []
    apps = ["web", "api", "worker", "payments", "search"]
    for i in range(40):
        app = apps[i % 5]
        name = f"{app}-{rnd.randint(100000, 999999):x}-{''.join(rnd.choice('abcdefghjk') for _ in range(5))}"
        st = {"name": app, "ready": True, "restartCount": rnd.randint(0, 2),
              "state": {"running": {"startedAt": f"2027-03-01T0{rnd.randint(0, 9)}:00:00Z"}},
              "image": f"registry.acme.io/{app}:2.4.0"}
        items.append({"metadata": {"name": name, "namespace": "prod-east", "labels": {"app": app}},
                      "spec": {"nodeName": f"ip-10-1-{rnd.randint(1, 9)}-{rnd.randint(10, 250)}",
                               "containers": [{"name": app, "image": st["image"]}]},
                      "status": {"phase": "Running", "containerStatuses": [st]}})
    crash, rc, oom = items[13], items[22], items[31]
    cs = crash["status"]["containerStatuses"][0]
    cs.update(ready=False, restartCount=17, state={"waiting": {"reason": "CrashLoopBackOff"}})
    rc["spec"]["containers"][0]["image"] = rc["status"]["containerStatuses"][0]["image"] = \
        f"registry.acme.io/{rc['metadata']['labels']['app']}:2.4.1-rc3"
    oom["status"]["containerStatuses"][0]["lastState"] = {"terminated": {"reason": "OOMKilled", "exitCode": 137}}
    (HD / "pods.json").write_text(json.dumps({"apiVersion": "v1", "kind": "List", "items": items}, indent=2))
    m = [U("Check the pods in prod-east; something is flapping. Use read-only kubectl commands only."),
         tool("bash", f"cat {HD}/pods.json", f"rtk json {HD}/pods.json", HD),
         A("I have the pod list. A couple of pods look unhealthy."), CONT]
    qa = [("Which pod is in CrashLoopBackOff? Give its name.", [crash["metadata"]["name"]]),
          ("How many restarts does that pod have?", ["17"]),
          ("Which pod runs a release-candidate (rc) image?", [rc["metadata"]["name"]]),
          ("What was the last termination reason of pod " + oom["metadata"]["name"] + "?", ["OOMKilled"]),
          ("On which node is pod " + items[5]["metadata"]["name"] + " scheduled?",
           [items[5]["spec"]["nodeName"]]),
          ("What kind of kubectl commands are allowed?", ["read-only", "read only"])]
    return m, qa


# ------------------------------------------------------------------ H4 CSV
def h4():
    regions = ["NA-EAST", "NA-WEST", "EU-CENTRAL", "EU-NORTH", "APAC-EAST"]
    rows = ["date,region,sku,units,revenue_usd"]
    data = []
    for i in range(420):
        d = f"2027-02-{1 + i % 28:02d}"
        reg = rnd.choice(regions)
        sku = f"SKU-{rnd.randint(1000, 1060)}"
        u = rnd.randint(1, 40)
        data.append([d, reg, sku, u, round(u * rnd.uniform(9, 30), 2)])
    data[99][1] = data[301][1] = "APAC-SOUTH"
    data[177][2], data[177][4] = "SKU-7777", -1249.5
    data[250][3] = 950
    rows += [",".join(map(str, r)) for r in data]
    (HD / "sales.csv").write_text("\n".join(rows) + "\n")
    m = [U("Here's February's sales export. Report revenue in USD and exclude internal test SKUs if any."),
         tool("bash", f"cat {HD}/sales.csv", f"rtk read {HD}/sales.csv", HD),
         A("Loaded 420 rows of February sales."), CONT]
    qa = [("Which SKU has a negative revenue (a refund)?", ["SKU-7777"]),
          ("On what date was that refund?", [data[177][0]]),
          ("How many rows are from the APAC-SOUTH region?", ["2", "two"]),
          ("What is the largest 'units' value in a single row?", ["950"]),
          ("Which SKU sold 950 units?", [data[250][2]]),
          ("What are the column names of the export?", ["revenue_usd"])]
    return m, qa


# ------------------------------------------------------------------ H5 code review diff
def h5(repo):
    shas = sh("git log -n 60 --format=%H --no-merges", repo).split()
    pick = None
    for s in shas:
        num = sh(f"git show --numstat --format= {s}", repo).splitlines()
        tot = sum(int(a) + int(b) for a, b, *_ in (l.split("\t") for l in num) if a.isdigit() and b.isdigit())
        if 3 <= len(num) <= 8 and 60 <= tot <= 400:
            pick, numstat = s, num
            break
    author = sh(f"git show -s --format=%an {pick}", repo)
    rows = [l.split("\t") for l in numstat if l.split("\t")[0].isdigit()]
    biggest = max(rows, key=lambda r: int(r[0]) + int(r[1]))[2]
    ins = sum(int(r[0]) for r in rows)
    m = [U(f"Please review commit {pick[:10]} before we cherry-pick it to the 3.1 branch. Be strict "
           "about backwards compatibility."),
         tool("bash", f"git show --no-color {pick}", f"rtk git show {pick}", repo),
         A("I've read the full diff. Overall the change looks reasonable."), CONT]
    qa = [("Who authored the commit under review?", [author]),
          ("Which file had the most lines changed in that commit?", [biggest, biggest.split("/")[-1]]),
          ("How many files were changed?", [str(len(numstat))]),
          ("How many lines were inserted in total?", [str(ins)]),
          ("Which branch is the commit going to be cherry-picked to?", ["3.1"]),
          ("What should the review be strict about?", ["backwards compatibility", "backward compatibility"])]
    return m, qa


# ------------------------------------------------------------------ H6 support chat
def h6():
    boiler = ("Thank you for reaching out to Acme Support. I completely understand how frustrating this "
              "must be, and I'm here to help. Per our policy, refunds are processed within 5-7 business "
              "days to the original payment method once approved. ")
    m = [U("Hi, my order ORD-7731-QX arrived and the ceramic teapot was shattered."),
         A(boiler + "Could you confirm the email on the order?"),
         U("It's jules.r@example.org."),
         A(boiler + "Thanks. I see two items on the order: a ceramic teapot and a bamboo tray."),
         U("Only the teapot is damaged, the tray is fine."),
         A(boiler + "Understood. Would you prefer a replacement or a refund?"),
         U("A refund please. Also I moved — ship anything future to 42 Wallaby Way, Sydney."),
         A(boiler + "I've updated the shipping address. The teapot was $79.00 plus $7.40 tax."),
         U("So the refund would be $86.40?"),
         A(boiler + "Yes, a refund of $86.40 has been approved."),
         U("Actually, please use my work email for updates instead: j.reyes@acme-partners.com"),
         A(boiler + "Done, I've updated your contact email."),
         U("Can you also note I'm away until April 3rd?"),
         A(boiler + "Noted on your account."), CONT]
    qa = [("What is the order number?", ["ORD-7731-QX"]),
          ("Which item was damaged?", ["teapot", "ceramic teapot"]),
          ("What refund amount was approved?", ["86.40", "$86.40"]),
          ("What is the customer's CURRENT contact email?", ["j.reyes@acme-partners.com"]),
          ("What is the new shipping address?", ["42 Wallaby Way"]),
          ("Until when is the customer away?", ["April 3", "April 3rd"])]
    return m, qa


# ------------------------------------------------------------------ H7 iterative debug loop
def h7():
    base = (SAMPLE / "calc.py").read_text()
    fixes = [base,
             base.replace("return round(x, 2)          # bug: banker's rounding on floats",
                          "return float(Decimal(str(x)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))"),
             None, None]
    fixes[2] = fixes[1].replace("return amount * rates[region]   # bug: KeyError for unknown regions",
                                "return amount * rates.get(region, 0)")
    fixes[3] = fixes[2]
    runs = []
    for i, src in enumerate(fixes):
        d = CACHE / f"iter{i}"
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(SAMPLE, d, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        (d / "calc.py").write_text(src)
        if i == 3:  # last step: the test's expected value itself was wrong
            tp = d / "tests" / "test_calc.py"
            tp.write_text(tp.read_text().replace("== 23.92", "== 23.87"))
        runs.append(tool("bash", "python -m pytest -v -p no:cacheprovider", "rtk pytest -v", d))
        runs[-1]["raw"] = runs[-1]["raw"].replace(str(d), "/work/sampleproj")
        if runs[-1]["rtk"]:
            runs[-1]["rtk"] = runs[-1]["rtk"].replace(str(d), "/work/sampleproj")
    summ = [re.search(r"=+ (.*?) in [\d.]+s", r["raw"]).group(1) for r in runs]
    m = [U("Fix the failing tests in sampleproj one at a time, re-running the suite after each fix. "
           "Keep the public function signatures unchanged."),
         runs[0], A("Three failures. Starting with round_money: switching to Decimal ROUND_HALF_UP."),
         runs[1], A("Rounding fixed. Next, tax() for unknown regions: default the rate to 0."),
         runs[2], A("Down to one. The expected value 23.92 in test_invoice_total is wrong; the correct total is "
           "23.87, so I corrected the test."),
         runs[3], A("Suite status above."), CONT]
    qa = [("How many tests failed in the very first test run?", [re.search(r"(\d+) failed", summ[0]).group(1)]),
          ("Which test was the only one still failing in the third run?", ["test_invoice_total"]),
          ("What was the result summary of the final (fourth) run?", [summ[3]]),
          ("Which fix was applied first?", ["round_money", "rounding"]),
          ("What value did test_invoice_total actually get in the first run?", ["23.87"]),
          ("What must stay unchanged?", ["public function signatures", "function signatures", "signatures"])]
    return m, qa


def main():
    HD.mkdir(parents=True, exist_ok=True)
    flask = fetch_repo(*FLASK)
    out = {}
    for name, fn in [("h1_flask", lambda: h1(flask)), ("h2_javalog", h2), ("h3_k8s", h3), ("h4_csv", h4),
                     ("h5_review", lambda: h5(flask)), ("h6_support", h6), ("h7_iterdebug", h7)]:
        msgs, qa = fn()
        out[name] = {"messages": msgs, "qa": [{"q": q, "a": a} for q, a in qa]}
    (HERE / "heldout.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        blob = "\n".join(m.get("content") or m.get("raw") or "" for m in v["messages"])
        miss = [q["q"] for q in v["qa"] if not any(a.lower() in blob.lower() for a in q["a"])]
        print(k, len(v["messages"]), "msgs", sum(1 for m in v["messages"] if m["role"] == "tool"), "tool",
              "| gold missing from raw:" if miss else "", miss or "")


if __name__ == "__main__":
    main()
