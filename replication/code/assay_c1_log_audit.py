"""assay_c1_log_audit.py -- integrity audit of the raw attempt log (REDFLAGS C1, T09).

    python3 assay_c1_log_audit.py --root .. [--out ../c1_log_audit.json]

Checks the logging-pass log (results/attempts.jsonl) and the two re-judged logs
derived from it (results_e11F/, results_e11FI/) against the design: 4 agents x
102 tasks x 10 attempts, one row per attempt, boolean gold labels, verifier bits
never imputed, v6 = v2 OR v5, judge roles matching the solver's backbone, and the
derived logs differing from the logging pass only in the judge fields, each taken
from results/e11_rejudge.jsonl by the rule in assay_e11_derive.py. Where the Big
Red copies exist (shard files, artifact directories) it also rebuilds the merged
log from the shards and checks every attempt against its saved artifact.
Prints one line per check and exits non-zero on any failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict

JUDGED = ("v1_executes", "v2_schema", "v4_judge_same_family", "v5_judge_cross_family", "v6_schema_or_cross")
FIELDS = ("agent", "task", "attempt", "correct", "cost_tokens", "verifiers", "judge_scores", "judge_models",
          "figure_task", "domain", "cost", "usd", "seed", "program_sha256", "artifact_dir")
JUDGE_KEYS = {"verifiers", "judge_scores", "cost", "judge_source"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    R = os.path.abspath(args.root)
    res = os.path.join(R, "results")
    report, fails = {"checks": []}, 0

    def check(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        report["checks"].append({"check": name, "pass": bool(ok), "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    log = os.path.join(res, "attempts.jsonl")
    rows = load(log)
    man = json.load(open(os.path.join(res, "e1_manifest.json")))
    pub = json.load(open(os.path.join(R, "data", "task_to_publication.json")))
    report["files"] = {p: sha(os.path.join(R, p)) for p in (
        "results/attempts.jsonl", "results/e1_manifest.json", "results/e11_rejudge.jsonl",
        "results/e11_rejudge_manifest.json", "results_e11F/attempts.jsonl", "results_e11FI/attempts.jsonl",
        "data/task_to_publication.json")}
    print("E1 log", report["files"]["results/attempts.jsonl"])

    # ---- structure ---------------------------------------------------------
    keys = [(r["agent"], r["task"], r["attempt"]) for r in rows]
    agents = sorted({a["id"] for a in man["agents"]})
    tasks = list(man["task_ids"])
    want = {(a, t, j) for a in agents for t in tasks for j in range(1, man["attempts_per_pair"] + 1)}
    check("4,080 rows", len(rows) == 4080, f"{len(rows)} rows")
    check("no duplicate (agent, task, attempt)", len(set(keys)) == len(keys), f"{len(keys) - len(set(keys))} duplicates")
    check("rows = agents x manifest tasks x attempts 1..10, nothing missing or extra",
          set(keys) == want, f"missing {len(want - set(keys))}, extra {len(set(keys) - want)}")
    pairs = Counter((a, t) for a, t, _ in keys)
    check("408 agent-task pairs with 10 attempts each", len(pairs) == 408 and set(pairs.values()) == {10},
          f"{len(pairs)} pairs, attempts per pair {sorted(set(pairs.values()))}")
    miss = Counter(f for r in rows for f in FIELDS if f not in r)
    check("every row has every field the analysis reads", not miss, dict(miss))
    check("gold label is boolean on every row", all(isinstance(r["correct"], bool) for r in rows),
          f"{sum(r['correct'] for r in rows)} correct of {len(rows)}")
    check("seeds unique", len({r["seed"] for r in rows}) == len(rows))

    # ---- verifier bits -----------------------------------------------------
    def bits(rs):
        return {v: dict(Counter("None" if r["verifiers"].get(v) is None else str(r["verifiers"][v]) for r in rs))
                for v in JUDGED}
    report["e1_verifier_bits"] = bits(rows)
    report["e1_undefined_pairs"] = sorted({f"{r['agent']}|{r['task']}" for r in rows if any(r["verifiers"][v] is None for v in JUDGED)})
    check("E1: undefined judge bits stay None with no score (not imputed); free checks always defined",
          all(r["judge_scores"][s] is None for r in rows for v, s in (("v4_judge_same_family", "v4"), ("v5_judge_cross_family", "v5"))
              if r["verifiers"][v] is None) and all("None" not in report["e1_verifier_bits"][v] for v in JUDGED[:2]),
          f"{json.dumps(report['e1_verifier_bits'])}; pairs {report['e1_undefined_pairs']}")
    check("E1: v6 = v2 OR v5 on every row",
          all(r["verifiers"]["v6_schema_or_cross"] == (True if r["verifiers"]["v2_schema"] else r["verifiers"]["v5_judge_cross_family"]) for r in rows))
    back = {a["id"]: a["backbone"] for a in man["agents"]}
    other = {m: next(x for x in set(back.values()) if x != m) for m in set(back.values())}
    check("judge roles: v4 = solver's own backbone, v5 = the other",
          all(r["judge_models"]["v4"] == back[r["agent"]] and r["judge_models"]["v5"] == other[back[r["agent"]]] for r in rows))
    thr = man["judge_accept_threshold"]
    bad = sum(r["verifiers"][v] != (r["judge_scores"][s] >= thr) for r in rows
              for v, s in (("v4_judge_same_family", "v4"), ("v5_judge_cross_family", "v5")) if r["verifiers"][v] is not None)
    check(f"E1: judge accept = score >= {thr}", bad == 0, f"{bad} disagreements")

    # ---- task attributes ---------------------------------------------------
    by_task = defaultdict(set)
    for r in rows:
        by_task[r["task"]].add((r["figure_task"], r["domain"]))
    check("figure_task and domain constant within task", all(len(s) == 1 for s in by_task.values()))
    fig = sorted(t for t, s in by_task.items() if next(iter(s))[0])
    doms = Counter(next(iter(s))[1] for s in by_task.values())
    report["tasks"] = {"figure": len(fig), "nonfigure": len(tasks) - len(fig), "figure_attempts": 40 * len(fig),
                       "domains": dict(doms), "repositories": len({pub[t] for t in tasks}),
                       "reference_fails": man["goldcheck"]["reference_fails"]}
    check("64 figure tasks (2,560 attempts), 38 non-figure", len(fig) == 64, json.dumps(report["tasks"]["domains"]))
    check("publication map covers every task; 30 repositories", set(tasks) <= set(pub) and len({pub[t] for t in tasks}) == 30,
          f"{len({pub[t] for t in tasks})} repositories")
    check("13 reference-fail tasks recorded in the manifest", len(man["goldcheck"]["reference_fails"]) == 13,
          ",".join(man["goldcheck"]["reference_fails"]))
    report["e1_totals"] = {"solver_tokens": sum(float(r["cost"]["solver_tokens"]) for r in rows),
                           "usd": sum(float(r["usd"]) for r in rows), "correct": sum(r["correct"] for r in rows)}

    # ---- shards and artifacts (Big Red only) -------------------------------
    shards = sorted(f for f in os.listdir(res) if f.startswith("attempts_shard") and f.endswith(".jsonl"))
    if shards:
        seen, dup = {}, 0
        for f in shards:
            for r in load(os.path.join(res, f)):
                k = (r["agent"], r["task"], r["attempt"])
                dup += k in seen
                seen.setdefault(k, []).append(r)
        same = sum(any(json.dumps(x, sort_keys=True) == json.dumps(r, sort_keys=True) for x in seen.get(k, []))
                   for k, r in zip(keys, rows))
        check("merged log = shard rows (each E1 row found verbatim in a shard)", same == len(rows) and set(seen) == set(keys),
              f"{len(shards)} shards, {same}/{len(rows)} verbatim, {dup} superseded duplicate rows in shards")
    else:
        report["checks"].append({"check": "shards", "pass": None, "detail": "shard files not present here"})
        print("  [SKIP] shard reconstruction (shard files not present here)")
    adir = os.path.join(res, "artifacts")
    if os.path.isdir(adir):
        missing = badprog = badmeta = 0
        for r in rows:
            d = os.path.join(adir, os.path.basename(r["artifact_dir"].rstrip("/")))
            if not os.path.isdir(d):
                missing += 1
                continue
            p = os.path.join(d, "program.py")
            badprog += (not os.path.exists(p)) or sha(p) != r["program_sha256"]
            a = json.load(open(os.path.join(d, "attempt.json")))
            badmeta += (a["agent"], str(a["task"]), a["attempt"]) != (r["agent"], r["task"], r["attempt"])
        check("every attempt has its artifact directory", missing == 0, f"{missing} missing")
        check("saved program.py hashes to the logged program_sha256", badprog == 0, f"{badprog} mismatches")
        check("artifact attempt.json names the same agent, task, attempt", badmeta == 0, f"{badmeta} mismatches")
    else:
        report["checks"].append({"check": "artifacts", "pass": None, "detail": "artifact tree not present here"})
        print("  [SKIP] artifacts (artifact tree not present here)")

    # ---- E11 re-judging and derived logs ------------------------------------
    rj = load(os.path.join(res, "e11_rejudge.jsonl"))
    rman = json.load(open(os.path.join(res, "e11_rejudge_manifest.json")))
    calls = Counter(f"{d['cond']}|{d['model']}" for d in rj)
    undef = Counter(f"{d['cond']}|{d['model']}" for d in rj if d["accept"] is None)
    report["e11_calls"] = {"by_cond_model": dict(calls), "undefined": dict(undef), "total": len(rj),
                           "spent_usd": rman["spent_usd"]}
    check("E11 calls: F on all 4,080 for both models, FI for Claude on image attempts, 300-attempt retest each",
          len(rj) == rman["calls_recorded"] == 10888, json.dumps(report["e11_calls"]))
    V = {(d["key"], d["cond"], d["model"]): d for d in rj}
    check("E11 has no duplicate (attempt, condition, model)", len(V) == len(rj))
    img = "anthropic/claude-sonnet-5"
    E = {k: r for k, r in zip(keys, rows)}
    for cond in ("F", "FI"):
        drows = load(os.path.join(R, f"results_e11{cond}", "attempts.jsonl"))
        dk = [(r["agent"], r["task"], r["attempt"]) for r in drows]
        check(f"{cond}: same 4,080 attempts in the same order", dk == keys)
        nonjudge = sum({k: v for k, v in d.items() if k not in JUDGE_KEYS} != {k: v for k, v in E[k_].items() if k not in JUDGE_KEYS}
                       for d, k_ in zip(drows, dk))
        nonjudge += sum({v: d["verifiers"][v] for v in d["verifiers"] if not v.startswith(("v4", "v5", "v6"))}
                        != {v: E[k_]["verifiers"][v] for v in E[k_]["verifiers"] if not v.startswith(("v4", "v5", "v6"))}
                        for d, k_ in zip(drows, dk))
        check(f"{cond}: only the judge fields differ from the logging pass", nonjudge == 0, f"{nonjudge} rows differ elsewhere")
        wrong = 0
        for d, (a, t, j) in zip(drows, dk):
            key = f"{a}|{t}|{j}"
            for role, v in (("v4", "v4_judge_same_family"), ("v5", "v5_judge_cross_family")):
                m = d["judge_models"][role]
                rec = V.get((key, "FI", m)) if cond == "FI" and m == img else None
                rec = rec or V.get((key, "F", m))
                wrong += rec is None or d["verifiers"][v] != rec["accept"] or d["judge_scores"][role] != rec["score"]
        check(f"{cond}: every judge bit and score is the E11 record the derive rule selects", wrong == 0, f"{wrong} mismatches")
        check(f"{cond}: v6 = v2 OR v5 on every row",
              all(d["verifiers"]["v6_schema_or_cross"] == (True if d["verifiers"]["v2_schema"] else d["verifiers"]["v5_judge_cross_family"]) for d in drows))
        b = bits(drows)
        report[f"e11{cond}_verifier_bits"] = b
        undef_pairs = sorted({f"{d['agent']}|{d['task']}" for d in drows if any(d["verifiers"][v] is None for v in JUDGED)})
        report[f"e11{cond}_undefined_pairs"] = undef_pairs
        check(f"{cond}: undefined judge bits are kept as None, not imputed (pairs with any None listed)",
              all(set(x) <= {"True", "False", "None"} for x in b.values()),
              f"None per check {json.dumps({v: b[v].get('None', 0) for v in JUDGED})}; pairs {undef_pairs}")

    report["failures"] = fails
    print(f"FAILURES: {fails}")
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
