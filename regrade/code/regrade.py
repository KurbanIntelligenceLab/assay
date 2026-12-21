"""E-A: independent re-grading of the 64 figure tasks' gold labels.

ScienceAgentBench labels a figure task by asking GPT-4o (gpt-4o-2024-05-13) to score the produced
figure against the reference figure, 3 samples averaged, success iff mean >= 60. This script runs
the benchmark's own prompt (copied verbatim from code/assay_sab_grader.py, PROMPT_ORIGIN) with
graders from other model families, so we can measure how often GPT-4o's label is disputed and
replay every analysis under the alternative labels.

One sample per grader per figure (temperature 0.2 where supported, reasoning off). Task 63 needs
two figures, both >= 60 (same AND rule as its eval script).

Usage: python3 regrade.py --grader google/gemini-3.8-flash --provider google-ai-studio \
           [--limit N] [--workers 16]
Results are appended to out/<grader-slug>.jsonl (resumable: done keys are skipped).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
# Paths can be overridden so the same script runs on the cluster next to the archived figures.
LOG = os.environ.get("EA_LOG", os.path.join(ROOT, "results_e11FI", "attempts.jsonl"))
GOLD_DIR = os.environ.get("EA_GOLD", os.path.join(ROOT, "AAMAS_data", "benchmark", "eval_programs", "gold_results"))
PRED_DIR = os.environ.get("EA_PRED", os.path.join(HERE, "pred_figs"))
GRADER_SRC = os.environ.get("EA_GRADER_SRC", os.path.join(ROOT, "code", "assay_sab_grader.py"))
MANIFEST = os.path.join(HERE, "task_manifest.json")
URL = "https://openrouter.ai/api/v1/chat/completions"

# Read verbatim from code/assay_sab_grader.py (a copy of the benchmark's gpt4_visual_judge.py),
# so the prompt cannot drift from the one that produced the gold labels.
PROMPT_ORIGIN = re.search(r'PROMPT_ORIGIN = """(.*?)"""',
                          open(GRADER_SRC).read(), re.S).group(1)

_lock = threading.Lock()
REASONING = {"enabled": False}


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def call(key, grader, provider, pred_path, gold_path, no_temp):
    content = [{"type": "text", "text": PROMPT_ORIGIN},
               {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64(pred_path)}},
               {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64(gold_path)}}]
    body = {"model": grader, "messages": [{"role": "user", "content": content}],
            "max_tokens": 1000, "usage": {"include": True},
            "reasoning": REASONING,
            "provider": {"order": [provider], "allow_fallbacks": False}}
    if not no_temp:
        body["temperature"] = 0.2
        body["top_p"] = 0.95
    last = None
    for attempt in range(6):
        p = subprocess.run(["curl", "-s", "--max-time", "240", "-X", "POST", URL,
                            "-H", f"Authorization: Bearer {key}",
                            "-H", "Content-Type: application/json", "--data-binary", "@-"],
                           input=json.dumps(body), capture_output=True, text=True)
        try:
            r = json.loads(p.stdout)
        except Exception:
            last = p.stdout[:300] or p.stderr[:300]
            time.sleep(2 ** attempt)
            continue
        if "error" in r:
            last = json.dumps(r["error"])[:300]
            time.sleep(2 ** attempt)
            continue
        text = r["choices"][0]["message"].get("content") or ""
        m = re.search(r"\[FINAL SCORE\]\s*:?\s*\**\s*(\d{1,3})", text)
        if m is None:
            last = "no score: " + text[-300:]
            time.sleep(1)
            continue
        u = r.get("usage", {})
        return {"score": int(m.group(1)), "cost": float(u.get("cost") or 0.0),
                "ptok": u.get("prompt_tokens"), "ctok": u.get("completion_tokens"),
                "provider": r.get("provider"), "text_tail": text[-400:]}
    raise RuntimeError(f"failed after retries: {last}")


def jobs():
    man = json.load(open(MANIFEST))
    out = []
    for line in open(LOG):
        r = json.loads(line)
        if not r["figure_task"]:
            continue
        t = r["task"]
        adir = os.path.join(PRED_DIR, f"{r['agent']}__{t}__{int(r['attempt']):02d}")
        figs = []
        for pred, gold in zip(man[t]["pred"], man[t]["gold"]):
            pp = os.path.join(adir, os.path.basename(pred))
            figs.append((pp if os.path.exists(pp) else None, os.path.join(GOLD_DIR, gold)))
        out.append({"key": f"{r['agent']}|{t}|{r['attempt']}", "agent": r["agent"], "task": t,
                    "attempt": r["attempt"], "gpt4o_score": (r["primary_grader_scores"] or [None])[0],
                    "gpt4o_correct": r["correct"], "figs": figs})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grader", required=True)
    ap.add_argument("--provider", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no-temp", action="store_true")
    ap.add_argument("--samples", type=int, default=3, help="samples per figure, averaged (benchmark uses 3)")
    ap.add_argument("--subset", default="", help="file with attempt keys to grade (one per line)")
    ap.add_argument("--tag", default="", help="suffix for the output file")
    ap.add_argument("--budget", type=float, default=15.0, help="stop when spend exceeds this ($)")
    ap.add_argument("--reasoning", default="off", help="off | low | minimal")
    a = ap.parse_args()
    global REASONING
    REASONING = {"enabled": False} if a.reasoning == "off" else {"effort": a.reasoning}
    key = open(os.path.expanduser("~/.openrouter_key")).read().strip()
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    path = os.path.join(HERE, "out", a.grader.replace("/", "__") + (f"__{a.tag}" if a.tag else "") + ".jsonl")
    done = set()
    spent = 0.0
    if os.path.exists(path):
        for line in open(path):
            d = json.loads(line)
            done.add(d["key"])
            spent += d.get("cost", 0.0)
    todo = [j for j in jobs() if j["key"] not in done]
    if a.subset:
        keep = set(open(a.subset).read().split())
        todo = [j for j in todo if j["key"] in keep]
    # attempts with no produced figure need no call: the benchmark scores them 0
    nofig = [j for j in todo if any(f[0] is None for f in j["figs"])]
    todo = [j for j in todo if all(f[0] is not None for f in j["figs"])]
    with open(path, "a") as fo:
        for j in nofig:
            fo.write(json.dumps({"key": j["key"], "agent": j["agent"], "task": j["task"],
                                 "attempt": j["attempt"], "gpt4o_score": j["gpt4o_score"],
                                 "gpt4o_correct": j["gpt4o_correct"], "scores": [0],
                                 "correct": False, "nofig": True, "cost": 0.0}) + "\n")
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} attempts to grade, {len(nofig)} without figure, spent so far ${spent:.3f}",
          flush=True)

    def work(j):
        res, scores = [], []
        for p, g in j["figs"]:
            fig = [call(key, a.grader, a.provider, p, g, a.no_temp) for _ in range(a.samples)]
            res += fig
            scores.append(sum(x["score"] for x in fig) / len(fig))  # mean of samples, as the benchmark does
        return {"key": j["key"], "agent": j["agent"], "task": j["task"], "attempt": j["attempt"],
                "gpt4o_score": j["gpt4o_score"], "gpt4o_correct": j["gpt4o_correct"],
                "scores": scores, "samples": [x["score"] for x in res],
                "correct": all(s >= 60 for s in scores), "nofig": False,
                "cost": sum(x["cost"] for x in res), "ptok": sum((x["ptok"] or 0) for x in res),
                "ctok": sum((x["ctok"] or 0) for x in res), "provider": res[0]["provider"],
                "text_tail": res[-1]["text_tail"]}

    n = 0
    with ThreadPoolExecutor(a.workers) as ex, open(path, "a") as fo:
        futs = {ex.submit(work, j): j for j in todo}
        for f in as_completed(futs):
            try:
                d = f.result()
            except Exception as e:
                print("ERR", futs[f]["key"], str(e)[:200], flush=True)
                continue
            with _lock:
                fo.write(json.dumps(d) + "\n")
                fo.flush()
                spent += d["cost"]
                n += 1
            if n % 100 == 0:
                print(f"{n}/{len(todo)} done, spent ${spent:.3f}", flush=True)
            if spent > a.budget:
                print(f"BUDGET STOP at ${spent:.3f}", flush=True)
                ex.shutdown(cancel_futures=True)
                break
    print(f"finished: {n} graded, total spent ${spent:.3f}", flush=True)


if __name__ == "__main__":
    main()
