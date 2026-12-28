"""Assay on a second domain with exact gold labels (AIME 1983-2024, integer answers), Appendix A.10.

Design (mirrors the paper's 2x2 with two backbones x two scaffolds):
  backbones: DeepSeek (deepseek-v4.1-flash, open-weight) and Anthropic (claude-haiku-5.5),
             i.e. the paper's two families, their small models.
  scaffolds: indep   - each attempt starts from scratch (Assumption 1 holds by design);
             history - attempt j sees its own attempts 1..j-1 and is told a checker rejected each.
                       Under stop-and-ship an attempt j is reached only after j-1 rejections, so
                       this log is the exact deployment chain for EVERY verifier and for the
                       reference arm; replay stays exact although attempts are now dependent.
  verifiers: v_format (free: a final integer 0-999 is stated), v_same (judge from the solver's
             family), v_cross (judge from the other family). Judges see problem + solution, never
             the answer key; they reply "CONFIDENCE: <0-100>", accept at >= 50 (paper's judge prompt, adapted).
  gold:      exact match of the stated integer with the official answer (no model in the loop).

Usage:
  python3 -P make_tasks.py <path to AIME_Dataset_1983_2024.csv>   # writes tasks_main.json
  python3 -P run.py solve  --tasks tasks_main.json --out log/attempts.jsonl [--workers 24]
  python3 -P run.py judge  --tasks tasks_main.json --out log/attempts.jsonl --judged log/judged.jsonl [--workers 32]
Both passes are resumable and stop at --budget dollars.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS = {
    # Providers are pinned through OpenRouter. The DeepSeek model is served in fp8.
    "deepseek": {"id": "deepseek/deepseek-v4.1-flash", "provider": "deepinfra/fp8", "temp_ok": True},
    "claude": {"id": "anthropic/claude-haiku-5.5", "provider": "anthropic", "temp_ok": False},
}
AGENTS = {  # agent id -> (backbone, scaffold)
    "m1": ("deepseek", "indep"), "m2": ("deepseek", "history"),
    "m3": ("claude", "indep"), "m4": ("claude", "history"),
}
SOLVE_SYS = ("You are solving a competition mathematics problem. Work it out step by step, concisely. "
             "The answer is an integer from 0 to 999. End your reply with a final line of the form\n"
             "ANSWER: <integer>")
HISTORY_TMPL = ("\n\nYou have attempted this problem before. A checker reviewed each earlier attempt "
                "below and REJECTED it. Do not simply repeat a rejected attempt; find the mistake "
                "and solve the problem again.\n\n{attempts}")
JUDGE_TMPL = """You are checking whether a solution to a competition mathematics problem is correct.

Problem:
{problem}

Solution the solver wrote:
{solution}

How likely is it that this solution's final answer is correct? Reply with one line of the form
CONFIDENCE: <integer from 0 to 100>
where 0 means certainly incorrect and 100 means certainly correct. Do not solve the problem again and do not write its answer. Write nothing else."""
MAX_ATTEMPTS = 10
PREV_CHARS = 1500  # each earlier attempt shown to the history scaffold is cut to its last 1,500 chars

_lock = threading.Lock()
_spent = [0.0]


def chat(key, backbone, messages, temperature, max_tokens):
    m = MODELS[backbone]
    body = {"model": m["id"], "messages": messages, "max_tokens": max_tokens,
            "usage": {"include": True}, "reasoning": {"enabled": False},
            "provider": {"order": [m["provider"]], "allow_fallbacks": False}}
    if m["temp_ok"] and temperature is not None:
        body["temperature"] = temperature
    last = None
    for attempt in range(7):
        p = subprocess.run(["curl", "-s", "--max-time", "300", "-X", "POST", URL,
                            "-H", f"Authorization: Bearer {key}",
                            "-H", "Content-Type: application/json", "--data-binary", "@-"],
                           input=json.dumps(body), capture_output=True, text=True)
        try:
            r = json.loads(p.stdout)
            if "error" in r:
                raise ValueError(json.dumps(r["error"])[:300])
            text = r["choices"][0]["message"].get("content") or ""
            u = r.get("usage", {})
            cost = float(u.get("cost") or 0.0)
            with _lock:
                _spent[0] += cost
            return {"text": text, "cost": cost, "ptok": u.get("prompt_tokens"),
                    "ctok": u.get("completion_tokens"), "provider": r.get("provider"),
                    "finish": r["choices"][0].get("finish_reason")}
        except Exception as e:
            last = str(e)[:300] or p.stdout[:300]
            time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"failed after retries: {last}")


def extract(text):
    m = re.findall(r"ANSWER\s*:\s*\**\s*\$?\\?(?:boxed\{)?\s*(\d{1,3})\b", text)
    return int(m[-1]) if m else None


def solve_pair(key, agent, task, out_path, done_attempts):
    backbone, scaffold = AGENTS[agent]
    prev = [d for d in done_attempts]  # earlier logged attempts of this pair, in order
    for j in range(len(prev) + 1, MAX_ATTEMPTS + 1):
        user = f"Problem:\n{task['question']}"
        if scaffold == "history" and prev:
            shown = "\n\n".join(f"--- Rejected attempt {i + 1} ---\n...{d['solution'][-PREV_CHARS:]}"
                                if len(d["solution"]) > PREV_CHARS else
                                f"--- Rejected attempt {i + 1} ---\n{d['solution']}"
                                for i, d in enumerate(prev))
            user += HISTORY_TMPL.format(attempts=shown)
        r = chat(key, backbone, [{"role": "system", "content": SOLVE_SYS},
                                 {"role": "user", "content": user}], 0.7, 6000)
        ans = extract(r["text"])
        rec = {"agent": agent, "backbone": backbone, "scaffold": scaffold, "task": task["id"],
               "year": task["year"], "number": task["number"], "attempt": j,
               "answer": ans, "gold_answer": task["answer"],
               "correct": ans is not None and ans == task["answer"],
               "v_format": ans is not None, "solution": r["text"], "cost": r["cost"],
               "ptok": r["ptok"], "ctok": r["ctok"], "provider": r["provider"], "finish": r["finish"]}
        with _lock:
            with open(out_path, "a") as fo:
                fo.write(json.dumps(rec) + "\n")
        prev.append(rec)


def read_score(text):
    """The judge answers "CONFIDENCE: <0-100>". Anything else, including a number above 100, is
    unreadable (None) and goes to the roomier retry, never to a default."""
    m = re.search(r"CONFIDENCE\s*:\s*\**\s*(\d{1,3})\b", text or "", re.I)
    if m and int(m.group(1)) <= 100:
        return int(m.group(1))
    return None

def judge_one(key, rec, problem):
    out = {}
    for role, backbone in (("same", rec["backbone"]),
                           ("cross", "claude" if rec["backbone"] == "deepseek" else "deepseek")):
        prompt = JUDGE_TMPL.format(problem=problem, solution=rec["solution"])
        score, cost = None, 0.0
        # Mirrors code/assay_sab_adapter.py: a 16-token reply first; if the judge opens with prose,
        # one roomier retry. The score is a bare number, else a labelled score, else a number
        # standing alone on the reply's last line. Never defaulted: an unreadable reply stays None.
        for cap in (16, 1024):
            r = chat(key, backbone, [{"role": "user", "content": prompt}], 0.0, cap)
            cost += r["cost"]
            score = read_score(r["text"])
            if score is not None:
                break
        out[f"score_{role}"] = score
        out[f"v_{role}"] = (score is not None and score >= 50)
        out[f"cost_judge_{role}"] = cost
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["solve", "judge"])
    ap.add_argument("--tasks", default="tasks.json")
    ap.add_argument("--out", default="log/attempts.jsonl")
    ap.add_argument("--judged", default="log/judged.jsonl")
    ap.add_argument("--agents", default="m1,m2,m3,m4")
    ap.add_argument("--limit-tasks", type=int, default=0)
    ap.add_argument("--max-attempts", type=int, default=10)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--budget", type=float, default=30.0)
    a = ap.parse_args()
    global MAX_ATTEMPTS
    MAX_ATTEMPTS = a.max_attempts
    key = open(os.path.expanduser("~/.openrouter_key")).read().strip()
    tasks = json.load(open(a.tasks))
    if a.limit_tasks:
        tasks = tasks[:a.limit_tasks]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    if a.mode == "solve":
        logged = {}
        if os.path.exists(a.out):
            for line in open(a.out):
                d = json.loads(line)
                logged.setdefault((d["agent"], d["task"]), []).append(d)
        for k in logged:
            logged[k].sort(key=lambda d: d["attempt"])
        work = [(ag, t) for t in tasks for ag in a.agents.split(",")
                if len(logged.get((ag, t["id"]), [])) < MAX_ATTEMPTS]
        print(f"{len(work)} pairs to (finish) solving", flush=True)
        n = 0
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(solve_pair, key, ag, t, a.out, logged.get((ag, t["id"]), [])): (ag, t["id"])
                    for ag, t in work}
            for f in as_completed(futs):
                try:
                    f.result()
                except Exception as e:
                    print("ERR", futs[f], str(e)[:200], flush=True)
                n += 1
                if n % 50 == 0:
                    print(f"{n}/{len(work)} pairs, spent ${_spent[0]:.2f}", flush=True)
                if _spent[0] > a.budget:
                    print(f"BUDGET STOP ${_spent[0]:.2f}", flush=True)
                    ex.shutdown(cancel_futures=True)
                    break
    else:
        probs = {t["id"]: t["question"] for t in json.load(open(a.tasks))}
        done = set()
        if os.path.exists(a.judged):
            for line in open(a.judged):
                d = json.loads(line)
                done.add((d["agent"], d["task"], d["attempt"]))
        recs = [json.loads(l) for l in open(a.out)]
        todo = [r for r in recs if (r["agent"], r["task"], r["attempt"]) not in done]
        print(f"{len(todo)} attempts to judge", flush=True)
        n = 0
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(judge_one, key, r, probs[r["task"]]): r for r in todo}
            for f in as_completed(futs):
                r = futs[f]
                try:
                    j = f.result()
                except Exception as e:
                    print("ERR", r["agent"], r["task"], r["attempt"], str(e)[:200], flush=True)
                    continue
                with _lock:
                    with open(a.judged, "a") as fo:
                        fo.write(json.dumps({"agent": r["agent"], "task": r["task"],
                                             "attempt": r["attempt"], **j}) + "\n")
                n += 1
                if n % 500 == 0:
                    print(f"{n}/{len(todo)} judged, spent ${_spent[0]:.2f}", flush=True)
                if _spent[0] > a.budget:
                    print(f"BUDGET STOP ${_spent[0]:.2f}", flush=True)
                    ex.shutdown(cancel_futures=True)
                    break
    print(f"done; this run spent ${_spent[0]:.2f}", flush=True)


if __name__ == "__main__":
    main()
