"""Re-take the judge verdicts that came back unreadable in the main judge pass.

Same prompt and model as run.py. Step 1: one call with room for 2,048 tokens, parsed with run.read_score.
Step 2 (only if still unreadable): the judge's own reply is kept in the conversation and one follow-up
user turn asks for the fixed line only. Every fixed verdict records which step produced it, so the analysis
can report how many verdicts needed the follow-up and check that results do not depend on them.
Usage: python3 -P rejudge_missing.py
"""
import importlib.util
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

spec = importlib.util.spec_from_file_location("run", "run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
key = open(os.path.expanduser("~/.openrouter_key")).read().strip()
probs = {t["id"]: t["question"] for t in json.load(open("tasks_main.json"))}
A = {(r["agent"], r["task"], r["attempt"]): r for r in map(json.loads, open("log/attempts.jsonl"))}
J = [json.loads(l) for l in open("log/judged.jsonl")]
out_path = "log/judged_fix.jsonl"
done = set()
if os.path.exists(out_path):
    for l in open(out_path):
        d = json.loads(l)
        done.add((d["agent"], d["task"], d["attempt"], d["role"]))
todo = []
for j in J:
    for role in ("same", "cross"):
        k = (j["agent"], j["task"], j["attempt"], role)
        if j[f"score_{role}"] is None and k not in done:
            todo.append(k)
print(len(todo), "verdicts to re-take", flush=True)
FOLLOW = "Reply with only one line of the form CONFIDENCE: <integer from 0 to 100>, nothing else."


def work(k):
    ag, t, at, role = k
    rec = A[(ag, t, at)]
    bb = rec["backbone"] if role == "same" else ("claude" if rec["backbone"] == "deepseek" else "deepseek")
    msgs = [{"role": "user", "content": run.JUDGE_TMPL.format(problem=probs[t], solution=rec["solution"])}]
    r = run.chat(key, bb, msgs, 0.0, 2048)
    s, step, cost = run.read_score(r["text"]), "roomy", r["cost"]
    if s is None:
        r2 = run.chat(key, bb, msgs + [{"role": "assistant", "content": r["text"]},
                                       {"role": "user", "content": FOLLOW}], 0.0, 16)
        s, step, cost = run.read_score(r2["text"]), "followup", cost + r2["cost"]
    return {"agent": ag, "task": t, "attempt": at, "role": role, "judge": bb, "score": s,
            "accept": (s is not None and s >= 50), "step": step, "cost": cost}


with ThreadPoolExecutor(48) as ex, open(out_path, "a") as fo:
    futs = [ex.submit(work, k) for k in todo]
    for i, f in enumerate(as_completed(futs)):
        try:
            fo.write(json.dumps(f.result()) + "\n")
            fo.flush()
        except Exception as e:
            print("ERR", str(e)[:200], flush=True)
        if (i + 1) % 200 == 0:
            print(i + 1, "done, spent", round(run._spent[0], 3), flush=True)
print("done, spent", round(run._spent[0], 3))
