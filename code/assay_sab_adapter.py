"""
assay_sab_adapter.py -- ScienceAgentBench behind the AgentAdapter / Evaluator
interface that E1 expects.

WHAT IS COPIED FROM THE BENCHMARK, DELIBERATELY
  The prompts, the self-debug loop shape (up to 10 repairs, stop when the
  program runs and writes its output, stop early if the repair is identical)
  and the evaluation scripts are the benchmark's. We are not proposing a better
  agent; we need agents that behave like the ones people report on, so their
  per-task success rates mean something.

WHAT IS OURS, AND WHY
  * Sampling temperature is > 0 and fixed in config, not the benchmark's 0.2.
    Ten attempts at a temperature near zero are one attempt repeated, and every
    variance estimate in the paper collapses.
  * Context trimming is character-based here. The benchmark trims with litellm's
    tokenizer table, which has no entry for the models we run and raises.
  * A numeric signature is computed for EVERY output, including figures, which
    are reduced to a small grayscale array. Without it the "two attempts agree"
    verifier is undefined on the 69 figure tasks, it would then be defined on a
    different set of pairs than the other five verifiers, and E4 refuses to
    cross verifiers with strata on mismatched pair sets.
  * Gold correctness never comes back through the agent path. The evaluator is
    a separate container invocation; the agent's program and the gold labels
    never exist in the same process.
"""
from __future__ import annotations

import hashlib
import json
import time
import os
import re
import shutil

import assay_verifiers as V
from assay_openrouter import OpenRouter

# ---------------------------------------------------------------- prompts (benchmark's)
SYSTEM_PROMPT = """You are an expert Python programming assistant that helps scientist users to write high-quality code to solve their tasks.
Given a user request, you are expected to write a complete program that accomplishes the requested task and save any outputs in the correct format.
Please wrap your program in a code block that specifies the script type, python. For example:
```python
print("Hello World!")
```"""
SELF_DEBUG_PROMPT = """The user may execute your code and report any exceptions and error messages.
Please address the reported issues and respond with a fixed, complete program."""
FORMAT_PROMPT = """Please keep your response concise and do not use a code block if it's not intended to be executed.
Please do not suggest a few line changes, incomplete program outline, or partial code that requires the user to modify.
Please do not use any interactive Python commands in your program, such as `!pip install numpy`, which will cause execution errors."""
REQUEST_PROMPT = "Here's the user request you need to work on:"
DATA_INFO_PROMPT = """You can access the dataset at `{dataset_path}`. Here is the directory structure of the dataset:
```
{dataset_folder_tree}
```
Here are some helpful previews for the dataset file(s):
{dataset_preview}"""

SIGNATURE_SCRIPT = r'''
import json, os, sys
import numpy as np
sig = {}
root = "/ws/pred_results"
for dirpath, _, names in os.walk(root):
    for n in sorted(names):
        full = os.path.join(dirpath, n); rel = os.path.relpath(full, "/ws")
        ext = os.path.splitext(n)[1].lower()
        try:
            if ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
                import matplotlib; matplotlib.use("Agg")
                import matplotlib.image as mpimg
                a = np.asarray(mpimg.imread(full), dtype=float)
                if a.ndim == 3: a = a.mean(axis=2)
                h, w = a.shape
                bh, bw = max(1, h // 32), max(1, w // 32)
                a = a[:bh * 32, :bw * 32].reshape(32, bh, 32, bw).mean(axis=(1, 3))
                sig[rel] = [round(float(x), 4) for x in a.ravel()]
            elif ext in (".csv", ".tsv"):
                import pandas as pd
                df = pd.read_csv(full, sep="\t" if ext == ".tsv" else ",")
                num = df.select_dtypes("number").to_numpy(dtype=float).ravel()
                sig[rel] = [round(float(x), 6) for x in num[:5000]]
            elif ext == ".npy":
                sig[rel] = [round(float(x), 6) for x in np.load(full).ravel()[:5000]]
            elif ext == ".json":
                sig[rel] = json.load(open(full))
            else:
                sig[rel] = {"sha256": __import__("hashlib").sha256(open(full,"rb").read()).hexdigest()}
        except Exception as e:
            sig[rel] = {"unreadable": str(e)[:200]}
json.dump(sig, open("/ws/_signatures.json", "w"))
print("SIGNATURES_OK", len(sig))
'''


def load_tasks(split: str = "verified", limit: int | None = None, task_ids=None,
               revision: str | None = None) -> tuple | list:
    """Tasks from the annotation sheet.

    `revision` pins the dataset to one commit. Without it the split is whatever
    the hub serves today, and a re-run months later is not the same experiment.
    Returns the list; the resolved revision is available via `resolved_revision`.
    """
    from datasets import load_dataset
    ds = load_dataset("osunlp/ScienceAgentBench", split=split, revision=revision)
    rows = []
    for ex in ds:
        tid = str(ex["instance_id"])
        if task_ids and tid not in set(map(str, task_ids)):
            continue
        rows.append({
            "task_id": tid, "domain": ex["domain"], "github_name": ex["github_name"],
            "task_inst": ex["task_inst"], "domain_knowledge": ex["domain_knowledge"],
            "dataset_folder_tree": ex["dataset_folder_tree"],
            "dataset_preview": ex["dataset_preview"],
            "output_fname": ex["output_fname"], "eval_script_name": ex["eval_script_name"],
            "gold_program_name": ex["gold_program_name"],
            "dataset_path": "benchmark/datasets/" + ex["dataset_folder_tree"].split("\n")[0][4:].rstrip("/"),
        })
    rows = rows[:limit] if limit else rows
    try:
        load_tasks.resolved_revision = ds.info.download_checksums and revision or revision
    except Exception:
        load_tasks.resolved_revision = revision
    return rows


def build_system_message(task: dict, use_self_debug: bool, use_knowledge: bool,
                         char_budget: int = 90000) -> tuple[str, bool]:
    msg = (SYSTEM_PROMPT + "\n\n" + (SELF_DEBUG_PROMPT + "\n\n" if use_self_debug else "")
           + FORMAT_PROMPT + "\n\n" + REQUEST_PROMPT + "\n" + task["task_inst"]
           + (("\n" + str(task["domain_knowledge"])) if use_knowledge else "") + "\n"
           + DATA_INFO_PROMPT.format(dataset_path=task["dataset_path"],
                                     dataset_folder_tree=task["dataset_folder_tree"],
                                     dataset_preview=task["dataset_preview"]))
    if len(msg) <= char_budget:
        return msg, False
    keep = char_budget - (len(msg) - len(task["dataset_preview"]))
    trimmed = dict(task, dataset_preview=task["dataset_preview"][:max(keep, 500)] + "\n...[preview truncated]")
    return build_system_message(trimmed, use_self_debug, use_knowledge, 10 ** 9)[0], True


def extract_program(text: str) -> str:
    m = re.search(r"```python(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else "ERROR"


def trim(text: str, n: int = 6000) -> str:
    return text if len(text) <= n else text[:n] + "\n...[truncated]"


class SABAgent:
    """One agent configuration: a backbone plus a scaffold."""

    def __init__(self, agent_cfg: dict, client: OpenRouter, sandbox, cfg: dict):
        self.id = agent_cfg["id"]
        self.model = agent_cfg["backbone"]
        self.scaffold = agent_cfg["scaffold"]
        self.temperature = float(agent_cfg["temperature"])
        self.family = agent_cfg["model_family"]
        self.client, self.sandbox, self.cfg = client, sandbox, cfg
        self.max_repairs = int(cfg.get("logging", {}).get("max_self_debug_rounds", 10))
        self.use_knowledge = bool(cfg.get("logging", {}).get("use_domain_knowledge", False))
        routing = cfg.get("routing", {}) or {}
        # A reasoning model left at its default spends the whole completion budget
        # on hidden thinking and returns an empty string, which this pipeline would
        # log as "wrote no program". Measured: 12x the cost, 17x the latency.
        self.reasoning = routing.get("solver_reasoning")
        self.max_tokens = int(routing.get("solver_max_tokens", 8000))
        # Ten repair rounds, each allowed a 900 s execution, is a 2.5 hour attempt.
        # Measured in the pilot: attempts reaching 80 minutes. The cap stops repairing
        # and keeps whatever the last round produced, which is a real result, not an
        # error; the number of rounds actually used is logged either way.
        self.max_attempt_seconds = int(cfg.get("logging", {}).get("max_attempt_seconds", 2400))

    def attempt(self, task: dict, seed: int, index: int, ws_root: str) -> V.Attempt:
        """One attempt: generate, run, repair if this scaffold repairs, describe.

        Returns the benchmark-free Attempt the verifiers see, with the run's
        bookkeeping attached as attributes for the log (cost, repair rounds,
        workspace path). Gold correctness is not computed here and never will be.
        """
        self_debug = self.scaffold == "self_debug"
        sys_msg, truncated = build_system_message(task, self_debug, self.use_knowledge)
        module = f"pred_{task['task_id']}"
        history, tokens, usd, rounds = [], 0, 0.0, 0

        r = self.client.chat(self.model, [{"role": "user", "content": sys_msg}],
                             temperature=self.temperature, max_tokens=self.max_tokens,
                             seed=seed, reasoning=self.reasoning,
                             purpose=f"{self.id}:solve:{task['task_id']}:{index}")
        tokens += (r["prompt_tokens"] or 0) + (r["completion_tokens"] or 0)
        usd += r["cost_usd"]
        program = extract_program(r["text"])
        history.append({"role": "assistant", "content": r["text"]})

        started = time.time()
        folder = os.path.basename(task.get("dataset_path", "").rstrip("/"))
        ws = self.sandbox.make_workspace(ws_root, program, module,
                                         dataset_folder=folder)
        run = self.sandbox.run_program(ws, module, timeout=self._left(started))

        hit_time_cap = False
        if self_debug:
            for rounds in range(1, self.max_repairs + 1):
                if self._done(ws, task, run):
                    rounds -= 1
                    break
                if time.time() - started > self.max_attempt_seconds:
                    hit_time_cap = True
                    rounds -= 1
                    break
                err = self._error_message(run)
                r = self.client.chat(
                    self.model,
                    [{"role": "user", "content": sys_msg}, history[-1],
                     {"role": "user", "content": err}],
                    temperature=self.temperature, max_tokens=self.max_tokens,
                    seed=seed + rounds, reasoning=self.reasoning,
                    purpose=f"{self.id}:repair{rounds}:{task['task_id']}:{index}")
                tokens += (r["prompt_tokens"] or 0) + (r["completion_tokens"] or 0)
                usd += r["cost_usd"]
                new_program = extract_program(r["text"])
                history += [{"role": "user", "content": err},
                            {"role": "assistant", "content": r["text"]}]
                if new_program == program:          # the benchmark's early stop
                    break
                program = new_program
                ws = self.sandbox.make_workspace(ws_root, program, module,
                                                 dataset_folder=folder)
                left = self._left(started)
                if left <= 30:
                    hit_time_cap = True
                    break
                run = self.sandbox.run_program(ws, module, timeout=left)

        sig = self._signatures(ws)
        produced = self.sandbox.outputs(ws)
        outputs = {k: sig.get(k, {"bytes": v["bytes"]}) for k, v in produced.items()}
        a = V.Attempt(
            agent=self.id, task=task["task_id"], index=index, program=program,
            executed=bool(run["exit_code"] == 0 and not run["timed_out"]),
            stderr=trim(run["stderr"], 4000), outputs=outputs,
            declared_schema={"filename": task["output_fname"], "instruction": task["task_inst"]},
            cost_tokens=tokens)
        a.run_meta = {"usd": round(usd, 6), "repair_rounds": rounds,
                      "hit_time_cap": hit_time_cap,
                      "empty_generation": program == "ERROR",
                      "finish_reason": r["finish_reason"],
                      "prompt_truncated": truncated, "run_seconds": run["seconds"],
                      "timed_out": run["timed_out"], "exit_code": run["exit_code"],
                      "wrote_declared_output": os.path.exists(os.path.join(ws, task["output_fname"])),
                      "workspace": ws, "model": self.model, "seed": seed}
        return a

    # ------------------------------------------------------------------ bits
    def _left(self, started: float) -> int:
        """Seconds this attempt may still spend executing. Checking the cap only
        between rounds makes it advisory; a round begun just under the limit can
        run a further 900 s. Shrinking the execution timeout makes it real."""
        return max(30, int(self.max_attempt_seconds - (time.time() - started)))

    def _done(self, ws: str, task: dict, run: dict) -> bool:
        return (run["exit_code"] == 0 and not run["timed_out"]
                and os.path.exists(os.path.join(ws, task["output_fname"])))

    def _error_message(self, run: dict) -> str:
        if run["timed_out"]:
            return ("The program fails to finish execution within the time limit. Please try "
                    "to reduce the execution time of your implementation.")
        if run["exit_code"] == 90:
            return ("There is a problem extracting packages used in the program. Please use "
                    "packages that are easier to identify and install via pip.")
        if run["exit_code"] == 91:
            return ("There is a problem resolving the requirements of packages used in the "
                    "program. Please use packages that do not have conflicts.")
        if run["exit_code"] == 0:
            return ("The program does not save its output correctly. Please check if the "
                    "functions are executed and the output path is correct.")
        return trim(run["stderr"], 4000) or "The program failed with no error output."

    def _signatures(self, ws: str) -> dict:
        r = self.sandbox.run_command(ws, "python - <<'EOF'\n" + SIGNATURE_SCRIPT + "\nEOF", timeout=300)
        path = os.path.join(ws, "_signatures.json")
        if r["exit_code"] != 0 or not os.path.exists(path):
            return {}
        try:
            return json.load(open(path))
        except Exception:
            return {}


# --------------------------------------------------------------------------
# Evaluator: the benchmark's own criterion, in its own scripts
# --------------------------------------------------------------------------
EVAL_RUNNER = r'''
import importlib.util, json, sys, traceback
spec = importlib.util.spec_from_file_location("assay_eval_mod", "/ws/benchmark/eval_programs/%(script)s")
mod = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(mod)
    success, log = mod.eval()
    out = {"success": int(success), "log": str(log)[:6000], "error": None}
except Exception:
    out = {"success": None, "log": "", "error": traceback.format_exc()[-3000:]}
json.dump(out, open("/ws/_eval_result.json", "w"))
print("EVAL_DONE", out["success"])
'''


def is_figure_task(benchmark_dir: str, eval_script_name: str) -> bool:
    """Does the benchmark grade this task by asking a model to compare figures?
    69 of the 110 scripts do; the other 41 are deterministic checks."""
    path = os.path.join(benchmark_dir, "eval_programs", eval_script_name)
    try:
        return "gpt4_visual_judge" in open(path).read()
    except OSError:
        return False


def evaluate(task: dict, ws: str, sandbox, *, grader_model: str, grader_provider: str,
             api_key: str, base_url: str, samples: int = 3, run_meta: dict | None = None,
             grader_log: str | None = None, timeout: int = 1800,
             attempt_key: str = "") -> dict:
    """Gold correctness for one attempt, from the benchmark's own eval script.

    The script is run unmodified. For figure tasks it imports `gpt4_visual_judge`,
    so a drop-in module of ours is placed on the path: same prompt, same
    temperature, same three-sample average, different transport. Which model
    grades is an environment variable, so the identical call can be replayed
    under a second grader for the agreement check.

    This runs in a SEPARATE container invocation from the agent's program. The
    agent never sees a gold label, and nothing here returns to the agent.
    """
    # The benchmark scores every one of these as INCORRECT, not as undefined
    # (run_eval.compute_scores). Treating them as undefined would quietly drop the
    # hardest attempts -- exactly the ones the paper is about -- and inflate p.
    if run_meta is not None:
        if run_meta.get("timed_out"):
            return {"correct": False, "failure_mode": "timeout", "grader_model": grader_model}
        if run_meta.get("exit_code") not in (0, None):
            return {"correct": False, "failure_mode": "program_crashed",
                    "grader_model": grader_model}
        if not run_meta.get("wrote_declared_output"):
            return {"correct": False, "failure_mode": "no_output_file",
                    "grader_model": grader_model}

    shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assay_sab_grader.py"),
                    os.path.join(ws, "gpt4_visual_judge.py"))
    log_in_ws = "/ws/_grader_calls.jsonl"
    env = {"OPENAI_API_KEY": api_key, "OPENAI_BASE_URL": base_url,
           "ASSAY_GRADER_MODEL": grader_model, "ASSAY_GRADER_PROVIDER": grader_provider,
           "ASSAY_GRADER_LOG": log_in_ws, "ASSAY_GRADER_SAMPLES": str(samples),
           "ASSAY_GRADER_REASONING": "off", "ASSAY_PIP_INSTALL": "0",
           "ASSAY_ATTEMPT_KEY": attempt_key}
    script = "python - <<'ASSAYEOF'\n" + (EVAL_RUNNER % {"script": task["eval_script_name"]}) + "\nASSAYEOF"
    r = sandbox.run_command(ws, script, timeout=timeout, env=env)

    path = os.path.join(ws, "_eval_result.json")
    if not os.path.exists(path):
        # Our runner never even wrote a result: infrastructure, not a wrong answer.
        return {"correct": None, "failure_mode": "evaluator_did_not_run",
                "error": f"{trim(r['stderr'], 1500)}",
                "grader_model": grader_model, "exit_code": r["exit_code"]}
    out = json.load(open(path))
    if out["error"] and "ASSAY_GRADER_UNAVAILABLE" in out["error"]:
        # The grader could not be reached. Refuse to call the attempt wrong on the
        # strength of our own outage; the caller retries.
        return {"correct": None, "failure_mode": "grader_unavailable",
                "error": out["error"][-500:], "grader_model": grader_model}
    calls = []
    cpath = os.path.join(ws, "_grader_calls.jsonl")
    if os.path.exists(cpath):
        calls = [json.loads(l) for l in open(cpath) if l.strip()]
        if grader_log:
            with open(grader_log, "a") as fh:
                for c in calls:
                    fh.write(json.dumps({"task": task["task_id"], **c}) + "\n")
        os.remove(cpath)
    return {"correct": False if out["success"] is None else bool(out["success"]),
            "failure_mode": "eval_script_raised" if out["success"] is None else None,
            "grader_usd": round(sum(float(c.get("usd") or 0) for c in calls), 6),
            "log": out["log"], "error": out["error"], "grader_model": grader_model,
            "grader_scores": [c.get("score") for c in calls], "exit_code": r["exit_code"]}


# --------------------------------------------------------------------------
# Judges (v4 same family, v5 cross family)
# --------------------------------------------------------------------------
def render_output_for_judge(attempt: V.Attempt, max_chars: int = 4000) -> str:
    """What the judge is told the program produced.

    Text only, and identical in form for both judges. A figure is named and
    measured, never attached: one of our backbones cannot read images, so
    attaching them would make the two judges differ in perception rather than
    in family, which is exactly the comparison E6 exists to make.
    """
    if not attempt.outputs:
        return "The program produced no output files."
    parts = []
    for name, info in sorted(attempt.outputs.items()):
        if isinstance(info, list):
            head = ", ".join(str(x) for x in info[:40])
            parts.append(f"{name}: {len(info)} numeric values [{head}{', ...' if len(info) > 40 else ''}]")
        elif isinstance(info, dict) and "bytes" in info:
            parts.append(f"{name}: file of {info['bytes']} bytes")
        else:
            parts.append(f"{name}: {json.dumps(info)[:600]}")
    text = "\n".join(parts)
    if attempt.executed is False:
        text += "\nThe program did not run to completion."
    return text[:max_chars]


def judge_attempt(client, model: str, prompt_template: str, attempt: V.Attempt,
                  task: dict, reasoning, threshold: int, purpose: str) -> dict:
    prompt = prompt_template.format(
        instruction=task["task_inst"],
        program=attempt.program[:12000],
        output=render_output_for_judge(attempt))
    # 16 tokens is enough for a bare number and not enough for a model that
    # opens with a sentence: one judge began "Looking at the output, it
    # references a column ..." and was cut off before it ever reached a score.
    # That is our cap truncating an answer, not the judge declining to give one,
    # so the retry gives it room. The PROMPT never changes -- it is hashed and
    # fixed before data collection -- only how much room the reply has.
    usd = tokens = 0.0
    score = None
    for cap in (16, 96):
        r = client.chat(model, [{"role": "user", "content": prompt}],
                        temperature=0.0, max_tokens=cap, reasoning=reasoning,
                        purpose=purpose if cap == 16 else f"{purpose}:roomier")
        usd += r["cost_usd"]
        tokens += (r["prompt_tokens"] or 0) + (r["completion_tokens"] or 0)
        score = _read_score(r["text"])
        if score is not None:
            break
        last_text = r["text"]
    if score is None:
        # Still no number. Do NOT default it: a silent default is a systematic
        # shift in alpha that nothing downstream can detect. Leave the bit
        # undefined instead -- the analysis drops undefined verifier bits from
        # that verifier and counts them, which is the honest handling and, unlike
        # raising, does not cost the other nine attempts in the pair.
        return {"score": None, "accept": None, "usd": usd, "tokens": int(tokens),
                "undefined_reason": f"no score in judge reply: {str(last_text)[:120]!r}"}
    return {"score": score, "accept": score >= threshold, "usd": usd,
            "tokens": int(tokens)}


_SCORE_LABEL = re.compile(r"(?:score|rating)\s*[:=]?\s*(\d{1,3})", re.I)


def _read_score(text: str | None):
    """The 0-100 score out of a judge reply, or None.

    A bare number is the asked-for shape. When the model wraps it in a sentence,
    a leading \d+ can easily be part of the prose ("column 2"), so a labelled
    score wins, and otherwise the LAST number is taken -- a reply that reasons
    and then concludes puts its verdict at the end.
    """
    t = (text or "").strip()
    if not t:
        return None
    if re.fullmatch(r"\d{1,3}(?:\.\d+)?", t):
        return max(0, min(100, int(float(t))))
    m = _SCORE_LABEL.search(t)
    if m:
        return max(0, min(100, int(m.group(1))))
    nums = re.findall(r"(?<![\w.])(\d{1,3})(?![\w.])", t)
    if nums:
        return max(0, min(100, int(nums[-1])))
    return None


def load_judge_prompt(path: str) -> str:
    """The prompt file carries an explanatory header in comment lines; the
    prompt itself is everything after them."""
    lines = [l for l in open(path).read().splitlines() if not l.startswith("#")]
    return "\n".join(lines).strip()
