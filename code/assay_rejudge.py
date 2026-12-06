"""E10 -- re-judge E1's saved artifacts (E10_PLAN.md). No agent is re-run.

A job is (attempt, rendering, judge model). R1 is E1's own rendering, rebuilt
from each attempt's stored output signature; R2 renders the saved output files
more fully, the same for every judge and still as text. The judge prompt file,
threshold, temperature, reasoning setting and two-step reply cap are E1's.

  python3 code/assay_rejudge.py --config configs/production/default.yaml --render-only   # free
  python3 code/assay_rejudge.py --config configs/production/default.yaml --pilot
  python3 code/assay_rejudge.py --config configs/production/default.yaml --run

The output file is append-only and the run resumes: a job already in it is not
called again. A judge reply with no readable score is recorded as undefined,
exactly as in E1, and is not retried.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import io
import json
import os
import sys
import threading
import time
import types
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assay_sab_adapter import _read_score, load_judge_prompt, render_output_for_judge  # noqa: E402

R2_CAP = 7000          # characters for the whole rendering (R1's cap is 4000)
FILE_CAP = 2500        # characters per file
ROWS = 12              # table rows shown
MAX_COLS = 15


def _fmt(x) -> str:
    """Six significant digits, not six decimals: E1's rounding turned volt-scale
    EEG into 0 and 1e-06 steps."""
    if isinstance(x, (float, np.floating)):
        return "nan" if x != x else f"{float(x):.6g}"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    s = str(x)
    return s if len(s) <= 40 else s[:37] + "..."


def _load_attempt(adir: str) -> dict:
    j = json.load(open(os.path.join(adir, "attempt.json")))
    j["program"] = open(os.path.join(adir, "program.py"), errors="replace").read()
    j["instruction"] = j["declared"]["instruction"]
    return j


def render_r1(att: dict) -> str:
    """E1's rendering, from the stored signature -- the text the E1 judges read."""
    return render_output_for_judge(types.SimpleNamespace(outputs=att.get("outputs") or {},
                                                         executed=att.get("executed")))


# --------------------------------------------------------------------- R2
def _table(path: str) -> str:
    import pandas as pd
    raw = open(path, "rb").read()
    head = raw[:8192].decode("utf-8", errors="replace")
    try:
        sep = csv.Sniffer().sniff(head, delimiters=",;\t|").delimiter
    except csv.Error:
        sep = "\t" if path.lower().endswith(".tsv") else ","
    try:
        df = pd.read_csv(io.BytesIO(raw), sep=sep)
    except Exception as e:  # noqa: BLE001 -- say what could not be read, never guess
        return f"table that could not be parsed ({str(e)[:120]}); first characters:\n{head[:600]}"
    name = {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}.get(sep, repr(sep))
    cols = list(df.columns)
    shown = cols[:MAX_COLS]
    kinds = ["number" if pd.api.types.is_numeric_dtype(df[c]) else "text" for c in shown]
    out = [f"table, {len(df)} rows x {len(cols)} columns, {name}-separated",
           "columns: " + ", ".join(f"{c} ({k})" for c, k in zip(shown, kinds))
           + (f", ... (+{len(cols) - MAX_COLS} more)" if len(cols) > MAX_COLS else "")]
    out.append("first rows:")
    out.append(",".join(str(c) for c in shown))
    for _, row in df[shown].head(ROWS).iterrows():
        out.append(",".join(_fmt(v) for v in row.tolist()))
    if len(df) > ROWS:
        out.append(f"... ({len(df) - ROWS} more rows)")
    out.append("per column:")
    for c, k in zip(shown, kinds):
        s = df[c].dropna()
        if not len(s):
            out.append(f"  {c}: all empty"); continue
        if k == "number":
            line = f"  {c}: min {_fmt(s.min())}, max {_fmt(s.max())}, mean {_fmt(s.mean())}"
            if s.nunique() <= 12:
                line += "; values " + ", ".join(f"{_fmt(v)} ({n})" for v, n in s.value_counts().items())
        else:
            vc = s.astype(str).value_counts()
            line = f"  {c}: {len(vc)} distinct"
            if len(vc) <= 20:
                line += "; " + ", ".join(f"{_fmt(v)} ({n})" for v, n in vc.items())
        out.append(line)
    return "\n".join(out)


def _array(a: np.ndarray, what: str) -> str:
    out = [f"{what}, shape {tuple(a.shape)}, dtype {a.dtype}"]
    if a.size and np.issubdtype(a.dtype, np.number):
        f = a.astype(float).ravel()
        fin = f[np.isfinite(f)]
        if len(fin) < len(f):
            out.append(f"non-finite values: {len(f) - len(fin)}")
        if len(fin):
            out.append(f"min {_fmt(fin.min())}, max {_fmt(fin.max())}, mean {_fmt(fin.mean())}, "
                       f"std {_fmt(fin.std())}")
            u, n = np.unique(fin, return_counts=True)
            if len(u) <= 30:
                out.append("distinct values: " + ", ".join(f"{_fmt(x)} ({c})" for x, c in zip(u, n)))
            else:
                out.append(f"{len(u)} distinct values")
        out.append("first values: " + ", ".join(_fmt(x) for x in f[:40]))
    elif a.size:
        out.append("first values: " + ", ".join(_fmt(x) for x in a.ravel()[:40]))
    return "\n".join(out)


def _raster(path: str) -> str:
    from PIL import Image
    try:
        im = Image.open(path)
        a = np.array(im)
    except Exception as e:  # noqa: BLE001
        return f"raster file of {os.path.getsize(path)} bytes that could not be read ({str(e)[:80]})"
    return _array(a, "raster")


def _text(path: str) -> str:
    raw = open(path, "rb").read()
    if b"\0" in raw[:1024]:
        return f"binary file of {len(raw)} bytes"
    t = raw.decode("utf-8", errors="replace")
    return f"text, {len(t)} characters:\n{t[:FILE_CAP]}" + ("\n... (truncated)" if len(t) > FILE_CAP else "")


def _one_file(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    size = os.path.getsize(path)
    if ext in (".csv", ".tsv"):
        return _table(path)
    if ext == ".json":
        try:
            s = json.dumps(json.load(open(path)))
        except Exception:  # noqa: BLE001
            return _text(path)
        return f"JSON: {s[:FILE_CAP]}" + (" ... (truncated)" if len(s) > FILE_CAP else "")
    if ext == ".npy":
        try:
            return _array(np.load(path, allow_pickle=False), "array")
        except Exception as e:  # noqa: BLE001
            return f"array file of {size} bytes that could not be read ({str(e)[:80]})"
    if ext in (".tif", ".tiff"):
        return _raster(path)
    if ext in (".png", ".jpg", ".jpeg", ".gif", ".svg", ".pdf"):
        try:
            from PIL import Image
            w, h = Image.open(path).size
            return f"image, {w}x{h} pixels (images are not shown)"
        except Exception:  # noqa: BLE001
            return f"image file of {size} bytes (images are not shown)"
    if ext in (".pkl", ".pickle", ".joblib"):
        # never unpickle agent output: loading a pickle runs code
        return f"pickle file of {size} bytes (not opened)"
    return _text(path)


def render_r2(adir: str, att: dict) -> tuple[str, bool]:
    """(text, complete). complete is False when some output file was not saved
    by E1 and its R1 line stands in for it."""
    outputs = att.get("outputs") or {}
    if not outputs:
        text = "The program produced no output files."
        if att.get("executed") is False:
            text += "\nThe program did not run to completion."
        return text, True
    parts, complete = ["Files the program wrote, rendered as text (images are not shown):"], True
    for i, name in enumerate(sorted(outputs), 1):
        saved = os.path.join(adir, os.path.basename(name))
        if os.path.isfile(saved):
            try:
                body = _one_file(saved)
            except Exception as e:  # noqa: BLE001
                body = f"file that could not be rendered ({str(e)[:80]})"
        else:
            complete = False
            body = render_r1({"outputs": {name: outputs[name]}, "executed": True}).split(": ", 1)[-1]
        parts.append(f"[{i}] {name}: {body[:FILE_CAP + 400]}")
    text = "\n\n".join(parts)
    if att.get("executed") is False:
        text += "\nThe program did not run to completion."
    return text[:R2_CAP], complete


# ------------------------------------------------------------------ judging
def judge_text(client, model, template, instruction, program, output_text, reasoning,
               threshold, purpose) -> dict:
    """assay_sab_adapter.judge_attempt with the output text given: the same prompt,
    16 then 96 reply tokens, then (E10 deviation 1) 400, and a reply that still
    has no score left undefined. The third step only runs when E1's two steps
    returned no score, so it cannot change any score E1's procedure would read."""
    prompt = template.format(instruction=instruction, program=program[:12000], output=output_text)
    usd = tokens = 0.0
    score, last_text, provider = None, "", None
    for cap in (16, 96, 400):
        r = client.chat(model, [{"role": "user", "content": prompt}], temperature=0.0,
                        max_tokens=cap, reasoning=reasoning,
                        purpose=purpose if cap == 16 else f"{purpose}:roomier{cap}")
        usd += r["cost_usd"]
        tokens += (r["prompt_tokens"] or 0) + (r["completion_tokens"] or 0)
        provider = r.get("provider")
        score = _read_score(r["text"])
        if score is not None:
            break
        last_text = r["text"]
    out = {"score": score, "accept": (score >= threshold) if score is not None else None,
           "usd": usd, "tokens": int(tokens), "provider": provider}
    if score is None:
        out["undefined_reason"] = f"no score in judge reply: {str(last_text)[:120]!r}"
    return out


# --------------------------------------------------------------------- jobs
def _view_class(key, views):
    from assay_pipeline import _judge_view_class
    return _judge_view_class(views[key])


def build_jobs(rows, cfg, which: str) -> list[tuple]:
    """(key, rendering, model) tuples, in a fixed order."""
    e10 = cfg["analysis"]["e10"]
    models = list(e10["judges"])
    e1_models = [m for m in models if m not in e10["new_judges"]]
    keys = sorted({f"{r['agent']}|{r['task']}|{r['attempt']}" for r in rows},
                  key=lambda k: (k.split("|")[0], int(k.split("|")[1]), int(k.split("|")[2])))
    nonfig = [k for k in keys if not _figure[k]]
    rng = np.random.default_rng(e10["retest_seed"])
    retest = sorted(rng.choice(len(keys), e10["retest_n"], replace=False))
    retest = [keys[i] for i in retest]
    if which == "pilot":
        views = json.load(open(os.path.join(cfg["outputs"]["results_dir"], "e9_judge_views.json")))["views"]
        by = {}
        for k in nonfig:
            by.setdefault(_view_class(k, views), []).append(k)
        prng = np.random.default_rng(e10["retest_seed"] + 1)
        pick, n = [], e10["pilot_n"]
        classes = sorted(by)
        while len(pick) < n and any(by.values()):
            for c in classes:
                if by[c] and len(pick) < n:
                    pick.append(by[c].pop(int(prng.integers(len(by[c])))))
        jobs = [(k, "R2", m) for k in pick for m in models]
        jobs += [(k, "R1", m) for k in pick for m in models]
        return jobs
    jobs = [(k, "R2", m) for m in models for k in nonfig]
    jobs += [(k, "R1", m) for m in e10["new_judges"] for k in keys]
    jobs += [(k, "R1", m) for m in e1_models for k in retest]
    return jobs


_figure: dict = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--render-only", action="store_true")
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    import yaml
    cfg_path = os.path.abspath(args.config)
    root = os.path.dirname(os.path.dirname(cfg_path))
    if os.path.basename(root) == "configs":  # config in configs/production/ (supplement layout)
        root = os.path.dirname(root)
    os.chdir(root)
    cfg = yaml.safe_load(open(cfg_path))
    e10 = cfg["analysis"]["e10"]
    rows = [json.loads(l) for l in open(cfg["logging"]["out"])]
    for r in rows:
        _figure[f"{r['agent']}|{r['task']}|{r['attempt']}"] = bool(r["figure_task"])
    adir = lambda k: os.path.join(e10["artifacts"], "{}__{}__{:02d}".format(*k.split("|")[:2], int(k.split("|")[2])))

    which = "pilot" if args.pilot else "full"
    jobs = build_jobs(rows, cfg, which)

    # renderings, computed once and hashed; the file is the record of what was shown
    render_path = os.path.join(cfg["outputs"]["results_dir"], "e10_renders.jsonl")
    renders = {}
    if os.path.exists(render_path):
        for l in open(render_path):
            d = json.loads(l); renders[(d["key"], d["rendering"])] = d
    need = sorted({(k, rend) for k, rend, _ in jobs} - set(renders))
    with open(render_path, "a") as fh:
        for k, rend in need:
            att = _load_attempt(adir(k))
            if rend == "R1":
                text, complete = render_r1(att), True
            else:
                text, complete = render_r2(adir(k), att)
            d = {"key": k, "rendering": rend, "text": text, "complete": complete,
                 "sha256": hashlib.sha256(text.encode()).hexdigest()}
            renders[(k, rend)] = d
            fh.write(json.dumps(d) + "\n")
    tmpl = load_judge_prompt(os.path.join("configs", os.path.basename(cfg["verifiers"]["judge_prompt_file"])))

    # cost estimate from characters (about 4 per token) and list prices per model
    price = {"deepseek/deepseek-v4-pro-0813": 0.58e-6, "deepseek/deepseek-v4-flash-0731": 0.18e-6,
             "anthropic/claude-sonnet-5": 2.0e-6, "anthropic/claude-haiku-4.5": 1.0e-6}
    est = 0.0
    for k, rend, m in jobs:
        att_chars = len(tmpl) + len(renders[(k, rend)]["text"]) + min(12000, os.path.getsize(os.path.join(adir(k), "program.py"))) + 600
        est += att_chars / 4 * price[m]
    print(f"[e10] {which}: {len(jobs)} jobs; renders {len(renders)}; "
          f"R2 incomplete {sum(1 for d in renders.values() if d['rendering'] == 'R2' and not d['complete'])}; "
          f"estimated spend ${est:.2f}")
    if args.render_only:
        return

    from assay_openrouter import OpenRouter
    client = OpenRouter(cfg["routing"])
    client.require_pins_for(list(e10["judges"]))
    left = client.key_limit_remaining()
    print(f"[e10] key has ${left:.2f}; spend cap ${e10['spend_cap_usd']}, key floor ${e10['key_floor_usd']}")
    if left is not None and left - est < e10["key_floor_usd"]:
        raise SystemExit("estimated spend would take the key below its floor; stopping before any call")

    out_path = e10["out"] if which == "full" else e10["out"].replace(".jsonl", "_pilot.jsonl")
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path):
            d = json.loads(l); done.add((d["key"], d["rendering"], d["model"]))
    todo = [j for j in jobs if j not in done]
    print(f"[e10] {len(todo)} to call ({len(done)} already recorded) -> {out_path}")

    manifest = {"written_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "which": which,
                "plan_sha256": hashlib.sha256(open("E10_PLAN.md", "rb").read()).hexdigest(),
                "prompt_sha256": hashlib.sha256(open(os.path.join("configs", os.path.basename(cfg["verifiers"]["judge_prompt_file"])), "rb").read()).hexdigest(),
                "code_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
                "config_sha256": hashlib.sha256(open(cfg_path, "rb").read()).hexdigest(),
                "judges": e10["judges"], "pins": {m: cfg["routing"]["pin"][m] for m in e10["judges"]},
                "n_jobs": len(jobs), "estimated_usd": est, "key_before": left}
    json.dump(manifest, open(out_path.replace(".jsonl", "_manifest.json"), "w"), indent=1)

    lock = threading.Lock()
    spent = [0.0]; stop = [None]; n_done = [0]; fails = Counter()
    fam = e10["judges"]; thr = cfg["verifiers"]["judge_accept_threshold"]
    reasoning = cfg["routing"].get("judge_reasoning")
    atts = {}

    def work(job):
        k, rend, m = job
        if stop[0]:
            return
        if k not in atts:
            atts[k] = _load_attempt(adir(k))
        att = atts[k]
        try:
            res = judge_text(client, m, tmpl, att["instruction"], att["program"],
                             renders[(k, rend)]["text"], reasoning, thr, f"e10:{rend}:{k}")
        except Exception as e:  # noqa: BLE001 -- recorded, retried on the next run
            with lock:
                fails[type(e).__name__] += 1
            return
        rec = {"key": k, "rendering": rend, "model": m, "family": fam[m], **res,
               "render_sha256": renders[(k, rend)]["sha256"],
               "render_complete": renders[(k, rend)]["complete"],
               "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with lock:
            with open(out_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            spent[0] += res["usd"]; n_done[0] += 1
            if spent[0] > e10["spend_cap_usd"]:
                stop[0] = f"spend cap reached (${spent[0]:.2f})"
            if n_done[0] % 250 == 0:
                print(f"[e10] {n_done[0]}/{len(todo)} done, ${spent[0]:.2f} spent", flush=True)
            if n_done[0] % 1000 == 0:
                lft = client.key_limit_remaining()
                if lft is not None and lft < e10["key_floor_usd"]:
                    stop[0] = f"key below floor (${lft:.2f})"

    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, todo))
    left_after = client.key_limit_remaining()
    manifest.update({"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "calls_recorded": n_done[0],
                     "spent_usd": spent[0], "failures": dict(fails), "stopped": stop[0],
                     "key_after": left_after,
                     "providers": {f"{m}|{p}": n for (m, p), n in
                                   Counter((c.get("model"), c.get("provider")) for c in client.calls).items()}})
    json.dump(manifest, open(out_path.replace(".jsonl", "_manifest.json"), "w"), indent=1)
    print(f"[e10] done: {n_done[0]} calls, ${spent[0]:.2f}, failures {dict(fails)}, stopped: {stop[0]}; "
          f"key ${left_after}")


if __name__ == "__main__":
    main()
