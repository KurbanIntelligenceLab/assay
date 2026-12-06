"""E11 -- re-judge E1's saved artifacts with the outputs as they are (E11_PLAN.md).

No agent is re-run. E1's two judge models, prompt file, threshold, temperature,
reasoning setting and provider pins; the reply cap is 16, then 96, then 400
tokens (E10 deviation 1). What changes is the `{output}` part of the prompt:
the files themselves instead of E1's lossy summary.

Conditions
  F        both judges get identical input; images are named, not shown
  FI       Sonnet only, on attempts with a saved image: the images are attached
  F_retest F again for 300 attempts (seed 11), both models: the noise floor

  python3 code/assay_rejudge_full.py --config configs/production/default.yaml --render-only   # free
  python3 code/assay_rejudge_full.py --config configs/production/default.yaml --pilot
  python3 code/assay_rejudge_full.py --config configs/production/default.yaml --run

Append-only and resumable: a job already recorded is not called again.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import hashlib
import io
import json
import os
import sys
import threading
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from assay_sab_adapter import _read_score, load_judge_prompt  # noqa: E402

FILE_FULL = 8000        # a text file up to this many characters is shown whole
HEAD, TAIL = 5000, 1500  # longer ones: first and last characters
TOTAL_CAP = 16000       # all files of one attempt together
ERR_TAIL = 1500
MAX_IMAGES = 5
IMG_SIDE = 1568
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".gif", ".webp")
TEXT_EXT = (".csv", ".tsv", ".txt", ".json", ".geojson", ".md", ".log", ".xyz", ".dat", "")
PICKLE_EXT = (".pkl", ".pickle", ".joblib")
BINARY_EXT = (".pdf", ".nc", ".h5", ".hdf5", ".pt", ".pth", ".zip", ".gz", ".npz", ".xlsx", ".parquet")


def clean_stderr(s: str | None) -> str:
    """The program's error output without our container's own noise."""
    lines = [l for l in (s or "").splitlines()
             if not l.startswith("INFO:") and not l.startswith("ASSAY_REQS")]
    t = "\n".join(lines).strip()
    return t[-ERR_TAIL:]


def _cap(t: str) -> str:
    if len(t) <= FILE_FULL:
        return t
    n_lines = t.count("\n") + 1
    return (t[:HEAD] + f"\n[... {len(t)} characters, {n_lines} lines in total; "
            f"the middle is omitted ...]\n" + t[-TAIL:])


def _array_text(a: np.ndarray) -> str:
    head = f"array, shape {tuple(a.shape)}, dtype {a.dtype}\n"
    with np.printoptions(threshold=5000 if a.size <= 5000 else 200, edgeitems=25,
                         linewidth=120):
        return head + _cap(np.array2string(a))


def _image(path: str):
    """(width, height, png bytes resized so the long side is at most IMG_SIDE)."""
    from PIL import Image
    im = Image.open(path)
    w, h = im.size
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    s = min(1.0, IMG_SIDE / max(w, h))
    if s < 1.0:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return w, h, buf.getvalue()


def render_file(path: str, name: str, cond: str, next_image: int):
    """(text, png bytes or None) for one output file."""
    ext = os.path.splitext(name)[1].lower()
    size = os.path.getsize(path)
    if ext in IMAGE_EXT:
        try:
            w, h, png = _image(path)
        except Exception:  # noqa: BLE001
            return f"image file, {size} bytes, could not be decoded", None
        if cond == "FI" and next_image <= MAX_IMAGES:
            return f"image file, {w}x{h} pixels, attached below as image {next_image}", png
        return f"image file, {w}x{h} pixels, not shown", None
    if ext in PICKLE_EXT:
        # never unpickle agent output: loading a pickle runs code
        return f"binary pickle, {size} bytes (not opened)", None
    if ext == ".npy":
        try:
            return _array_text(np.load(path, allow_pickle=False)), None
        except Exception as e:  # noqa: BLE001
            return f"binary .npy file, {size} bytes, could not be read ({str(e)[:80]})", None
    if ext in (".tif", ".tiff"):
        try:
            from PIL import Image
            return _array_text(np.array(Image.open(path))).replace("array,", "raster,", 1), None
        except Exception:  # noqa: BLE001
            return f"binary {ext} file, {size} bytes, could not be read", None
    if ext in BINARY_EXT:
        return f"binary {ext} file, {size} bytes", None
    raw = open(path, "rb").read()
    if ext in TEXT_EXT or b"\0" not in raw[:2048]:
        if b"\0" in raw[:2048]:
            return f"binary {ext or 'extensionless'} file, {size} bytes", None
        return _cap(raw.decode("utf-8", errors="replace")), None
    return f"binary {ext} file, {size} bytes", None


def render_attempt(adir: str, att: dict, cond: str):
    """(text, [png bytes], complete). complete is False if E1 did not preserve
    some output file the program wrote."""
    meta = att.get("meta") or {}
    ran = att.get("executed") is not False and not meta.get("timed_out")
    parts = ["Run: " + ("the program completed." if ran else "the program did not complete"
                        + (" (time limit reached)." if meta.get("timed_out") else "."))]
    err = clean_stderr(att.get("stderr"))
    if err:
        parts.append("Error output (last lines):\n" + err)
    outputs = sorted(att.get("outputs") or {})
    if not outputs:
        parts.append("The program produced no output files.")
        return "\n\n".join(parts), [], True
    images, files, complete, used = [], [], True, 0
    for name in outputs:
        saved = os.path.join(adir, os.path.basename(name))
        if not os.path.isfile(saved):
            complete = False
            body = "file written by the program; its content was not preserved"
        else:
            body, png = render_file(saved, name, cond, len(images) + 1)
            if png is not None:
                images.append(png)
        if used + len(body) > TOTAL_CAP:
            body = body[:max(0, TOTAL_CAP - used)] + "\n[... output cap reached ...]"
        used += len(body)
        files.append(f"[{name}]\n{body}")
    parts.append("Files the program wrote:\n\n" + "\n\n".join(files))
    return "\n\n".join(parts), images, complete


def judge(client, model, template, instruction, program, output_text, images, reasoning,
          threshold, purpose) -> dict:
    """E1's judge call with the output text given and images appended; an
    unreadable reply after the third step stays undefined, as in E1."""
    prompt = template.format(instruction=instruction, program=program[:12000], output=output_text)
    content = [{"type": "text", "text": prompt}] + [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(p).decode()}}
        for p in images]
    msg = [{"role": "user", "content": content if images else prompt}]
    usd = tokens = 0.0
    score, last, provider, ptoks = None, "", None, None
    for cap in (16, 96, 400):
        r = client.chat(model, msg, temperature=0.0, max_tokens=cap, reasoning=reasoning,
                        purpose=purpose if cap == 16 else f"{purpose}:roomier{cap}")
        usd += r["cost_usd"]
        tokens += (r["prompt_tokens"] or 0) + (r["completion_tokens"] or 0)
        provider, ptoks = r.get("provider"), r.get("prompt_tokens")
        score = _read_score(r["text"])
        if score is not None:
            break
        last = r["text"]
    out = {"score": score, "accept": (score >= threshold) if score is not None else None,
           "usd": usd, "tokens": int(tokens), "prompt_tokens": ptoks, "provider": provider}
    if score is None:
        out["undefined_reason"] = f"no score in judge reply: {str(last)[:120]!r}"
    return out


# --------------------------------------------------------------------- jobs
def build_jobs(rows, e11, adir, which: str) -> list[tuple]:
    models = list(e11["judges"])
    sonnet = e11["image_judge"]
    keys = sorted({f"{r['agent']}|{r['task']}|{r['attempt']}" for r in rows},
                  key=lambda k: (k.split("|")[0], int(k.split("|")[1]), int(k.split("|")[2])))
    fig = {f"{r['agent']}|{r['task']}|{r['attempt']}": r["figure_task"] for r in rows}

    def has_image(k):
        att = json.load(open(os.path.join(adir(k), "attempt.json")))
        return any(os.path.splitext(o)[1].lower() in IMAGE_EXT
                   and os.path.isfile(os.path.join(adir(k), os.path.basename(o)))
                   for o in (att.get("outputs") or {}))
    with_img = {k for k in keys if has_image(k)}
    if which == "pilot":
        rng = np.random.default_rng(e11["retest_seed"] + 1)
        groups = {"fig_img": [k for k in keys if k in with_img],
                  "fig_noimg": [k for k in keys if fig[k] and k not in with_img],
                  "nonfig": [k for k in keys if not fig[k]]}
        pick = []
        for g, n in (("fig_img", 10), ("fig_noimg", 3), ("nonfig", 7)):
            pick += [groups[g][i] for i in rng.choice(len(groups[g]), n, replace=False)]
        return ([(k, "F", m) for k in pick for m in models]
                + [(k, "FI", sonnet) for k in pick if k in with_img])
    rng = np.random.default_rng(e11["retest_seed"])
    retest = [keys[i] for i in sorted(rng.choice(len(keys), e11["retest_n"], replace=False))]
    # interleave models so both providers work at once
    jobs = [(k, "F", m) for k in keys for m in models]
    jobs += [(k, "FI", sonnet) for k in keys if k in with_img]
    jobs += [(k, "F_retest", m) for k in retest for m in models]
    return jobs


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
    e11 = cfg["analysis"]["e11"]
    rows = [json.loads(l) for l in open(cfg["logging"]["out"])]
    adir = lambda k: os.path.join(e11["artifacts"], "{}__{}__{:02d}".format(
        *k.split("|")[:2], int(k.split("|")[2])))

    which = "pilot" if args.pilot else "full"
    jobs = build_jobs(rows, e11, adir, which)
    tmpl = load_judge_prompt(os.path.join("configs", os.path.basename(cfg["verifiers"]["judge_prompt_file"])))

    # every rendering is written once, with its hash: the record of what was shown
    render_path = os.path.join(cfg["outputs"]["results_dir"], "e11_renders.jsonl")
    renders = {}
    if os.path.exists(render_path):
        for l in open(render_path):
            d = json.loads(l); renders[(d["key"], d["cond"])] = d
    cond_of = lambda c: "FI" if c == "FI" else "F"
    need = sorted({(k, cond_of(c)) for k, c, _ in jobs} - set(renders))
    with open(render_path, "a") as fh:
        for k, c in need:
            att = json.load(open(os.path.join(adir(k), "attempt.json")))
            text, imgs, complete = render_attempt(adir(k), att, c)
            d = {"key": k, "cond": c, "text": text, "n_images": len(imgs), "complete": complete,
                 "sha256": hashlib.sha256((text + "".join(hashlib.sha256(p).hexdigest() for p in imgs)).encode()).hexdigest()}
            renders[(k, c)] = d
            fh.write(json.dumps(d) + "\n")

    price_in = {m: p for m, p in e11["price_in_per_mtok"].items()}

    def estimate(js):
        tot = 0.0
        for k, c, m in js:
            d = renders[(k, cond_of(c))]
            prog = min(12000, os.path.getsize(os.path.join(adir(k), "program.py")))
            toks = (len(tmpl) + len(d["text"]) + prog + 600) / 4 + d["n_images"] * 1600
            tot += toks * price_in[m] / 1e6
        return tot
    est = estimate(jobs)
    inc = sum(1 for d in renders.values() if not d["complete"])
    print(f"[e11] {which}: {len(jobs)} jobs, {len(renders)} renders ({inc} incomplete), "
          f"images attached in {sum(1 for d in renders.values() if d['n_images'])} FI renders; "
          f"estimated spend ${est:.2f}")
    if args.render_only:
        return

    out_path = e11["out"] if which == "full" else e11["out"].replace(".jsonl", "_pilot.jsonl")
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path):
            d = json.loads(l); done.add((d["key"], d["cond"], d["model"]))
    todo = [j for j in jobs if j not in done]
    est_todo = estimate(todo)

    from assay_openrouter import OpenRouter
    client = OpenRouter(cfg["routing"])
    client.require_pins_for(list(e11["judges"]))
    left = client.key_limit_remaining()
    print(f"[e11] key has ${left:.2f}; spend cap ${e11['spend_cap_usd']}, key floor ${e11['key_floor_usd']}")
    # the guard counts only what is still to be called (a resumed run is small)
    if left is not None and left - 1.5 * est_todo < e11["key_floor_usd"]:
        raise SystemExit("1.5 x the estimate would take the key below its floor; stopping before any call")
    print(f"[e11] {len(todo)} to call ({len(done)} recorded, estimated ${est_todo:.2f}) -> {out_path}",
          flush=True)

    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    manifest = {"written_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "which": which,
                "plan_sha256": sha("E11_PLAN.md"), "code_sha256": sha(os.path.abspath(__file__)),
                "config_sha256": sha(cfg_path),
                "prompt_sha256": sha(os.path.join("configs", os.path.basename(cfg["verifiers"]["judge_prompt_file"]))),
                "judges": e11["judges"], "pins": {m: cfg["routing"]["pin"][m] for m in e11["judges"]},
                "n_jobs": len(jobs), "estimated_usd": est, "key_before": left}
    man_path = out_path.replace(".jsonl", "_manifest.json")
    json.dump(manifest, open(man_path, "w"), indent=1)

    lock = threading.Lock()
    spent, n_done, stop, fails = [0.0], [0], [None], Counter()
    thr = cfg["verifiers"]["judge_accept_threshold"]
    reasoning = cfg["routing"].get("judge_reasoning")

    def work(job):
        k, c, m = job
        if stop[0]:
            return
        att = json.load(open(os.path.join(adir(k), "attempt.json")))
        program = open(os.path.join(adir(k), "program.py"), errors="replace").read()
        text, imgs, complete = render_attempt(adir(k), att, cond_of(c))
        assert hashlib.sha256((text + "".join(hashlib.sha256(p).hexdigest() for p in imgs)).encode()).hexdigest() \
            == renders[(k, cond_of(c))]["sha256"], f"render drifted for {k} {c}"
        try:
            res = judge(client, m, tmpl, att["declared"]["instruction"], program, text, imgs,
                        reasoning, thr, f"e11:{c}:{k}")
        except Exception as e:  # noqa: BLE001 -- not recorded; the next run retries it
            with lock:
                fails[f"{type(e).__name__}: {str(e)[:80]}"] += 1
            return
        rec = {"key": k, "cond": c, "model": m, **res, "n_images": len(imgs),
               "render_sha256": renders[(k, cond_of(c))]["sha256"], "render_complete": complete,
               "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with lock:
            with open(out_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            spent[0] += res["usd"]; n_done[0] += 1
            if spent[0] > e11["spend_cap_usd"]:
                stop[0] = f"spend cap reached (${spent[0]:.2f})"
            if n_done[0] % 250 == 0:
                print(f"[e11] {n_done[0]}/{len(todo)} done, ${spent[0]:.2f}", flush=True)
            if n_done[0] % 1000 == 0:
                lft = client.key_limit_remaining()
                if lft is not None and lft < e11["key_floor_usd"]:
                    stop[0] = f"key below floor (${lft:.2f})"

    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(work, todo))
    manifest.update({"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "calls_recorded": n_done[0],
                     "spent_usd": spent[0], "failures": dict(fails), "stopped": stop[0],
                     "key_after": client.key_limit_remaining(),
                     "providers": {f"{a}|{b}": n for (a, b), n in
                                   Counter((c.get("model"), c.get("provider")) for c in client.calls).items()}})
    json.dump(manifest, open(man_path, "w"), indent=1)
    print(f"[e11] done: {n_done[0]} calls, ${spent[0]:.2f}, failures {dict(fails)}, stopped: {stop[0]}")


if __name__ == "__main__":
    main()
