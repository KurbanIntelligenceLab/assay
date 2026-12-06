"""E11 -- build a log in which the judge verdicts are E11's, for re-analysis.

Everything in the E1 log is kept (agents, attempts, correctness, v1, v2, costs of
the solver and the graders) except the two LLM judges: v4 and v5 take their
E11 verdicts and scores, v6 = v2 OR v5 is recomputed exactly as E1 did
(`True if v2 else v5`), and the judges' cost fields take E11's. Every pipeline
stage then runs unchanged on the derived log, into its own results directory.

  python3 code/assay_e11_derive.py --config configs/production/default.yaml --cond F
  python3 code/assay_e11_derive.py --config configs/production/default.yaml --cond FI

F   both models' F verdicts (identical input, images named not shown): primary
FI  Sonnet's FI verdict wherever it saw images, its F verdict elsewhere (the input
    was identical there); DeepSeek's F verdicts
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cond", choices=("F", "FI"), required=True)
    args = ap.parse_args()
    cfg_path = os.path.abspath(args.config)
    root = os.path.dirname(os.path.dirname(cfg_path))
    if os.path.basename(root) == "configs":  # config in configs/production/ (supplement layout)
        root = os.path.dirname(root)
    os.chdir(root)
    cfg = yaml.safe_load(open(cfg_path))
    e11 = cfg["analysis"]["e11"]
    img = e11["image_judge"]

    V = {}
    for l in open(e11["out"]):
        d = json.loads(l)
        if d["cond"] in ("F", "FI"):
            V[(d["key"], d["cond"], d["model"])] = d

    out_dir = os.path.join(root, f"results_e11{args.cond}")
    os.makedirs(out_dir, exist_ok=True)
    rows = [json.loads(l) for l in open(cfg["logging"]["out"])]
    missing = 0
    with open(os.path.join(out_dir, "attempts.jsonl"), "w") as fh:
        for r in rows:
            k = f"{r['agent']}|{r['task']}|{r['attempt']}"
            n = copy.deepcopy(r)
            for role, v in (("v4", "v4_judge_same_family"), ("v5", "v5_judge_cross_family")):
                m = r["judge_models"][role]
                rec = None
                if args.cond == "FI" and m == img:
                    rec = V.get((k, "FI", m))
                rec = rec or V.get((k, "F", m))
                if rec is None:
                    missing += 1
                n["verifiers"][v] = rec["accept"] if rec else None
                n["judge_scores"][role] = rec["score"] if rec else None
                n["cost"][f"{role}_usd"] = rec["usd"] if rec else 0.0
                n["cost"][f"{role}_tokens"] = rec["tokens"] if rec else 0
            v2, v5 = n["verifiers"]["v2_schema"], n["verifiers"]["v5_judge_cross_family"]
            n["verifiers"]["v6_schema_or_cross"] = True if v2 else v5
            n["judge_source"] = f"E11-{args.cond}"
            fh.write(json.dumps(n) + "\n")
    for f in ("e1_manifest.json", "e9_judge_views.json"):
        shutil.copy(os.path.join(cfg["outputs"]["results_dir"], f), out_dir)
    c2 = copy.deepcopy(cfg)
    c2["logging"]["out"] = os.path.relpath(os.path.join(out_dir, "attempts.jsonl"), root)
    c2["outputs"]["results_dir"] = os.path.relpath(out_dir, root)
    yaml.safe_dump(c2, open(os.path.join(os.path.dirname(cfg_path), f"e11{args.cond}.yaml"), "w"), sort_keys=False)
    print(f"[e11-derive] {args.cond}: {len(rows)} rows -> {out_dir}; judge verdicts missing: {missing}")
    if missing:
        raise SystemExit("some judge verdicts are missing; finish the E11 run before re-analysing")


if __name__ == "__main__":
    main()
