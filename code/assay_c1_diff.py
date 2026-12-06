"""assay_c1_diff.py -- compare a fresh pipeline run with the stored result files (REDFLAGS C1).

    python3 assay_c1_diff.py --fresh ../c1_rerun_20260927 --stored .. [--tol 1e-9] [--out ../C1_DIFF.json]

For every result file the paper uses (results/, results_e11F/, results_e11FI/)
reports whether the regenerated file is byte-identical to the stored one and,
if not, the largest absolute difference over all numeric leaves and any
non-numeric leaf or key that differs. Also compares the derived attempt logs.
Exits non-zero if a file is missing or differs beyond --tol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os

STAGES = ("e2", "e3", "e4", "e4b", "e4c", "e4table", "e5", "e6", "e6nf", "e7", "e8", "e9", "holm", "robust89")
FILES = [("results", s) for s in STAGES + ("e11",)] + [(d, s) for d in ("results_e11F", "results_e11FI") for s in STAGES]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def walk(a, b, path, acc):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                acc["structural"].append(f"{path}/{k}: only in {'stored' if k in a else 'fresh'}")
            else:
                walk(a[k], b[k], f"{path}/{k}", acc)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            acc["structural"].append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", acc)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if math.isnan(a) and math.isnan(b):
            return
        d = abs(a - b)
        acc["n_numeric"] += 1
        if d > acc["max_abs"]:
            acc["max_abs"], acc["max_path"] = d, path
    elif a != b:
        acc["structural"].append(f"{path}: {a!r} vs {b!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", required=True)
    ap.add_argument("--stored", required=True)
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--out")
    a = ap.parse_args()
    report, bad = [], 0
    for d, s in FILES:
        fp, sp = os.path.join(a.fresh, d, f"{s}.json"), os.path.join(a.stored, d, f"{s}.json")
        if not os.path.exists(fp):
            report.append({"file": f"{d}/{s}.json", "status": "MISSING IN FRESH RUN"}); bad += 1
            print(f"  [MISSING] {d}/{s}.json"); continue
        same = sha(fp) == sha(sp)
        acc = {"n_numeric": 0, "max_abs": 0.0, "max_path": None, "structural": []}
        if not same:
            walk(json.load(open(sp)), json.load(open(fp)), "", acc)
        ok = same or (not acc["structural"] and acc["max_abs"] <= a.tol)
        bad += not ok
        status = "IDENTICAL" if same else ("NUMERIC NOISE" if ok else "DIFFERS")
        report.append({"file": f"{d}/{s}.json", "status": status, "sha256_fresh": sha(fp), "sha256_stored": sha(sp),
                       "max_abs_diff": acc["max_abs"], "max_diff_at": acc["max_path"], "numeric_leaves": acc["n_numeric"],
                       "structural_diffs": acc["structural"][:20]})
        print(f"  [{status}] {d}/{s}.json" + ("" if same else f"  max |diff| {acc['max_abs']:.2e} at {acc['max_path']}"
                                               + (f"; {len(acc['structural'])} structural" if acc["structural"] else "")))
    for d in ("results_e11F", "results_e11FI"):
        fp, sp = os.path.join(a.fresh, d, "attempts.jsonl"), os.path.join(a.stored, d, "attempts.jsonl")
        same = sha(fp) == sha(sp)
        bad += not same
        report.append({"file": f"{d}/attempts.jsonl", "status": "IDENTICAL" if same else "DIFFERS", "sha256_fresh": sha(fp), "sha256_stored": sha(sp)})
        print(f"  [{'IDENTICAL' if same else 'DIFFERS'}] {d}/attempts.jsonl (derived log)")
    print(f"{len(report) - bad}/{len(report)} files reproduce (identical or within {a.tol:g})")
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
