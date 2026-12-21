"""
assay_build_pubmap.py -- build data/task_to_publication.json from the
ScienceAgentBench annotation sheet.

    python3 assay_build_pubmap.py --out ../data/task_to_publication.json

WHY THIS FILE EXISTS
  Every interval in the paper bootstraps over PUBLICATIONS, not tasks. Tasks
  drawn from one source share data, code idioms and failure modes, so a
  task-level bootstrap makes every interval too narrow. The pipeline refuses to
  start without this map.

THE CLUSTERING UNIT, AND A DISCREPANCY YOU MUST SETTLE
  The paper states the portfolio draws 102 tasks from 44 peer-reviewed
  publications. The released annotation sheet does not carry a publication id.
  The coarsest source identifier it does carry is `github_name`, the source
  repository, and there are only **30 distinct repositories** for the 102
  verified tasks.

  This script clusters on `github_name`. That is the CONSERVATIVE choice:
  30 clusters is coarser than 44, several publications can share a repository,
  and tasks from one repository share strictly more than tasks from one paper.
  Fewer, larger clusters means WIDER intervals, which is the safe direction to
  be wrong in.

  It is not the choice the paper's text describes. Before submission either
  (a) say "30 source repositories" wherever the paper says "44 publications"
      as the bootstrap unit, or
  (b) hand-build the 44-publication map from ScienceAgentBench's Appendix I
      and pass it with --publication-csv.
  Do not leave the text and the map disagreeing; a reviewer can check this.

TASK IDS are the benchmark's own `instance_id`, as a string, with no
translation layer. Whatever produces the attempt log must use the same ids.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter


def build(split: str = "verified", publication_csv: str | None = None) -> tuple[dict, dict]:
    from datasets import load_dataset

    ds = load_dataset("osunlp/ScienceAgentBench", split=split)
    ids = [str(x) for x in ds["instance_id"]]

    if publication_csv:
        # two columns: instance_id,publication_id -- the 44-publication map
        with open(publication_csv) as fh:
            override = {str(r["instance_id"]): str(r["publication_id"])
                        for r in csv.DictReader(fh)}
        missing = [i for i in ids if i not in override]
        if missing:
            raise SystemExit(
                f"{len(missing)} task(s) absent from {publication_csv}, e.g. {missing[:5]}. "
                "A partial map would silently drop tasks from the bootstrap.")
        mapping = {i: override[i] for i in ids}
        unit = "publication (supplied)"
    else:
        mapping = {i: repo for i, repo in zip(ids, ds["github_name"])}
        unit = "github_name (source repository)"

    sizes = Counter(mapping.values())
    meta = {
        "n_tasks": len(ids),
        "n_clusters": len(sizes),
        "clustering_unit": unit,
        "split": split,
        "cluster_sizes": sorted(sizes.values(), reverse=True),
        "singleton_clusters": sum(1 for v in sizes.values() if v == 1),
        "domains": dict(Counter(ds["domain"])),
    }
    return mapping, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../data/task_to_publication.json")
    ap.add_argument("--split", default="verified")
    ap.add_argument("--publication-csv", default=None,
                    help="optional instance_id,publication_id CSV to override the "
                         "repository-level clustering with the true 44-publication map")
    args = ap.parse_args()

    mapping, meta = build(args.split, args.publication_csv)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(mapping, fh, indent=1, sort_keys=True)
    with open(os.path.splitext(args.out)[0] + "_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"wrote {args.out}")
    for k, v in meta.items():
        print(f"  {k}: {v}")
    if meta["n_clusters"] < 40:
        print(f"\nNOTE: {meta['n_clusters']} clusters, not the 44 publications the paper's "
              f"text describes.\nRead the docstring at the top of this file before you "
              f"report a bootstrap interval.")


if __name__ == "__main__":
    main()
