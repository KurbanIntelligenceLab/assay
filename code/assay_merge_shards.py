"""
assay_merge_shards.py -- combine the shard logs into the single attempts.jsonl
the analysis expects, and refuse to produce one that is not analysable.

    python3 assay_merge_shards.py --results ../results --attempts-per-pair 10

Shards write separate files because a lock held in one process does not
coordinate writers on other nodes. Merging is therefore a real step with real
failure modes, and this checks for them rather than concatenating blindly:

  * duplicate (agent, task, attempt) keys, which a re-run of a torn pair creates;
  * pairs with fewer than N attempts, which cannot enter a replay;
  * non-boolean correctness, which means an infrastructure failure was written
    where a measurement belongs;
  * agents or tasks present for some pairs and missing for others.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter, defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--attempts-per-pair", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="write the merged file even if some pairs are short "
                         "(they are dropped, and listed)")
    args = ap.parse_args()

    shards = sorted(glob.glob(os.path.join(args.results, "attempts_shard*.jsonl")))
    if not shards:
        raise SystemExit(f"no attempts_shard*.jsonl under {args.results}")
    out_path = args.out or os.path.join(args.results, "attempts.jsonl")

    rows, torn = [], 0
    for path in shards:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    torn += 1
    print(f"{len(shards)} shard files, {len(rows)} rows, {torn} unreadable line(s)")

    seen, dupes = {}, 0
    for r in rows:
        k = (r["agent"], r["task"], r["attempt"])
        if k in seen:
            dupes += 1
            continue                      # keep the first; they are the same work
        seen[k] = r
    if dupes:
        print(f"dropped {dupes} duplicate attempt key(s) (a re-run of a torn pair)")

    bad = [k for k, r in seen.items() if not isinstance(r["correct"], bool)]
    if bad:
        raise SystemExit(
            f"{len(bad)} row(s) carry a non-boolean label, e.g. {bad[:3]}. That is an "
            "outage of ours, not a measurement. Re-run those pairs before merging.")

    per_pair = defaultdict(set)
    for (a, t, j) in seen:
        per_pair[(a, t)].add(j)
    short = {k: sorted(v) for k, v in per_pair.items() if len(v) < args.attempts_per_pair}
    if short and not args.allow_incomplete:
        raise SystemExit(
            f"{len(short)} pair(s) have fewer than {args.attempts_per_pair} attempts, "
            f"e.g. {list(short)[:3]}. Re-run them, or pass --allow-incomplete to drop "
            "them explicitly. A partial pair cannot enter a stop-and-ship replay.")

    keep = {k: r for k, r in seen.items() if len(per_pair[(k[0], k[1])]) >= args.attempts_per_pair}
    agents = sorted({a for a, _, _ in keep})
    tasks = sorted({t for _, t, _ in keep}, key=lambda x: (len(x), x))
    per_task_agents = defaultdict(set)
    for (a, t, _) in keep:
        per_task_agents[t].add(a)
    ragged = [t for t, s in per_task_agents.items() if len(s) != len(agents)]

    with open(out_path, "w") as fh:
        for k in sorted(keep, key=lambda k: (k[1], k[0], k[2])):
            fh.write(json.dumps(keep[k]) + "\n")

    print(f"\nwrote {out_path}")
    print(f"  attempts     {len(keep)}")
    print(f"  agents       {len(agents)}  {agents}")
    print(f"  tasks        {len(tasks)}")
    print(f"  pairs        {len(keep)//max(args.attempts_per_pair,1)}")
    print(f"  correct rate {100*sum(r['correct'] for r in keep.values())/max(len(keep),1):.1f}%")
    print(f"  spend        ${sum(r.get('usd', 0) for r in keep.values()):.2f}")
    if ragged:
        print(f"\n  {len(ragged)} task(s) do not have all {len(agents)} agents, e.g. "
              f"{ragged[:5]}.\n  E4 crosses agents; decide explicitly whether to drop "
              "them before analysing.")
    modes = Counter(r.get("failure_mode") for r in keep.values() if not r["correct"])
    if modes:
        print("\n  why attempts were wrong:", dict(modes))


if __name__ == "__main__":
    main()
