"""Shared loader for ws3 (sample size + value accounting). Offline analysis only."""
import json, sys
import numpy as np

sys.path.insert(0, "/home/claude/rb")
import assay_metrics as am  # trusted author helper library

ROOT = "/home/claude/rb"
DROP = {("a1", "61"), ("a2", "66"), ("a2", "75"), ("a4", "32")}
VKEYS = ["v1_executes", "v2_schema", "v4_judge_same_family", "v5_judge_cross_family", "v6_schema_or_cross"]
PAPER = {"v1_executes": "v1 execution", "v2_schema": "v2 schema",
         "v4_judge_same_family": "v3 same-family judge", "v5_judge_cross_family": "v4 cross-family judge",
         "v6_schema_or_cross": "v5 composite"}
AGENTS = ["a1", "a2", "a3", "a4"]
AGENT_NAME = {"a1": "DeepSeek direct", "a2": "DeepSeek self-debug", "a3": "Claude direct", "a4": "Claude self-debug"}


def load(log="fi"):
    rows = [json.loads(l) for l in open(f"{ROOT}/{log}/attempts.jsonl")]
    t2r = json.load(open(f"{ROOT}/task_to_repository.json"))
    by = {}
    for r in rows:
        by.setdefault((r["agent"], r["task"]), []).append(r)
    keys = []
    for k in by:  # logged (agent, task) order
        if k in DROP:
            continue
        keys.append(k)
    P = len(keys)
    C = np.zeros((P, 10), bool)
    A = {v: np.zeros((P, 10), bool) for v in VKEYS}
    cost = {c: np.zeros((P, 10)) for c in ["solver_usd", "v4_usd", "v5_usd", "primary_grader_usd", "usd"]}
    fig = np.zeros(P, bool)
    for i, k in enumerate(keys):
        rs = sorted(by[k], key=lambda r: r["attempt"])
        assert [r["attempt"] for r in rs] == list(range(1, 11)), k
        for j, r in enumerate(rs):
            C[i, j] = r["correct"]
            for v in VKEYS:
                assert r["verifiers"][v] is not None, (k, v)
                A[v][i, j] = r["verifiers"][v]
            for c in cost:
                cost[c][i, j] = r["usd"] if c == "usd" else r["cost"][c]
        fig[i] = rs[0]["figure_task"]
    agent = np.array([k[0] for k in keys])
    task = np.array([k[1] for k in keys])
    repo = np.array([t2r[t] for t in task])
    return dict(keys=keys, C=C, A=A, agent=agent, task=task, repo=repo, cost=cost, fig=fig)


def forfeit(C, Acc, K=10):
    n = am._replay_many(Acc, K).sum()
    nr = am._replay_many(Acc & C, K).sum()
    return 1 - n / nr


def forfeit_pred(C, Acc, K=10):
    n = C.shape[1]
    eq = am.expected_attempts_unbiased(Acc.sum(1), n, K).sum()
    er = am.expected_attempts_unbiased((Acc & C).sum(1), n, K).sum()
    return 1 - eq / er


def repo_boot_idx(repo, B, seed):
    """Yield index arrays for a cluster bootstrap over repositories."""
    rng = np.random.default_rng(seed)
    ur = np.unique(repo)
    members = {u: np.where(repo == u)[0] for u in ur}
    for _ in range(B):
        pick = rng.choice(ur, len(ur), replace=True)
        yield np.concatenate([members[u] for u in pick])


def ci(x, lo=2.5, hi=97.5):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.percentile(x, lo)), float(np.percentile(x, hi))]
