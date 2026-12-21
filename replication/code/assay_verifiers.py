"""
assay_verifiers.py -- the six label-free signals a coding agent can actually
stop on. None of them sees the reference output.

Each verifier maps an ATTEMPT RECORD to accept/reject. An attempt record is
produced by the logging pass and contains only what a deployed agent would
have: the program it wrote, whether that program ran, what files it produced,
and (for the judge verifiers) a model's opinion of the code and its output.

CRITICAL: no verifier may read the gold output. Gold correctness enters the
pipeline in exactly two places, both offline: estimating (eta, alpha) in E2,
and constructing the reference arm in E4. A verifier that peeks turns
INDEX into ORACLE and makes the paper circular. `assert_label_free` below is
called by the logging driver on every record and will raise if a verifier
implementation is handed a gold field.

The two judge verifiers are deliberately left as adapters. Filling them in is
your choice of model and your responsibility to record.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable

GOLD_FIELDS = ("correct", "gold_output", "gold_path", "reference_output")


@dataclass
class Attempt:
    """What a deployed agent has after one attempt. No gold anything."""

    agent: str
    task: str
    index: int                       # attempt number j, 1-based
    program: str                     # the code the agent wrote
    executed: bool                   # did it run to completion, exit 0
    stderr: str = ""
    outputs: dict[str, Any] = field(default_factory=dict)  # filename -> parsed
    declared_schema: dict[str, Any] = field(default_factory=dict)  # from task spec
    cost_tokens: int = 0
    judge_same: bool | None = None   # filled by the v4 adapter, else None
    judge_cross: bool | None = None  # filled by the v5 adapter, else None


def assert_label_free(rec: dict) -> None:
    """Raise if a gold field reached something that must not see it."""
    leaked = [k for k in GOLD_FIELDS if k in rec]
    if leaked:
        raise ValueError(
            f"gold field(s) {leaked} reached a label-free verifier. "
            "Strip them before calling. See the CRITICAL note in this file."
        )


# --------------------------------------------------------------------------
# v1  executes
# --------------------------------------------------------------------------
def v1_executes(a: Attempt) -> bool:
    """The program ran to completion with a zero exit status."""
    return bool(a.executed)


# --------------------------------------------------------------------------
# v2  output schema valid
# --------------------------------------------------------------------------
def v2_schema(a: Attempt) -> bool:
    """The program wrote the file the TASK SPEC asks for, with the declared
    columns and dtypes.

    Compare against the task specification, never against the reference output.
    """
    if not a.executed or not a.declared_schema:
        return False
    want_name = a.declared_schema.get("filename")
    if want_name is None or want_name not in a.outputs:
        return False
    obj = a.outputs[want_name]
    for col, dtype in (a.declared_schema.get("columns") or {}).items():
        if not isinstance(obj, dict) or col not in obj:
            return False
        if dtype and not _dtype_ok(obj[col], dtype):
            return False
    return True


def _dtype_ok(values, dtype: str) -> bool:
    try:
        seq = list(values)[:64]
    except TypeError:
        return False
    if dtype in ("float", "number"):
        return all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in seq)
    if dtype == "int":
        return all(isinstance(x, int) and not isinstance(x, bool) for x in seq)
    if dtype == "str":
        return all(isinstance(x, str) for x in seq)
    return True


# --------------------------------------------------------------------------
# v3  two-attempt numeric agreement
# --------------------------------------------------------------------------
def v3_agreement(a: Attempt, peers: list[Attempt], tol: float = 1e-6) -> bool | None:
    """This attempt's numeric output equals some other attempt's on the same
    task, within `tol`.

    Returns None when undefined (fewer than two executable attempts). The
    pipeline propagates None and reports it; it never imputes.
    """
    if not a.executed:
        return False
    mine = _numeric_signature(a)
    if mine is None:
        return None
    seen = 0
    for p in peers:
        if p.index == a.index or not p.executed:
            continue
        theirs = _numeric_signature(p)
        if theirs is None:
            continue
        seen += 1
        if len(theirs) == len(mine) and all(
            math.isclose(x, y, rel_tol=tol, abs_tol=tol) for x, y in zip(mine, theirs)
        ):
            return True
    return False if seen else None


def _numeric_signature(a: Attempt) -> list[float] | None:
    vals: list[float] = []
    for _, obj in sorted(a.outputs.items()):
        if isinstance(obj, dict):
            for _, col in sorted(obj.items()):
                for x in (col if isinstance(col, (list, tuple)) else [col]):
                    if isinstance(x, (int, float)) and not isinstance(x, bool):
                        vals.append(float(x))
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            vals.append(float(obj))
    return vals or None


# --------------------------------------------------------------------------
# v4 / v5  judge adapters  -- YOU IMPLEMENT THESE
# --------------------------------------------------------------------------
JUDGE_CONTRACT = """
A judge verifier receives, and may receive nothing else:
  - the task instruction as given to the solver
  - the program the solver wrote
  - the output the program produced (values, not the reference)
It returns a single boolean: accept or reject.

Use the SAME prompt file for v4 and v5. If the wording differs, E6 compares
prompt phrasing and not model family, and its result means nothing.
Record the model string, the prompt file hash, and the date in the manifest.
"""


def make_judge(call_model: Callable[[str], str], prompt_template: str) -> Callable[[Attempt], bool]:
    """Build a judge verifier from your inference client.

    `call_model` takes a prompt string and returns the model's raw reply.
    `prompt_template` must contain {instruction}, {program} and {output}.
    """
    for slot in ("{instruction}", "{program}", "{output}"):
        if slot not in prompt_template:
            raise ValueError(f"judge prompt is missing {slot}")

    def judge(a: Attempt) -> bool:
        prompt = prompt_template.format(
            instruction=a.declared_schema.get("instruction", ""),
            program=a.program,
            output=json.dumps(a.outputs, default=str)[:20000],
        )
        reply = call_model(prompt).strip().lower()
        if reply.startswith("accept"):
            return True
        if reply.startswith("reject"):
            return False
        raise ValueError(
            f"judge reply was neither accept nor reject: {reply[:120]!r}. "
            "Do not guess a default; a silent default becomes a systematic "
            "shift in alpha that no downstream check can detect."
        )

    return judge


# --------------------------------------------------------------------------
# v6  disjunction
# --------------------------------------------------------------------------
def v6_schema_or_cross(a: Attempt) -> bool | None:
    if a.judge_cross is None:
        return None
    return bool(v2_schema(a) or a.judge_cross)


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------
FREE_VERIFIERS = ("v1_executes", "v2_schema", "v3_agreement")
COSTED_VERIFIERS = ("v4_judge_same_family", "v5_judge_cross_family", "v6_schema_or_cross")
ALL_VERIFIERS = FREE_VERIFIERS + COSTED_VERIFIERS


def evaluate_all(a: Attempt, peers: list[Attempt], tol: float = 1e-6) -> dict[str, bool | None]:
    """Every verifier's bit for one attempt. None means undefined, never False."""
    return {
        "v1_executes": v1_executes(a),
        "v2_schema": v2_schema(a),
        "v3_agreement": v3_agreement(a, peers, tol),
        "v4_judge_same_family": a.judge_same,
        "v5_judge_cross_family": a.judge_cross,
        "v6_schema_or_cross": v6_schema_or_cross(a),
    }
