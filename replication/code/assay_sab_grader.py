"""
assay_sab_grader.py -- drop-in replacement for ScienceAgentBench's
`gpt4_visual_judge`, routed through OpenRouter.

It is copied into the evaluation workspace as `gpt4_visual_judge.py`, so the
benchmark's own eval scripts import it unchanged and their own logic decides
success -- including the one script that requires two figures to pass. The
prompt, the temperature, the top_p, the token budget and the three-sample
average are the benchmark's; only the model behind them is ours, because the
benchmark's client cannot reach OpenRouter.

Which model is grading comes from the environment, so the same eval script can
be replayed under the primary grader and again under the secondary one:
    ASSAY_GRADER_MODEL     e.g. openai/gpt-4o-2024-05-13   (benchmark-fixed)
    ASSAY_GRADER_PROVIDER  provider tag to pin to
    ASSAY_GRADER_REASONING "off" disables hidden thinking; a reasoning model
                           left alone spends the whole budget on it and returns
                           an empty string, which would score every figure 0.
Every call is appended to ASSAY_GRADER_LOG as JSON so the paper can report
per-figure agreement between graders rather than a single opinion.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time

from openai import OpenAI

PROMPT_ORIGIN = """You are an excellent judge at evaluating visualization plots between a model generated plot and the ground truth. You will be giving scores on how well it matches the ground truth plot.
               
The generated plot will be given to you as the first figure. If the first figure is blank, that means the code failed to generate a figure.
Another plot will be given to you as the second figure, which is the desired outcome of the user query, meaning it is the ground truth for you to reference.
Please compare the two figures head to head and rate them.Suppose the second figure has a score of 100, rate the first figure on a scale from 0 to 100.
Scoring should be carried out regarding the plot correctness: Compare closely between the generated plot and the ground truth, the more resemblance the generated plot has compared to the ground truth, the higher the score. The score should be proportionate to the resemblance between the two plots.
In some rare occurrence, see if the data points are generated randomly according to the query, if so, the generated plot may not perfectly match the ground truth, but it is correct nonetheless.
Only rate the first figure, the second figure is only for reference.
After scoring from the above aspect, please give a final score. The final score is preceded by the [FINAL SCORE] token. For example [FINAL SCORE]: 40."""

_SPEND: list = []
_TOKENS: list = []
MODEL = os.environ.get("ASSAY_GRADER_MODEL", "openai/gpt-4o-2024-05-13")
PROVIDER = os.environ.get("ASSAY_GRADER_PROVIDER", "")
LOG = os.environ.get("ASSAY_GRADER_LOG", "")
N_SAMPLES = int(os.environ.get("ASSAY_GRADER_SAMPLES", "3"))

_client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
                 max_retries=6, timeout=180.0)


def encode_image(image_path):
    """Unchanged from the benchmark. A missing figure is not an error here: the
    program simply failed to produce one, and the judge is told a blank first
    figure means exactly that."""
    if not os.path.exists(image_path):
        return None
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def _extra_body():
    body = {}
    if PROVIDER:
        body["provider"] = {"order": [PROVIDER], "allow_fallbacks": False}
    if os.environ.get("ASSAY_GRADER_REASONING", "off").lower() == "off":
        body["reasoning"] = {"enabled": False}
    return body


def score_figure(pred_fig, gold_fig):
    """Benchmark signature: (full_responses, mean_score).

    The benchmark asks for three samples in one request. OpenRouter serves one
    completion per request, so this issues three requests instead, which is the
    same three independent samples at the same temperature.
    """
    if pred_fig is None:                       # no figure produced at all
        out = ["[FINAL SCORE]: 0 (no figure was produced)"]
        _record(0.0, out, missing=True)
        return out, 0.0

    content = [{"type": "text", "text": PROMPT_ORIGIN},
               {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{pred_fig}"}}]
    if gold_fig is not None:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{gold_fig}"}})

    responses, scores = [], []
    for _ in range(N_SAMPLES):
        try:
            r = _client.chat.completions.create(
                model=MODEL, messages=[{"role": "user", "content": content}],
                temperature=0.2, max_tokens=1000, top_p=0.95,
                frequency_penalty=0, presence_penalty=0,
                extra_body={**_extra_body(), "usage": {"include": True}})
        except Exception as e:
            # OUR transport failing is not evidence that the figure is wrong. Mark it
            # so the caller can retry instead of recording a label it did not measure.
            raise RuntimeError(f"ASSAY_GRADER_UNAVAILABLE: {type(e).__name__}: {e}") from e
        text = r.choices[0].message.content or ""
        # These calls are made from inside the container by the benchmark's own eval
        # script, so they never pass through the run's OpenRouter client. Without
        # recording them here the grading spend -- the largest single line item --
        # is invisible to the budget guard.
        try:
            u = r.usage.model_dump() if hasattr(r.usage, "model_dump") else dict(r.usage or {})
            _SPEND.append(float(u.get("cost") or 0.0))
            _TOKENS.append((u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0))
        except Exception:
            _SPEND.append(0.0)
        responses.append(text)
        m = re.search(r"\[FINAL SCORE\]: (\d{1,3})", text, re.DOTALL)
        if m is None:
            raise RuntimeError("ASSAY_GRADER_UNAVAILABLE: " +
                f"grader {MODEL} returned no [FINAL SCORE] line: {text[:200]!r}. "
                "Not defaulting it to 0; a silent default becomes a systematic "
                "shift in every figure task's label.")
        scores.append(int(m.group(1).strip()))

    score = sum(scores) / len(scores)
    _record(score, responses, samples=scores)
    return responses, score


def _record(score, responses, **extra):
    if not LOG:
        return
    with open(LOG, "a") as fh:
        fh.write(json.dumps({"model": MODEL, "provider": PROVIDER or None,
                             "score": score, "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                             "usd": round(sum(_SPEND), 6),
                             "tokens_in": sum(t[0] for t in _TOKENS),
                             "tokens_out": sum(t[1] for t in _TOKENS),
                             "attempt_key": os.environ.get("ASSAY_ATTEMPT_KEY"),
                             "responses": [r[:2000] for r in responses], **extra}) + "\n")
        _SPEND.clear(); _TOKENS.clear()
