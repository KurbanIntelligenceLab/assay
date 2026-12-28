# Effort Reallocation in Self-Verifying LLM Agent Teams

Code and logs for the paper by Ömer Bıçakcıoğlu, Mehmet M. Dalkilic and Hasan Kurban.

**Paper:** [arXiv:2612.10099](https://arxiv.org/abs/2612.10099). Accepted at AAMAS 2027 (main track).

The paper holds the proofs and details this repository points to (Appendix A of the
arXiv version). This repository holds the code that checks them, the production
analysis code behind every reported number, and the logs it runs on.

## Contents

**Appendix of the paper (arXiv version).**
* A.1 allocation program (Propositions A.1 to A.3)
* A.2 recovering difficulty (Proposition A.4)
* A.3 correlated verification (Proposition A.5)
* A.4 proofs and numerical checks for Section 3
* A.5 calibration of the forfeiture test
* A.6 method notes
* A.7 experiment map
* A.8 setup and result details
* A.9 registered replication
* A.10 second domain, AIME mathematics

**Other files.**
* `code/`: verification scripts, the production analysis code that produced
  every number in the paper, the re-judging clients and the logging code
  (listed below).
* `configs/default.yaml`: the experiment configuration as documented from the
  run manifest (for reading; the pipeline does not parse it).
* `configs/production/`: the three configurations the production pipeline ran
  with: `default.yaml` (logging-pass log, re-judging), `e11FI.yaml` (primary
  log, judge input FI) and `e11F.yaml` (condition F). Identical to the
  production files except that the API-key path is a placeholder, the
  repository map is `data/task_to_repository.json` and one comment naming the
  compute cluster is neutralized. Paths are relative to the repository root.
* `configs/judge_prompt.txt`: the judge prompt, identical for both judges; the
  exact production file (sha256 `00d961be…c3ed`), which asks for a score from 0
  to 100 (accept at 50 or above). Lines starting with `#` are a header the
  harness strips; it predates the re-judging, in which the Claude judge also
  received the images under condition FI.
* `data/task_to_repository.json`: the task-to-repository map used for
  clustering: each of the 102 task ids mapped to one of its 30 source
  repositories (public benchmark metadata).
* `results/`: the logs every production stage starts from.
  * `attempts.jsonl`: the 4,080 logged attempts, one JSON object per attempt,
    with every check's verdict, the judges' scores and models, the gold label,
    the figure-task flag, costs, repair rounds and the program's sha256.
  * `e11_rejudge.jsonl` and `e11_rejudge_manifest.json`: the 10,888 re-judging
    calls (condition, model, score, verdict).
  * `e1_manifest.json`: the run manifest (code, config and prompt hashes,
    benchmark commit, models).
  * `e9_judge_views.json`: what each judge saw, used by the qualitative
    review's sampling.

  Storage paths are replaced by `<project_root>`. In the attempt logs, the source
  lines that Python tracebacks quote from the benchmark's own evaluation scripts
  (field `eval_error`) are replaced by `<ScienceAgentBench source line removed>`,
  because ScienceAgentBench asks that its unzipped files not be redistributed. No
  reported number depends on these lines. The programs themselves and the
  benchmark's data are not included.

## Results added for the camera-ready (Appendices A.8 to A.10)

* `replication/`: the registered replication on fresh attempts (Appendix A.9,
  AsPredicted #314314). `logs/FI/attempts.jsonl` and `logs/F/attempts.jsonl` hold
  the 2,040 attempts of the two DeepSeek-V4-Pro agents under the two judge inputs,
  in the format of `results/attempts.jsonl`. `code/` and `configs/` are the
  pipeline and configurations as run.
* `regrade/`: re-grading the figure attempts with three newer graders (Appendix
  A.8). `logs/` holds one file per grader (Gemini 3.8 Flash, Qwen 3.8 Flash,
  GPT-5.6 Luna) and a GPT-4o re-test on 150 attempts. `code/` runs and analyses it.
* `analyses/`: the offline analyses behind Appendix A.8 and A.9.
  `gold_labels/` (clean-label subsets and label flips), `label_budget/` (how many
  labels a deployment needs), `mechanism_and_forecast/` (which wrong attempts the
  judges accept), `replication_forecast/` (forecasting the replication from the
  main log) and `common/` (shared helpers).
* `aime/`: the second domain, AIME mathematics (Appendix A.10).
  `log/attempts.part1.jsonl.gz` to `part4` hold the 24,760 attempts of the four
  agents (join them with `gunzip -c log/attempts.part*.jsonl.gz >
  log/attempts.jsonl` before use), and `log/judged.jsonl` and `log/judged_fix.jsonl`
  hold the judge verdicts. `task_ids.json` lists the 619 problems with their
  official answers. The problem text is not included. `make_tasks.py` rebuilds
  `tasks_main.json` from the public file `AIME_Dataset_1983_2024.csv` (Hugging
  Face dataset `di-zhang-fdu/AIME_1983_2024`). `run.py` solves and judges through
  OpenRouter (key in `~/.openrouter_key`), `rejudge_missing.py` re-takes the
  unreadable verdicts, `analyze.py` gives the forfeiture test and regressivity,
  and `index_replay.py` replays Index against Uniform. `results/` holds their
  outputs. Run every script from inside `aime/`.

Paths in these scripts are placeholders: `<repo_root>` is this repository,
`<project_root>` the storage root of a run, `<benchmark_dir>` a ScienceAgentBench
checkout, and `<account>` a Slurm account.

## What each paper result needs, and how to reproduce it

Install with `pip install -r code/requirements.txt`.

**Checks that need no logs.** Run from `code/`. Runtimes are from the
machine described under Environment, except the harness and the validation
(run on the local machine noted there).

| Paper item | Command | Needs | Runtime |
|---|---|---|---|
| Lemma 3.1, Prop. 3.2, Prop. 3.3, App. A.1-A.4 | `python assay_verify_theory.py` (26 checks)<br>`python assay_verify_math.py` (24) | nothing | 22 s, 19 s |
| Planted-log checks (5.1, "84 checks pass") | `python assay_metrics.py`: the production harness, checks C1-C26, 84 checks | pandas, Pillow | 35 s |
| App. A.5 table | `python assay_e4_audit.py --calibrate`. Output matches `e4_calibration_output.txt` exactly (seed 11). | nothing | 124 s |
| App. A.5, plug-in bias and yield ratio on planted logs | `python assay_e4_audit.py --extras`. Output matches `e4_extras_output.txt` exactly (seed 12). | nothing | 8 s |
| App. A.5, the authors' production validation (99 of 100) | `python assay_e4_validate.py 100 40 e4_validation.json`. The output equals the authors' stored file. | nothing | about 3 min |
| Figures 1 and 2 | Drawn from Eq. (1) by the paper's TikZ code. `python assay_verify_figures.py` recomputes every drawn value (20 checks). Its optional `--pdf` layout audit was written for a two-column build of the paper. | nothing | under 1 s |

**Production analysis.** This is the code that produced every number in the
paper. It needs the attempt logs in `results/`. Run from the repository root:
`python3 code/assay_pipeline.py --config configs/production/<config>.yaml --stage <stage>`.
Each stage reads the config's log and writes `<results_dir>/<stage>.json`:
`results/` for `default`, `results_e11FI/` and `results_e11F/`. `make -C code analyze`
runs the production order. It derives the two re-judged logs
(`assay_e11_derive.py --cond F`, `--cond FI`), runs every stage and `e11` on
`default`, then runs `e2` to `holm` on `e11FI` and `e11F`. The derivation
rewrites `configs/production/e11F.yaml` and `e11FI.yaml`, as it did in
production; only their comments change. Inputs:
`results/attempts.jsonl`, `e1_manifest.json`, `e9_judge_views.json`,
`e11_rejudge.jsonl` and `e11_rejudge_manifest.json`. Code names are listed at the end of this file.

| Paper item | Stage or script | Config |
|---|---|---|
| E2 error rates, Table 1A (5.3); discipline transfer (5.3) | `e2`; transfer is `transfer_by_domain` (`_e2_transfer`) | `e11FI` |
| E11 re-judging (5.2, A.8), scaffold contrasts of Table 1B and Figure 3 (5.3) | `assay_rejudge_full.py --run` (paid API calls; writes `results/e11_rejudge.jsonl`), `assay_e11_derive.py`, stage `e11` | `default` |
| E4 forfeiture test (5.4, Figure 4, A.8) | `e4`, `e4table` | `e11FI` |
| E4b regressivity (5.4, Figure 4) | `e4b` | `e11FI` |
| E4c yield per attempt (5.5) | `e4c` | `e11FI` |
| E5 cap sweep and controls (5.4, A.8) | `e5` | `e11FI` |
| E7 trend test (5.5) | `e7` | `e11FI` |
| E8 selection comparison, Table 2 (5.7) | `e8` (`e8_per_pair`, `e8_aggregate` in `assay_metrics.py`) | `e11FI` |
| E3 allocation replay, Table 3A (5.7) | `e3` (`stage_e3`; `e3_replay` in `assay_metrics.py`) | `e11FI` |
| E6 family comparison (5.6) | `e6` | `e11F` |
| E6nf, the 38 non-figure tasks (A.8) | `e6nf` | `e11F` |
| E9 qualitative review (5.3) | `e9` draws the 20 + 20 artifacts (seed 9). The hand coding is not code. | `e11FI` |
| Holm correction (5.2, A.8) | `holm`, after `e3`, `e4b`, `e4c`, `e6`, `e8` | `e11FI` |
| robust89: without the 13 reference-fail tasks (A.8) | `robust89` | `e11FI` |
| Forfeiture test, independent re-implementation | `python3 code/assay_e4_audit.py --log <attempts.jsonl>`, written from the paper's description | |
| Provenance audit | `assay_c1_log_audit.py` (log hashes and counts), `assay_c1_diff.py` (fresh against stored results) | |
| Attempt logs themselves | `python3 code/assay_e1_logging.py --config configs/production/default.yaml`, a generic driver that needs an agent adapter. Shipped production parts: `assay_sab_adapter.py` (benchmark adapter: the two scaffolds, the evaluation call, the judge call and score parser), `assay_openrouter.py` (API client), `assay_merge_shards.py` (joins shards). The production runner, sandbox and figure grader are not in this release. | a benchmark checkout and model API access. Provider sampling is not seed-reproducible. |

**Version-2 analyses.** Run `python3 code/assay_v2_T<nn>.py` from the
repository root. Each reuses the production stage functions, first checks
that it reproduces the stored stage outputs, and writes
`results_v2/T<nn>/{result.json,summary.md}`. It needs the logs and the
stored results.

| Script | What it adds |
|---|---|
| `assay_v2_T10.py` | Forfeiture test (5.4, A.5): the exact finite-sample predictor against the plug-in. It also runs `assay_e4_audit.py` on the primary log. |
| `assay_v2_T12.py` | Error rates and scaffold contrasts on figure and non-figure tasks (A.8). |
| `assay_v2_T13.py` (+ `_summary.py`) | Where the scaffold effect comes from: the composition of wrong attempts and a shift-share decomposition (5.3, A.8). |
| `assay_v2_T14.py` | Regressivity (E4b): per-stratum repository-bootstrap intervals, slope variants, pooled forfeiture at K = 3, 5, 10, and tie-order sensitivity (5.4, A.8). |
| `assay_v2_T15.py` | E8 documentation, selection at other caps, the judge-threshold sweep, and E6 at matched mean α (5.7, 5.6, A.8). |
| `assay_v2_T16.py` | Allocation replay without look-ahead (Table 3A, 5.7, A.8): averages over 200 random within-pair orders, an online index, disjoint folds, a pooled team, and 4,000-resample intervals. |
| `assay_v2_T17.py` | Exclusions and label noise: all-pairs E4, the 89-task subset with its Holm family, and scaffold contrasts (A.8). |
| `assay_v2_T32.py` | Runs after `T14` and `T16`. Forfeiture on the 222 pairs with a correct attempt and the share of reference attempts on never-solved pairs (5.4); every Table 3A policy replayed with the reference verifier, which gives the correct shipments false accepts cost at the fixed budget (5.7, A.8); `Uniform` with its leftover budget served round robin (5.7); the per-stratum table (A.8). |
| `assay_v2_T33.py` | Shared-task team replay, Table 3B (5.7, A.8): one team and one budget over the 102 tasks, a task ships once; four policies, each also replayed with the reference verifier; 4,000-resample intervals. |
| `assay_v2_T34.py` | Family correlation weighted by each pair's number of wrong attempts (5.6). |
| `assay_fig_scaffold.py`, `assay_fig_strata.py` | Figures 3 and 4 of the paper, drawn from `results_e11FI/e2.json` and `results_v2/T14/result.json`; each asserts every plotted value against the stored results and writes the TikZ code to `results_v2/figures/`. |

## Experimental setup, as documented

**Data.**
* ScienceAgentBench: 102 tasks from 44 publications, 30 source
  repositories, four disciplines. It is not redistributed here.
* Gold labels come from the benchmark's evaluator. They are executable checks
  on the outputs, except that figure outputs are scored by GPT-4o against the
  reference.
* The production manifest records benchmark commit
  `c26e151ed601ba109dc4d35e057ff8e73fec469d`, verified split, and dataset
  revision `9c6e96c9e74572e979b0930ee735041cef528cb7`. A separately named release and
  the applicable redistribution/license terms were not recorded.
* The 4,080-row attempt log and the re-judging records are included in
  `results/` (see Other files).

**Models.**
* Solvers: `deepseek/deepseek-v4-pro-0813` pinned to Alibaba and
  `anthropic/claude-sonnet-5` pinned to Claude Platform on AWS, each with a
  direct and a self-debugging scaffold, sampled at temperature 0.7 with
  reasoning disabled. M = 10 unconditional attempts per pair.
* Judges: the same two model IDs and provider pins, at temperature 0 and score
  range 0--100; score at least 50 accepts. E1 allowed 16 then 96 reply tokens;
  E11 added a 400-token third attempt only when neither earlier reply contained
  a score. An unreadable score remains undefined, never a rejection.
* No model is trained or fine-tuned.
* E11 passes Claude at most five RGB PNG images as base64 data URLs, resizing
  the long side to at most 1,568 pixels. Condition F withholds images from both
  judges; FI attaches them to Claude.
* The exact producer stops self-debugging when the program runs and writes the
  required output, when a repair repeats the previous program, or when the
  attempt cap is reached; the last program is retained. The logs observe up to
  ten repair rounds. Because the byte-exact historical config is unavailable,
  the configured maximum rounds and overall attempt cap remain unknown rather
  than being inferred from current defaults.
* Each program execution was capped at 900 seconds in the exact E1 runner, and
  evaluation ran separately with an 1,800-second cap. The manifest records the
  container path but says its hash was skipped. Backend, CPU/memory limits,
  writable-dataset exceptions, solver maximum tokens, and unspecified solver
  decoding parameters are not recoverable from the retained production
  manifest/logs; `configs/default.yaml` marks each explicitly as `null`.

**Analysis.**
* K = 10, with a cap sweep over 3, 5 and 10; five strata from a
  leave-one-agent-out difficulty estimate.
* Cluster bootstrap over repositories, 10,000 resamples, seed 7. The
  forfeiture test uses 300 within-pair permutations (seed 0 in `--log`).
* Holm correction over the five secondary comparisons.
* Allocation budgets: B = 1, 2, 3 or 5 attempts per pair (primary 3), that
  is B·T attempts over a team's T = 102 tasks (`stage_e3`). The config key
  `budget_ladder` is not read by the code. The `e3` stage's intervals use 300
  repository resamples; Table 3 reports the 4,000-resample intervals of
  `assay_v2_T16.py` (panel A) and `assay_v2_T33.py` (panel B).
* Adaptive policy (Table 3): the cap for pair t is
  max(1, ⌊B·T·w_t / Σ_s w_s⌋) with w_t = 1/max(q̂_t, 0.02). Pairs are served
  round robin. q̂_t is the mean accept rate of the other three agents' ten
  attempts on task t, never the replayed agent's own attempts.
* Best-of-n: stop-and-ship accepts the first attempt with judge score ≥ 50
  (scale 0 to 100, threshold fixed before data collection), cap K = 10.
  Best-of-n ranks attempts by the judge's score. It is matched to
  stop-and-ship's mean expected attempts by mixing the floor and ceiling of
  that mean. For the same-family judge the mean is 3.50, so the mix is
  0.5002 × best-of-3 + 0.4998 × best-of-4. The thresholded variant ships only
  if the top score is ≥ 50 (`e8_per_pair`, `e8_aggregate`).
* Replay draws: each allocation number is one replay of each pair's attempts
  in logged order. The config key `policy_replay_orderings: 20` is not used by
  the code. Results averaged over 200 random within-pair orders are in
  Appendix A.8 (`assay_v2_T16.py`).

**Seeds.**
* Provider sampling is not seed-reproducible, so the logged attempts are the
  unit of reproduction.
* Analysis seeds are fixed in the config and scripts.

## Environment

**Release checks.** Python 3.12.3, NumPy 2.4.4, SciPy 1.17.1, SymPy 1.14.0,
PyYAML 6.0.3 and PyMuPDF 1.28.2, on one core of an Intel Xeon at 2.1 GHz.
The production harness (`assay_metrics.py`, 84 of 84 checks pass) was run
from this release on macOS (arm64) with Python 3.11.2, NumPy 1.26.4,
pandas 2.3.2 and Pillow 12.0.0. From this release, on the shipped
logs, `assay_e11_derive.py` rebuilds the F and FI logs (identical to the
authors' up to the path prefix), and stages `e2`, `e7`, `e8` and
`e4c` on `configs/production/e11FI.yaml` and `e6` on `e11F.yaml` reproduce
every number of the authors' stored result files exactly; `e11` agrees to
within 3e-17.

**The experiments.** API cost and wall clock are reported in the paper
(Sections 5.1 and A.8).
* The E1 manifest records a compute-cluster node (host name withheld),
  `Linux-6.4.0-150600.23.115-default-x86_64-with-glibc2.38`, and Python 3.11.5.
  It does not record the machine/CPU model or package versions. The release
  check environment above is later and must not be presented as the historical
  production environment.

## Use of AI-assisted technologies

This section is the paper's statement on AI-assisted technologies.

Apart from the LLM agents and judges under study, we used generative AI for
drafting and editing, figure layout, and analysis and audit code, and for
help drafting proofs and the calibration study of Appendix A.5.

AI tools: Claude models (Anthropic) and ChatGPT and Codex models (OpenAI),
used directly and through coding-agent tools; the exact model versions were
not recorded. The prompts and conversation records, including those for the
proof and calibration work, were not retained, and none is reconstructed
here.

We did not use generative AI to generate or alter experimental data. The only
synthetic data are the planted logs of Appendix A.5, which are simulated by
code and labeled as such. The authors reviewed all AI-assisted content,
verified all claims, and take full responsibility for the final manuscript.

## Code names for the experiments

The paper names experiments by what they do. File names and printed outputs
keep short codes:

| Code | Name in the paper |
|---|---|
| e1 | logging pass |
| e2 | error rates |
| e3 | allocation replay |
| e4 | forfeiture test |
| e4b | regressivity |
| e4c | yield per attempt |
| e5 | cap sweep and controls |
| e6 | family comparison |
| e7 | trend test |
| e8 | selection comparison |
| e9 | qualitative review |
| e10, e11 | re-judging |

## Code vocabulary

Verifier keys in the logs and code keep an earlier numbering: `v1_executes`,
`v2_schema`, `v4_judge_same_family`, `v5_judge_cross_family` and
`v6_schema_or_cross` are the paper's $v_1$ to $v_5$; the `v3_agreement_*` keys
(agreement between attempts) are logged but not analyzed (Appendix A.6).

Three identifiers in the code keep earlier names:
* `withdrawal_*` is the paper's forfeiture $W_t^{(K)}$;
* `pub` is the clustering unit, a source repository;
* `VLTAModel` is the stop-and-ship model of Section 2.

Comments and printed labels in the production files keep an earlier
numbering of results:
* Theorem 2 is Lemma 3.1.
* Corollary 1 is Proposition 3.2 and Proposition 3.3.
* Theorem 3 is Proposition A.4.
* Proposition 2 is Propositions A.2 and A.3.
* Proposition 3 is the error bound in Proposition A.2.
* Propositions 4 and 4.7 are Proposition A.5.
* Proposition 4.4 is the scope of Appendix A.1.

Labels such as "REDFLAGS M7" or "ledger P1-c" in the Version-2 scripts refer
to internal review notes, which are not included.

## Citation

The BibTeX entry is added here once the arXiv identifier exists.

## License

The code and logs are released under the MIT License (see `LICENSE`).
ScienceAgentBench is not included; its own terms apply to it.
