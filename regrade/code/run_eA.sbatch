#!/bin/bash
#SBATCH --job-name=assay-eA
#SBATCH --account=<account>
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=<project_root>/rebuttal_eA/out/slurm_%j.out
# E-A rebuttal re-grade: the benchmark's figure prompt, 3 samples per figure, three non-GPT-4o graders
# plus a GPT-4o test-retest subset. API calls only (OpenRouter); runs next to the archived figures.
set -euo pipefail
module load python/gpu/3.11.5
cd <project_root>/rebuttal_eA
export EA_LOG=<project_root>/rebuttal_eA/attempts_FI.jsonl
export EA_GOLD=<project_root>/benchmark/eval_programs/gold_results
export EA_PRED=<project_root>/results/artifacts
export EA_GRADER_SRC=<project_root>/code/assay_sab_grader.py
python3 -P regrade.py --grader google/gemini-3.8-flash --provider google-ai-studio/flex --reasoning low --samples 3 --workers 48 --budget 12 > out/run_gemini.log 2>&1 &
python3 -P regrade.py --grader qwen/qwen3.8-flash --provider alibaba --samples 3 --workers 48 --budget 6 > out/run_qwen.log 2>&1 &
python3 -P regrade.py --grader openai/gpt-5.6-luna --provider openai --reasoning minimal --no-temp --samples 3 --workers 48 --budget 14 > out/run_luna.log 2>&1 &
python3 -P regrade.py --grader openai/gpt-4o-2024-05-13 --provider azure --samples 3 --workers 24 --budget 8 --subset gpt4o_retest_keys.txt --tag retest > out/run_gpt4o_retest.log 2>&1 &
wait
