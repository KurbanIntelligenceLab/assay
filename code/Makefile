# ASSAY supplement. `make help` lists targets. Nothing here fabricates a result.
# Paths in the production configs are relative to the supplement root, so every
# target that reads a config runs from there (cd ..).
CFG    ?= configs/production/e11FI.yaml
CFG_E1 ?= configs/production/default.yaml
PY     ?= python3
PDF    ?= ../paper.pdf
STAGES  = e2 e4 e4b e3 e4c e5 e4table e6 e6nf e7 e8 robust89 e9 holm

.PHONY: help check pilot e1 analyze v2 figures
help:
	@echo "check    planted-log harness of the production code (84 checks, no model calls, free)"
	@echo "pilot    power/MDE check for YOUR task count BEFORE paying for a logging pass"
	@echo "e1       logging pass  [EXPENSIVE, needs AgentAdapter implemented]"
	@echo "analyze  every production stage, in the production order, from the attempt logs"
	@echo "         (needs results/attempts.jsonl, e1_manifest.json, e9_judge_views.json, e11_rejudge.jsonl)"
	@echo "v2       the Version-2 analyses (T10-T17, T32-T34) and the paper's Figures 3 and 4, after analyze"
	@echo "figures  recompute every value drawn in Figures 1 and 2; audit the built paper PDF (PDF=..., needs pymupdf)"

check:
	$(PY) assay_metrics.py

pilot:
	@$(PY) -c "import assay_metrics as m, numpy as np, sys; \
	p=np.clip(np.random.default_rng(0).beta(1.3,4.0,408),0.01,0.95); \
	r=m.e4_null_calibration(p,0.85,[0.03,0.08,0.15,0.30,0.45,0.60],10,5,n_sim=120,seed=4); \
	print('minimum detectable paired difference (80% power):', round(r['mde_paired_diff_80pct'],4)); \
	print('null mean',round(r['paired_diff_null_mean'],4),'-> compare against THIS, not 0'); \
	print('\\nIf your task set is much smaller than 408 (agent,task) pairs, rerun'); \
	print('this with your real count before spending anything on a logging pass.')"

e1:
	cd .. && $(PY) code/assay_e1_logging.py --config $(CFG_E1)

# The production sequence: derive the E11 logs (F, FI), run every stage on the
# logging-pass log (plus the E11 cross-condition stage), then E2-E9, robust89
# and Holm on the two derived logs. Writes results/, results_e11F/, results_e11FI/.
analyze:
	cd .. && $(PY) code/assay_e11_derive.py --config $(CFG_E1) --cond F
	cd .. && $(PY) code/assay_e11_derive.py --config $(CFG_E1) --cond FI
	cd .. && for st in $(STAGES) e11; do $(PY) code/assay_pipeline.py --config $(CFG_E1) --stage $$st || exit 1; done
	cd .. && for c in e11FI e11F; do for st in $(STAGES); do \
	  $(PY) code/assay_pipeline.py --config configs/production/$$c.yaml --stage $$st || exit 1; done; done

# The Version-2 scripts in dependency order (T32 needs T14 and T16; the figure
# scripts need stage e2 and T14). Writes results_v2/.
v2:
	cd .. && for t in T10 T12 T13 T13_summary T14 T15 T16 T17 T32 T33 T34; do $(PY) code/assay_v2_$$t.py || exit 1; done
	cd .. && $(PY) code/assay_fig_scaffold.py && $(PY) code/assay_fig_strata.py

figures:
	$(PY) assay_verify_figures.py --pdf $(PDF)
