"""Merge the per-analysis JSON files into results.json."""
import json
import platform

import numpy as np

OUT = "<repo_root>/analyses/free_labels_e12"
res = {"environment": {"python": platform.python_version(), "numpy": np.__version__},
       "scripts": {"sanity": "sanity.py", "A_passmark": "passmark.py", "B_noise": "noise_magnitudes.py",
                   "C_e12": "e12_forecast.py", "D_small": "small_checks.py"}}
for k, f in (("sanity", "sanity.json"), ("A_passmark", "passmark_results.json"),
             ("B_noise", "noise_results.json"), ("C_e12", "e12_results.json"),
             ("D_small_checks", "small_checks_results.json")):
    res[k] = json.load(open(f"{OUT}/{f}"))
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)
print("wrote results.json", {k: len(json.dumps(v)) for k, v in res.items()})
