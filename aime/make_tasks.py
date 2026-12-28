"""Rebuild tasks_main.json (the 619 problems, in run order) from the public AIME 1983-2024 file.

The problem text is not redistributed here. Download AIME_Dataset_1983_2024.csv, for example from the
Hugging Face dataset di-zhang-fdu/AIME_1983_2024, and run
    python3 -P make_tasks.py <path to AIME_Dataset_1983_2024.csv>
"""
import csv
import json
import sys

rows = {r["ID"]: r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))}
ids = json.load(open("task_ids.json"))
tasks = []
for t in ids:
    r = rows[t["id"]]
    assert int(r["Answer"]) == t["answer"], t["id"]
    tasks.append({"id": t["id"], "year": t["year"], "number": t["number"], "question": r["Question"], "answer": t["answer"]})
json.dump(tasks, open("tasks_main.json", "w"))
print(len(tasks), "tasks written to tasks_main.json")
