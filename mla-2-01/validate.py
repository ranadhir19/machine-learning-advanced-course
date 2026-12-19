#!/usr/bin/env python3
"""Validator for the MLA 2.01 companion artefacts."""
import csv, py_compile, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/ranadhir19/machine-learning-advanced-course"
REQUIRED = ["transformer_from_scratch.py", "tutorial_exercise.md",
            "attention_bills.csv", "tutorial_reference_solution.md"]

def main():
    errors = []
    for rel in REQUIRED:
        p = HERE / rel
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"missing or empty: {rel}")
    for rel in ["tutorial_exercise.md", "tutorial_reference_solution.md"]:
        p = HERE / rel
        if p.exists() and REPO_URL not in p.read_text(encoding="utf-8"):
            errors.append(f"repo URL missing in {rel}")
    ex = HERE / "tutorial_exercise.md"
    if ex.exists() and "Pass mark: 70" not in ex.read_text(encoding="utf-8"):
        errors.append("pass mark not stated in tutorial_exercise.md")
    sol = HERE / "tutorial_reference_solution.md"
    if sol.exists():
        text = sol.read_text(encoding="utf-8")
        for needle in ["262,144", "1,073,741,824", "16,777,216",
                       "67,108,864", "268,435,456"]:
            if needle not in text:
                errors.append(f"reference number {needle} missing in tutorial_reference_solution.md")
    csv_path = HERE / "attention_bills.csv"
    if csv_path.exists():
        rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
        if len(rows) != 8:
            errors.append(f"attention_bills.csv has {len(rows)} rows, expected 8")
        for row in rows:
            entries = int(row["score_entries_per_head"])
            if int(row["score_bytes_per_head"]) != 2 * entries:
                errors.append(f"byte figure inconsistent in row {row['brief']}/{row['configuration']}")
            if int(row["score_bytes_8_heads"]) != 16 * entries:
                errors.append(f"8-head figure inconsistent in row {row['brief']}/{row['configuration']}")
    try:
        py_compile.compile(str(HERE / "transformer_from_scratch.py"), doraise=True)
    except Exception as e:
        errors.append(f"compile failed transformer_from_scratch.py: {e}")
    if errors:
        for e in errors: print("FAIL:", e)
        return 1
    print("validate.py: OK - MLA 2.01 artefacts present, compile, repo URL and pass mark stated, reference numbers and bill table match the pack")
    return 0

if __name__ == "__main__":
    sys.exit(main())
