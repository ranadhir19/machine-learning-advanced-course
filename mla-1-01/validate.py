#!/usr/bin/env python3
"""Validator for the MLA 1.01 companion artefacts."""
import csv, py_compile, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/ranadhir19/machine-learning-advanced-course"
REQUIRED = ["capacity_sweep.py", "tutorial_exercise.md", "learning_curves.csv",
            "tutorial_reference_solution.md"]
EXPECTED_FINAL_GAP = {"One": 0.010, "Two": 0.140, "Three": 0.008, "Four": 0.080}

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
    try:
        py_compile.compile(str(HERE / "capacity_sweep.py"), doraise=True)
    except Exception as e:
        errors.append(f"compile failed capacity_sweep.py: {e}")
    csv_path = HERE / "learning_curves.csv"
    if csv_path.exists():
        rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
        if len(rows) != 20:
            errors.append(f"learning_curves.csv has {len(rows)} data rows, expected 20")
        for curve, gap in EXPECTED_FINAL_GAP.items():
            last = [r for r in rows if r["curve"] == curve and r["train_size"] == "800"]
            if not last:
                errors.append(f"no 800-row for curve {curve}")
            else:
                got = round(float(last[0]["validation_error"]) - float(last[0]["train_error"]), 3)
                if abs(got - gap) > 1e-9:
                    errors.append(f"curve {curve} final gap {got} != {gap}")
    if errors:
        for e in errors: print("FAIL:", e)
        return 1
    print("validate.py: OK - MLA 1.01 artefacts present, compile, repo URL and pass mark stated, curve gaps match the pack tables")
    return 0

if __name__ == "__main__":
    sys.exit(main())
