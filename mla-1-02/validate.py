#!/usr/bin/env python3
"""Validator for the MLA 1.02 companion artefacts."""
import csv, py_compile, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/ranadhir19/machine-learning-advanced-course"
REQUIRED = ["optimiser_trajectories.py", "tutorial_exercise.md", "training_traces.csv",
            "tutorial_reference_solution.md"]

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
        py_compile.compile(str(HERE / "optimiser_trajectories.py"), doraise=True)
    except Exception as e:
        errors.append(f"compile failed optimiser_trajectories.py: {e}")
    csv_path = HERE / "training_traces.csv"
    if csv_path.exists():
        rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
        counts = {}
        for r in rows:
            counts[r["run"]] = counts.get(r["run"], 0) + 1
        if counts != {"One": 9, "Two": 7, "Three": 20}:
            errors.append(f"training_traces.csv row counts {counts}, expected One 9 / Two 7 / Three 20")
        one = [float(r["loss"]) for r in rows if r["run"] == "One"]
        if one and abs(one[-1] / one[0] - 6.19) > 0.01:
            errors.append(f"Run One total growth {one[-1]/one[0]:.3f} != 6.19")
        three = [float(r["loss"]) for r in rows if r["run"] == "Three"]
        if len(three) == 20:
            last = three[10:]
            mean = sum(last) / len(last)
            if abs(mean - 1.047) > 1e-9:
                errors.append(f"Run Three last-ten mean {mean} != 1.047")
    if errors:
        for e in errors: print("FAIL:", e)
        return 1
    print("validate.py: OK - MLA 1.02 artefacts present, compile, repo URL and pass mark stated, trace tables match the pack numbers")
    return 0

if __name__ == "__main__":
    sys.exit(main())
