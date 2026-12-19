#!/usr/bin/env python3
"""Validator for the MLA 2.02 companion artefacts."""
import csv, py_compile, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/ranadhir19/machine-learning-advanced-course"
REQUIRED = ["vae_and_flow.py", "tutorial_exercise.md",
            "generation_requirements.csv", "tutorial_reference_solution.md"]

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
        for needle in ["-1.887", "-1.986", "-2.067", "-2.239", "0.172",
                       "2,502", "7,308", "120,000"]:
            if needle not in text:
                errors.append(f"reference number {needle} missing in tutorial_reference_solution.md")
    csv_path = HERE / "generation_requirements.csv"
    if csv_path.exists():
        rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
        if len(rows) != 4:
            errors.append(f"generation_requirements.csv has {len(rows)} rows, expected 4")
    try:
        py_compile.compile(str(HERE / "vae_and_flow.py"), doraise=True)
    except Exception as e:
        errors.append(f"compile failed vae_and_flow.py: {e}")
    if errors:
        for e in errors: print("FAIL:", e)
        return 1
    print("validate.py: OK - MLA 2.02 artefacts present, compile, repo URL and pass mark stated, reference numbers and requirement table match the pack")
    return 0

if __name__ == "__main__":
    sys.exit(main())
