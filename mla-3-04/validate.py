#!/usr/bin/env python3
"""Validator for the MLA 3.04 companion artefacts."""
import py_compile, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/ranadhir19/machine-learning-advanced-course"
REQUIRED = ["rebuild_key_table.py", "tutorial_exercise.md",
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
    sol = HERE / "tutorial_reference_solution.md"
    if sol.exists():
        text = " ".join(sol.read_text(encoding="utf-8").split())
        for needle in ["528 against 492", "480 both right",
                       "60 both wrong", "48 method only",
                       "12 baseline only", "6.0 points", "0.0129",
                       "3.5 to 8.5 points", "costs 18 cases",
                       "costs 6 cases", "gain of 6 cases",
                       "gain of 13", "interaction is 17 cases",
                       "528, 524 and 531", "range of 7 cases",
                       "rebuild first is the headline itself: 528"]:
            if needle not in text:
                errors.append(f"reference number {needle} missing in tutorial_reference_solution.md")
    try:
        py_compile.compile(str(HERE / "rebuild_key_table.py"), doraise=True)
    except Exception as e:
        errors.append(f"compile failed rebuild_key_table.py: {e}")
    if errors:
        for e in errors: print("FAIL:", e)
        return 1
    print("validate.py: OK - MLA 3.04 artefacts present, compile, repo URL and pass mark stated, reference numbers match the pack")
    return 0

if __name__ == "__main__":
    sys.exit(main())
