#!/usr/bin/env python3
"""Validator for the MLA 3.02 companion artefacts."""
import py_compile, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/ranadhir19/machine-learning-advanced-course"
REQUIRED = ["naive_vs_adjusted.py", "tutorial_exercise.md",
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
        for needle in ["176 of 200", "656 of 800", "416 of 800",
                       "92 of 200", "59.2 percent", "74.8 percent",
                       "15.6", "70 against 64", "144 of 600",
                       "60 of 200", "12 of 200", "72 of 600",
                       "19.5 percent", "16.5 percent",
                       "15 against 21", "62 percent", "50 percent",
                       "71 percent", "70 percent", "6.5",
                       "300 high risk", "12 failures, 4 percent",
                       "14 failures, 2 percent", "REFUSED"]:
            if needle not in text:
                errors.append(f"reference number {needle} missing in tutorial_reference_solution.md")
    try:
        py_compile.compile(str(HERE / "naive_vs_adjusted.py"), doraise=True)
    except Exception as e:
        errors.append(f"compile failed naive_vs_adjusted.py: {e}")
    if errors:
        for e in errors: print("FAIL:", e)
        return 1
    print("validate.py: OK - MLA 3.02 artefacts present, compile, repo URL and pass mark stated, reference numbers match the pack")
    return 0

if __name__ == "__main__":
    sys.exit(main())
