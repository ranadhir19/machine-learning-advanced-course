#!/usr/bin/env python3
"""Validator for the MLA 2.04 companion artefacts."""
import py_compile, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/ranadhir19/machine-learning-advanced-course"
REQUIRED = ["qlearning_and_policy_gradient.py", "tutorial_exercise.md",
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
        text = sol.read_text(encoding="utf-8")
        for needle in ["12,672", "76,032", "3,444", "17,220", "3,960",
                       "194", "240 / 220 / 180", "230 / 202 / 155",
                       "REFUSED"]:
            if needle not in text:
                errors.append(f"reference number {needle} missing in tutorial_reference_solution.md")
    try:
        py_compile.compile(str(HERE / "qlearning_and_policy_gradient.py"), doraise=True)
    except Exception as e:
        errors.append(f"compile failed qlearning_and_policy_gradient.py: {e}")
    if errors:
        for e in errors: print("FAIL:", e)
        return 1
    print("validate.py: OK - MLA 2.04 artefacts present, compile, repo URL and pass mark stated, reference numbers match the pack")
    return 0

if __name__ == "__main__":
    sys.exit(main())
