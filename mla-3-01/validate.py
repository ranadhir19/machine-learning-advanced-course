#!/usr/bin/env python3
"""Validator for the MLA 3.01 companion artefacts."""
import py_compile, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/ranadhir19/machine-learning-advanced-course"
REQUIRED = ["gnn_from_scratch.py", "tutorial_exercise.md",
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
        for needle in ["8.1", "4,860", "1,200", "78 percent",
                       "600 / 240 / 360", "4.2", "210,000", "50,000",
                       "200", "18 percent", "15,300", "850",
                       "19 bonds", "680 / 85 / 85", "7,500",
                       "3,000", "REFUSED"]:
            if needle not in text:
                errors.append(f"reference number {needle} missing in tutorial_reference_solution.md")
    try:
        py_compile.compile(str(HERE / "gnn_from_scratch.py"), doraise=True)
    except Exception as e:
        errors.append(f"compile failed gnn_from_scratch.py: {e}")
    if errors:
        for e in errors: print("FAIL:", e)
        return 1
    print("validate.py: OK - MLA 3.01 artefacts present, compile, repo URL and pass mark stated, reference numbers match the pack")
    return 0

if __name__ == "__main__":
    sys.exit(main())
