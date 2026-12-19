#!/usr/bin/env python3
"""Validator for the MLA 2.03 companion artefacts."""
import csv, py_compile, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/ranadhir19/machine-learning-advanced-course"
REQUIRED = ["gan_and_diffusion.py", "tutorial_exercise.md",
            "sample_grids.csv", "tutorial_reference_solution.md"]
EXPECTED_COUNTS = {1: [306, 294, 0], 2: [205, 207, 188],
                   3: [190, 205, 205], 4: [198, 204, 198]}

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
        for needle in ["306, 294, 0", "205, 207, 188", "190, 205, 205",
                       "198, 204, 198", "-1.887", "-1.634", "0.363",
                       "0.229", "28.0 percent", "13.5 percent"]:
            if needle not in text:
                errors.append(f"reference number {needle} missing in tutorial_reference_solution.md")
    csv_path = HERE / "sample_grids.csv"
    if csv_path.exists():
        rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
        if len(rows) != 2400:
            errors.append(f"sample_grids.csv has {len(rows)} rows, expected 2400")
        for grid, want in EXPECTED_COUNTS.items():
            got = [0, 0, 0]
            n = 0
            for r in rows:
                if int(r["grid"]) == grid:
                    got[int(r["component_nearest_centre"]) - 1] += 1
                    n += 1
            if n != 600:
                errors.append(f"grid {grid} has {n} samples, expected 600")
            if got != want:
                errors.append(f"grid {grid} nearest-centre counts {got}, expected {want}")
    try:
        py_compile.compile(str(HERE / "gan_and_diffusion.py"), doraise=True)
    except Exception as e:
        errors.append(f"compile failed gan_and_diffusion.py: {e}")
    if errors:
        for e in errors: print("FAIL:", e)
        return 1
    print("validate.py: OK - MLA 2.03 artefacts present, compile, repo URL and pass mark stated, grid counts and reference numbers match the pack")
    return 0

if __name__ == "__main__":
    sys.exit(main())
