#!/usr/bin/env python3
"""Validator for the Capstone 1 companion artefacts."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/ranadhir19/machine-learning-advanced-course"
REQUIRED = ["brief.md", "report_template.md", "rubric.md"]

def main():
    errors = []
    for rel in REQUIRED:
        p = HERE / rel
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"missing or empty: {rel}")
    for rel in REQUIRED:
        p = HERE / rel
        if p.exists() and REPO_URL not in p.read_text(encoding="utf-8"):
            errors.append(f"repo URL missing in {rel}")
    for rel in ["brief.md", "rubric.md"]:
        p = HERE / rel
        if p.exists() and "Pass mark: 70" not in p.read_text(encoding="utf-8"):
            errors.append(f"pass mark not stated in {rel}")
    brief = HERE / "brief.md"
    if brief.exists():
        text = brief.read_text(encoding="utf-8")
        for needle in ["0.408", "0.071", "4.439", "27", "11", "57",
                       "16.828", "16.200", "0.628", "28 percent",
                       "20261213", "20261214"]:
            if needle not in text:
                errors.append(f"reference number {needle} missing in brief.md")
    if errors:
        for e in errors: print("FAIL:", e)
        return 1
    print("validate.py: OK - Capstone 1 artefacts present, repo URL and pass mark stated, reference numbers match the pack")
    return 0

if __name__ == "__main__":
    sys.exit(main())
