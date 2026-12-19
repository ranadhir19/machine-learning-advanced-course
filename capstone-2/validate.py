#!/usr/bin/env python3
"""Validator for the Capstone 2 companion artefacts."""
import py_compile, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/ranadhir19/machine-learning-advanced-course"
REQUIRED = ["brief.md", "report_template.md", "rubric.md", "vae_ablation.py"]

def main():
    errors = []
    for rel in REQUIRED:
        p = HERE / rel
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"missing or empty: {rel}")
    for rel in ["brief.md", "report_template.md", "rubric.md"]:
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
        for needle in ["-2.239", "-2.067", "33.5", "0.302", "15.2",
                       "10.635", "0.21", "2,502"]:
            if needle not in text:
                errors.append(f"reference number {needle} missing in brief.md")
    try:
        py_compile.compile(str(HERE / "vae_ablation.py"), doraise=True)
    except Exception as e:
        errors.append(f"compile failed vae_ablation.py: {e}")
    if errors:
        for e in errors: print("FAIL:", e)
        return 1
    print("validate.py: OK - Capstone 2 artefacts present, compile, repo URL and pass mark stated, reference numbers match the pack")
    return 0

if __name__ == "__main__":
    sys.exit(main())
