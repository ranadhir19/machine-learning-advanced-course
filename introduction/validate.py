#!/usr/bin/env python3
"""Validator for the Introduction companion material."""
import py_compile, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INTRO = ROOT / "introduction"
REPO_URL = "https://github.com/ranadhir19/machine-learning-advanced-course"
REQUIRED = ["README.md", "exercise.md", "bias_variance_check.py"]
PLACEHOLDERS = ["TODO", "TBD", "Lorem ipsum", "REPO LINE TO BE INSERTED", "placeholder text"]

def main():
    errors = []
    for rel in REQUIRED:
        p = INTRO / rel
        if not p.exists():
            errors.append(f"missing: introduction/{rel}")
        elif p.stat().st_size == 0:
            errors.append(f"empty: introduction/{rel}")
    readme = (INTRO / "README.md").read_text(encoding="utf-8") if (INTRO / "README.md").exists() else ""
    if REPO_URL not in readme:
        errors.append("repo URL not found in introduction/README.md")
    for rel in REQUIRED:
        p = INTRO / rel
        if p.exists():
            text = p.read_text(encoding="utf-8", errors="strict")
            for ph in PLACEHOLDERS:
                if ph in text:
                    errors.append(f"placeholder marker {ph!r} in introduction/{rel}")
    for py in INTRO.glob("*.py"):
        if py.name == "validate.py":
            continue
        try:
            py_compile.compile(str(py), doraise=True)
        except Exception as e:
            errors.append(f"compile failed {py.name}: {e}")
    if errors:
        for e in errors: print("FAIL:", e)
        return 1
    print("validate.py: OK — required files non-empty, Python artefacts compile, repo URL correct, no placeholder markers")
    return 0

if __name__ == "__main__":
    sys.exit(main())
