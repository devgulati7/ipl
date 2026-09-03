#!/usr/bin/env python
"""Cross-platform task runner — `make` is not available on this Windows box.

    python make.py test        # run the full test suite (R6, R1 gates)
    python make.py eval        # run the evaluation harness, print the scorecard
    python make.py scorecard   # report over logged live predictions
    python make.py ingest      # raw -> interim
    python make.py lint        # byte-compile every module
    python make.py clean       # remove caches and run outputs

The Makefile mirrors these targets for environments that do have make.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def _run(*args: str) -> int:
    print("+", " ".join(args))
    return subprocess.call(args, cwd=ROOT)


def test() -> int:
    return _run(PY, "-m", "pytest")


def evaluate() -> int:
    return _run(PY, "-m", "src.evaluate")


def scorecard() -> int:
    return _run(PY, "-m", "src.update", "--scorecard")


def ingest() -> int:
    return _run(PY, "-m", "src.ingest")


def lint() -> int:
    return _run(PY, "-m", "compileall", "-q", "src", "tests")


def clean() -> int:
    import shutil
    for pat in ["**/__pycache__", ".pytest_cache"]:
        for p in ROOT.glob(pat):
            shutil.rmtree(p, ignore_errors=True)
    for p in (ROOT / "experiments" / "runs").glob("run-*"):
        shutil.rmtree(p, ignore_errors=True)
    print("cleaned")
    return 0


TARGETS = {
    "test": test, "eval": evaluate, "scorecard": scorecard,
    "ingest": ingest, "lint": lint, "clean": clean,
}


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in TARGETS:
        print(__doc__)
        print("targets:", ", ".join(TARGETS))
        return 1 if argv else 0
    return TARGETS[argv[0]]()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
