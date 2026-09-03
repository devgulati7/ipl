"""Shared configuration + determinism helpers (R6).

Nothing in this project creates an RNG without going through ``seed_everything``
or ``rng_from``. Same seed + same data + same code => identical numbers.
"""
from __future__ import annotations

import hashlib
import os
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "base.yaml"


def load_config(path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Load base.yaml (or an override path) into a plain dict."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_config_path"] = str(cfg_path)
    return cfg


def load_yaml(name: str) -> dict[str, Any]:
    """Load a mapping file from configs/ by bare name (e.g. 'team_aliases')."""
    with open(REPO_ROOT / "configs" / f"{name}.yaml", "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def seed_everything(seed: int) -> None:
    """Seed every RNG this project can reach."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def _stable_hash(value: Any) -> int:
    """Process-independent hash (Python's built-in hash() is salted per run,
    which would break R6). Returns a 32-bit int."""
    digest = hashlib.blake2b(repr(value).encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big")


def rng_from(seed: int, *salt: Any) -> np.random.Generator:
    """A fresh, independent Generator derived from the global seed plus a salt.

    Use this for per-component streams (simulator, bootstrap) so components stay
    reproducible in isolation regardless of call order — and identical across
    processes (R6).
    """
    entropy = [int(seed), *[_stable_hash(s) for s in salt]]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def new_run_id(prefix: str = "run") -> str:
    """Sortable run id: run-YYYYMMDDTHHMMSSZ."""
    return f"{prefix}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"


@dataclass(frozen=True)
class Paths:
    """Resolved absolute paths from the config's ``paths`` block."""

    raw: Path
    interim: Path
    processed: Path
    lockbox: Path
    champion: Path
    runs: Path
    ledger: Path
    predictions: Path

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "Paths":
        p = cfg["paths"]
        return cls(**{k: (REPO_ROOT / v) for k, v in p.items()})
