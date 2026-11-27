"""INOS market-intelligence data pipeline — NSE F&O + FII/DII institutional flow.

CEO directive 2026-09-03 ("NSE F&O + FII/DII MARKET-INTELLIGENCE DATA PIPELINE").
DATA INFRASTRUCTURE only — no strategy, no ML, no optimisation, no trading signal.

Deliberately isolated from the research/validator stack: this package imports
nothing from ``research``, ``strategies``, ``backtesting`` or ``execution``, and
nothing in those imports this. It touches no validator policy, no DSR, no
Power/MDE, no Effective-N, no holdout record, no Epoch B evidence.

Layout:
  sources.py      - authoritative source registry + typed SourceFailure / SchemaDriftError
  pit.py          - PIT classification + weakest_raw + assert_pit_safe_for_historical guard
  raw_store.py    - immutable raw storage keyed on the PAYLOAD digest (+ zip-integrity check)
  fetch.py        - HTTP fetchers (bhavcopy zip / participant-OI csv / FII-DII json)
  schema_guard.py - fail-closed header validation BEFORE normalisation (D1)
  contracts.py    - contract identity normalisation (underlying / expiry / month / roll)
  schema.py       - normalised row schemas + column contracts
  normalize.py    - raw bytes -> normalised rows, every row carrying full lineage
  quality.py      - QC checks -> machine-readable report (VALID/WARNING/INVALID/...)
  derived.py      - deterministic derived metrics (basis / OI / front-month-OI-share / flow)
  join.py         - minimal deterministic legacy-F&O -> CM underlying-price join
  coverage.py     - SOURCE_CAPABILITY vs INGESTED_COVERAGE report
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

__version__ = "0.1.0"

#: Everything the pipeline writes lives under here. Raw + normalised + reports
#: are generated-on-disk artifacts (git-ignored); only the code is versioned.
PIPELINE_ROOT: Path = Path(__file__).resolve().parent


def _git_describe() -> str | None:
    """``git describe --always --dirty`` for the repo this package lives in.
    A bare commit-ish means the *tracked* tree matched that commit; a trailing
    ``-dirty`` means tracked files differ. Untracked files do NOT set -dirty -
    that gap is closed by the module hash below."""
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--broken"],
            cwd=PIPELINE_ROOT, capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
        return out or None
    except Exception:  # noqa: BLE001 - version stamping must never raise
        return None


def module_hash() -> str:
    """sha256 over every ``data/market_intel/*.py`` file (name + bytes,
    name-sorted). The reproducibility anchor: it changes on ANY pipeline-code
    change whether or not it is committed or even tracked. Two artifacts with
    the same ``mi:`` prefix were produced by byte-identical pipeline code."""
    h = hashlib.sha256()
    for p in sorted(PIPELINE_ROOT.glob("*.py")):
        h.update(p.name.encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def code_version() -> str:
    """Identity of the code that produced an artifact.

    Format: ``git:<describe>+mi:<12hex>`` (or ``pkg:<ver>+mi:<12hex>`` with no
    git). ``<describe>`` carries a ``-dirty`` suffix when tracked files differ
    from the commit; ``mi:`` fingerprints the pipeline modules exactly, so an
    all-untracked pipeline (nothing committed yet) is still uniquely stamped and
    can never collide with a later committed version. Never raises."""
    mi = module_hash()[:12]
    g = _git_describe()
    return f"git:{g}+mi:{mi}" if g else f"pkg:{__version__}+mi:{mi}"
