"""Provenance constants stamped into every research artifact.

Three distinct versions, never conflated: RESEARCH_VERSION tracks the
overall research pipeline, GATE0_VERSION this specific gate's check
semantics, FRAMEWORK_VERSION the core/ plumbing (models/registry/runner/
reporter). Bump whichever actually changed.
"""
from __future__ import annotations

from typing import Final

RESEARCH_VERSION: Final[str] = "0.1.0"
GATE0_VERSION: Final[str] = "0.1.0"
FRAMEWORK_VERSION: Final[str] = "0.1.0"

#: gate_id -> version, looked up by the runner. A future Gate 1 adds its own
#: entry here (a config-level change) — runner.py never needs editing.
GATE_VERSIONS: Final[dict[str, str]] = {"gate0": GATE0_VERSION}
