"""Runtime-only registration of validator-assurance control strategies.

``register_controls()`` adds the control classes to
``strategies.factory.STRATEGY_REGISTRY`` **for the duration of a ``with`` block
only**, mutating the real dict in place (so every module that already holds a
reference to it sees the controls while the block runs) and restoring it
**byte-for-byte** on exit - success or exception. Controls are never
permanently registered and never appear in ``available_strategies()`` once the
block ends.

Bound by pre-registration v3 (Decision - Validator Assurance Results, hash
0da9e7a0...).
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from strategies.base_strategy import BaseStrategy


@contextmanager
def register_controls(mapping: dict[str, type[BaseStrategy]]) -> Iterator[None]:
    """Temporarily add ``mapping`` (name -> control class) to the factory registry.

    Args:
        mapping: Control strategy names to classes. Names must not collide with
            any already-registered real strategy.

    Raises:
        ValueError: If any name in ``mapping`` is already in the registry.
    """
    import strategies.factory as factory

    reg = factory.STRATEGY_REGISTRY
    collision = sorted(set(mapping) & set(reg))
    if collision:
        raise ValueError(
            f"validation control name(s) collide with real strategies: {collision}"
        )
    snapshot = dict(reg)
    reg_id = id(reg)
    try:
        reg.update(mapping)
        yield
    finally:
        reg.clear()
        reg.update(snapshot)
    # Post-restore invariants (outside finally so a restore failure surfaces).
    if id(factory.STRATEGY_REGISTRY) != reg_id or factory.STRATEGY_REGISTRY != snapshot:
        raise RuntimeError("STRATEGY_REGISTRY was not restored byte-for-byte after register_controls().")
