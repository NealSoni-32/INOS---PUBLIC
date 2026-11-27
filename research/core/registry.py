"""Check registration and discovery, shared by every gate.

Adding a check to any gate = adding one file to research/checks/ with a
run(context) function decorated @register_check(...). discover_checks()
finds it automatically via pkgutil — no manual list, no runner change.
"""
from __future__ import annotations

import importlib
import pkgutil
import sys
from dataclasses import dataclass
from typing import Callable, Union

from research.core.models import CheckContext, CheckResult, CrossCheckContext

CheckFn = Callable[[Union[CheckContext, CrossCheckContext]], CheckResult]

_VALID_SCOPES = ("single", "cross")


@dataclass(frozen=True)
class RegisteredCheck:
    """A check as known to the registry, before it's run."""

    id: str
    name: str
    category: str
    scope: str
    fn: CheckFn


_REGISTRY: dict[str, RegisteredCheck] = {}


def register_check(id: str, name: str, category: str, scope: str = "single") -> Callable[[CheckFn], CheckFn]:
    """Decorator: register a check module's run() function.

    Args:
        id: Stable ID, e.g. "DATA_003". Must be unique across all gates.
        name: Human-readable name.
        category: Grouping label, e.g. "data_quality".
        scope: "single" (per symbol/timeframe) or "cross" (all datasets at once).

    Returns:
        The decorator.

    Raises:
        ValueError: On an invalid scope or a duplicate id.
    """
    if scope not in _VALID_SCOPES:
        raise ValueError(f"scope must be one of {_VALID_SCOPES}, got {scope!r}.")

    def decorator(fn: CheckFn) -> CheckFn:
        if id in _REGISTRY:
            raise ValueError(
                f"Duplicate check id '{id}' (already registered by "
                f"{_REGISTRY[id].fn.__module__}.{_REGISTRY[id].fn.__name__})."
            )
        _REGISTRY[id] = RegisteredCheck(id=id, name=name, category=category, scope=scope, fn=fn)
        return fn

    return decorator


def discover_checks(package_name: str = "research.checks") -> dict[str, RegisteredCheck]:
    """Import every module in ``package_name`` (triggering @register_check) and return the registry.

    Args:
        package_name: Dotted path to the package to scan. Defaults to Gate 0's
            checks package; a future gate reuses this with the same package
            (checks are shared, namespaced by ID prefix) or its own package.

    Returns:
        A snapshot of the registered checks whose module lives under
        ``package_name`` - the registry itself is process-global and shared
        by every gate, so scanning one gate's package must not hand back
        another gate's checks.
    """
    package = importlib.import_module(package_name)
    for _, module_name, _ in pkgutil.iter_modules(package.__path__, prefix=f"{package_name}."):
        module = sys.modules.get(module_name)
        if module is not None:
            # Plain import_module() is a cache-hit no-op for an already-imported
            # module, so it would never re-run @register_check. That breaks
            # discover_checks() if _REGISTRY was cleared (e.g. by a test's
            # _reset_registry_for_tests()) after this module was first imported.
            # Drop this module's stale entries and reload it so its checks
            # re-register, regardless of prior process/registry state.
            for stale_id in [cid for cid, rc in _REGISTRY.items() if rc.fn.__module__ == module_name]:
                del _REGISTRY[stale_id]
            importlib.reload(module)
        else:
            importlib.import_module(module_name)
    return {cid: rc for cid, rc in _REGISTRY.items() if rc.fn.__module__.startswith(package_name)}


def _reset_registry_for_tests() -> None:
    """Test-only: clear the registry so tests can register throwaway checks."""
    _REGISTRY.clear()
