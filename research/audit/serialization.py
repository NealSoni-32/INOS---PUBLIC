"""Generic dataclass-tree deserialization for StrategyEvidence, so
reclassify can read a stored evidence.json without re-running the engine.
Every evidence dataclass is a plain composition of other dataclasses,
lists of dataclasses, and primitives - one recursive walk handles all of
them, rather than 16 hand-written from_dict mirrors of the same pattern.
"""
from __future__ import annotations

import dataclasses
import types
import typing
from typing import Any

from research.audit.models import StrategyEvidence


def evidence_from_dict(data: dict[str, Any]) -> StrategyEvidence:
    """Reconstruct a StrategyEvidence from its dict form (e.g. json.load of evidence.json)."""
    return _rebuild(data, StrategyEvidence)


def _rebuild(data: Any, target_type: Any) -> Any:
    if dataclasses.is_dataclass(target_type):
        hints = typing.get_type_hints(target_type)
        kwargs = {
            field.name: _rebuild(data[field.name], hints[field.name])
            for field in dataclasses.fields(target_type)
        }
        return target_type(**kwargs)

    origin = typing.get_origin(target_type)
    if origin is list:
        (item_type,) = typing.get_args(target_type)
        return [_rebuild(item, item_type) for item in data]
    if origin is typing.Union or origin is types.UnionType:
        non_none = [t for t in typing.get_args(target_type) if t is not type(None)]
        if data is None:
            return None
        return _rebuild(data, non_none[0])

    return data  # dict[str, Any], str, float, int, bool - already the right shape
