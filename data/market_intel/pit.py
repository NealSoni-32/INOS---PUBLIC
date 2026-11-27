"""Point-in-time (PIT) classification for market-intelligence datasets.

CEO directive 2026-09-03, §3. Every dataset is classified by *when a strategy
could first have known the observation for trading date D*, and whether the
published value is later revised. Nothing may be silently labelled PIT-safe.
"""
from __future__ import annotations

from collections.abc import Iterable
from enum import Enum


class PITClass(str, Enum):
    #: Final EOD file, published after the close of trading date D, not
    #: subsequently revised. Usable for a decision on D+1 (or intraday on D
    #: only if the retrieval timestamp proves availability before the
    #: decision, which for an EOD file it never does). Record the publication
    #: lag explicitly.
    PIT_SAFE_T0_EOD = "PIT_SAFE_T0_EOD"

    #: Published for D but *revised* on a later date (e.g. provisional -> final
    #: FII/DII cash figures at T+1). The value captured on D is a point-in-
    #: time estimate; the final value is a *different* observation. Both must
    #: be retained with distinct effective dates.
    PIT_UNCERTAIN = "PIT_UNCERTAIN"

    #: Publication timestamp cannot be established from the source at all.
    #: Treated as unusable for PIT-sensitive research until resolved.
    PIT_UNKNOWN = "PIT_UNKNOWN"

    #: A derived dataset; its PIT class is the *weakest* of its inputs'.
    PIT_DERIVED = "PIT_DERIVED"


#: NSE publishes the daily F&O / CM bhavcopy and the participant-wise OI file
#: after market close (~18:00-20:00 IST) for that trading date. Historical
#: files are immutable once posted. Documented lag, in hours after the close.
NSE_EOD_PUBLICATION_LAG_HOURS: float = 4.0

#: NSE market close, IST.
NSE_MARKET_CLOSE_IST = "15:30"


_ORDER = {
    PITClass.PIT_SAFE_T0_EOD: 3,
    PITClass.PIT_DERIVED: 3,
    PITClass.PIT_UNCERTAIN: 2,
    PITClass.PIT_UNKNOWN: 1,
}


def weakest(*classes: PITClass) -> PITClass:
    """The FORMAL PIT class a derived dataset inherits: ``PIT_DERIVED`` unless an
    input was ``PIT_UNKNOWN`` (then ``PIT_UNKNOWN``).
    Order (strong -> weak): PIT_SAFE_T0_EOD > PIT_UNCERTAIN > PIT_UNKNOWN."""
    if not classes:
        return PITClass.PIT_UNKNOWN
    worst = min(classes, key=lambda c: _ORDER.get(c, 1))
    return PITClass.PIT_UNKNOWN if _ORDER.get(worst, 1) == 1 else PITClass.PIT_DERIVED


class PITQuarantineError(RuntimeError):
    """Raised when data that is not ``PIT_SAFE_T0_EOD`` is about to enter
    historical alpha research / a training-window backtest."""


def pit_classes_of(records: Iterable) -> set[str]:
    """Pull the PIT class string from a mix of records (``src_pit_class`` or
    ``pit_class`` keys), :class:`PITClass` values, or bare strings."""
    out: set[str] = set()
    for r in records:
        if isinstance(r, PITClass):
            out.add(r.value)
        elif isinstance(r, str):
            out.add(r)
        elif isinstance(r, dict):
            v = r.get("src_pit_class") or r.get("pit_class")
            if v:
                out.add(v.value if isinstance(v, PITClass) else str(v))
    return out


def assert_pit_safe_for_historical(records: Iterable, *, context: str = "") -> None:
    """Fail-closed boundary guard. Raise :class:`PITQuarantineError` unless
    EVERY class present is ``PIT_SAFE_T0_EOD``. Call this wherever a
    market-intel dataset would be consumed by historical alpha validation or a
    training-window backtest. The FII/DII cash provisional series
    (``PIT_UNCERTAIN``) and anything derived from it can never pass - it stays
    a forward-only, quarantined series."""
    present = pit_classes_of(records)
    bad = sorted(present - {PITClass.PIT_SAFE_T0_EOD.value})
    if bad:
        raise PITQuarantineError(
            f"{context or 'dataset'} carries non-PIT-safe class(es) {bad} - refused for "
            "historical research. PIT_UNCERTAIN (e.g. FII/DII cash provisional) must not be "
            "consumed as if it were PIT_SAFE_T0_EOD. The safe historical participant-OI "
            "dataset is separate and unaffected."
        )


def weakest_raw(*class_strings: str) -> PITClass:
    """The literally weakest *input* class, NOT collapsed to PIT_DERIVED - this
    is the one a consumer needs to answer "is this safe for PIT-sensitive
    historical research?". A derived metric that touched any PIT_UNCERTAIN
    source stays PIT_UNCERTAIN here (``weakest`` would hide that as PIT_DERIVED).
    Unrecognised / missing input -> PIT_UNKNOWN."""
    classes = []
    for s in class_strings:
        try:
            classes.append(PITClass(s))
        except ValueError:
            classes.append(PITClass.PIT_UNKNOWN)
    if not classes:
        return PITClass.PIT_UNKNOWN
    return min(classes, key=lambda c: _ORDER.get(c, 1))
