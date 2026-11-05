"""Time selection and temporal grouping for zonal time series.

Both front ends (``/timeseries/statistics`` and ``/openeo/result``) express
time the same way, as a `TimeSelection`, and group time steps with the same
`Period` names. They differ only in how the end of a range is treated:
the REST endpoint follows xarray slicing (inclusive end), openEO's
``filter_temporal`` excludes the end. That is a field here, not two
implementations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
import xarray as xr

from titiler.multidim.timeseries.errors import TimeseriesInputError

Period = Literal["day", "month", "year"]

# strftime formats; these are also openEO's aggregate_temporal_period labels
PERIOD_LABEL_FORMATS: dict[str, str] = {
    "day": "%Y-%m-%d",
    "month": "%Y-%m",
    "year": "%Y",
}


@dataclass(frozen=True)
class TimeSelection:
    """Which time steps to read.

    Attributes:
        start: Lower bound (inclusive), or None for unbounded.
        end: Upper bound, or None for unbounded.
        end_inclusive: Whether `end` itself is selected.
        steps: Specific time steps, matched to the nearest available step.
            Mutually exclusive with start/end.
    """

    start: str | None = None
    end: str | None = None
    end_inclusive: bool = True
    steps: Sequence[str] | None = field(default=None)

    def __post_init__(self):
        """Reject a range combined with explicit steps."""
        if self.steps and (self.start is not None or self.end is not None):
            raise TimeseriesInputError(
                "time steps cannot be combined with a time range"
            )

    @classmethod
    def from_interval(cls, interval: str | None, steps: Sequence[str] | None = None):
        """Parse ``start/end``, ``start/..`` or ``../end`` (inclusive end)."""
        if not interval:
            return cls(steps=steps or None)
        parts = interval.split("/")
        if len(parts) != 2:
            raise TimeseriesInputError(
                f"invalid time range {interval!r}: expected 'start/end'"
            )
        start, end = (None if p in ("", "..") else p for p in parts)
        return cls(start=start, end=end, steps=steps or None)


def _parse_label(index: pd.Index, value: str) -> Any:
    """Parse a user-provided time label into the index's own type."""
    try:
        if isinstance(index, pd.DatetimeIndex):
            ts = pd.Timestamp(value)
            if ts.tzinfo is not None:
                ts = ts.tz_convert("UTC").tz_localize(None)
            return ts
        if isinstance(index, xr.CFTimeIndex):
            ts = pd.Timestamp(value)
            date_type = type(index[0])
            return date_type(ts.year, ts.month, ts.day, ts.hour, ts.minute, ts.second)
        if np.issubdtype(index.dtype, np.number):
            return index.dtype.type(value)
    except (ValueError, TypeError) as e:
        raise TimeseriesInputError(f"invalid time value {value!r}: {e}") from e
    raise TimeseriesInputError(
        f"unsupported time coordinate type {index.dtype} for selection"
    )


def resolve_time_positions(index: pd.Index, selection: TimeSelection) -> np.ndarray:
    """Return sorted, unique integer positions selected along the time index."""
    if not index.is_monotonic_increasing:
        raise TimeseriesInputError("the time coordinate must be sorted ascending")

    if selection.steps:
        labels = [_parse_label(index, s) for s in selection.steps]
        positions = index.get_indexer(labels, method="nearest")
        return np.unique(positions[positions >= 0])

    lo = 0
    hi = len(index)
    if selection.start is not None:
        lo = int(index.searchsorted(_parse_label(index, selection.start), "left"))
    if selection.end is not None:
        side = "right" if selection.end_inclusive else "left"
        hi = int(index.searchsorted(_parse_label(index, selection.end), side))
    return np.arange(lo, max(lo, hi))


def time_labels(values: np.ndarray) -> list[str]:
    """Render time coordinate values as strings for output keys."""
    if np.issubdtype(values.dtype, np.datetime64):
        return [pd.Timestamp(v).isoformat() for v in values]
    if values.dtype == object and len(values) and hasattr(values[0], "isoformat"):
        return [v.isoformat() for v in values]
    return [str(v.item() if hasattr(v, "item") else v) for v in values]


def period_groups(values: np.ndarray, period: Period) -> list[tuple[str, np.ndarray]]:
    """Group time values by calendar period.

    Returns:
        (label, positions) pairs in chronological order; positions index
        into `values`.
    """
    fmt = PERIOD_LABEL_FORMATS[period]
    if np.issubdtype(values.dtype, np.datetime64):
        labels = pd.DatetimeIndex(values).strftime(fmt).tolist()
    elif values.dtype == object and len(values) and hasattr(values[0], "strftime"):
        labels = [v.strftime(fmt) for v in values]
    else:
        raise TimeseriesInputError(
            "temporal aggregation needs a datetime time coordinate "
            "(open the dataset with decode_times=true)"
        )
    groups: dict[str, list[int]] = {}
    for i, label in enumerate(labels):
        groups.setdefault(label, []).append(i)
    return [(label, np.asarray(pos)) for label, pos in groups.items()]
