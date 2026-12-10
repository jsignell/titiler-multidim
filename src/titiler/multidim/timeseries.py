"""Timeseries extension for titiler.multidim.

Mirrors the /timeseries API of titiler-cmr, but computes in one pass instead
of fanning out HTTP sub-requests: a multidimensional dataset already holds
its whole time axis, so the AOI is clipped from the variable once, the needed
time slices are read in batches straight from storage (xarray's lazy
indexing, no dask), and the statistics of each point/interval are computed
in numpy.

The `temporal`, `step` and `temporal_mode` parameters are resolved against
the dataset's time coordinate:

- No `step`: one result per native time value in the requested interval(s)
  (the dataset's whole time axis when `temporal` is omitted), the analog of
  titiler-cmr's one result per granule.
- `step` with `temporal_mode=point`: one result per step, from the time value
  nearest to it. Points outside the dataset's time range are left out.
- `step` with `temporal_mode=interval`: one result per step interval, from
  the per-pixel mean of every time value in it (titiler-cmr mosaics the
  interval's granules into one array before summarizing). Intervals with no
  time values are left out.
- A lone date-time is a point; date-times and intervals can be mixed in a
  comma-separated list.
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Annotated, Any, List, Optional, Tuple, Union

import cftime
import numpy as np
import pandas as pd
import xarray as xr
from fastapi import HTTPException, Query
from isodate import ISO8601Error, parse_duration
from titiler.core.dependencies import (
    DefaultDependency,
)

from titiler.multidim.settings import ApiSettings

logger = logging.getLogger(__name__)

settings = ApiSettings()


class TemporalMode(str, Enum):
    """Temporal modes for stepped queries.

    point: one result per step, from the nearest time value
    interval: one result per step interval, from the mean of its time values
    """

    point = "point"
    interval = "interval"


@dataclass
class TimeseriesParams(DefaultDependency):
    """Timeseries parameters"""

    temporal: Annotated[
        Optional[str],
        Query(
            description="Either a date-time, an interval, or a comma-separated list of date-times or intervals. "
            "Date and time expressions adhere to rfc3339 ('2020-06-01T09:00:00Z') format. "
            "Half-bounded intervals ('2020-06-01/..' or '../2020-06-01') extend to the "
            "dataset's first or last time. Defaults to the dataset's whole time axis.",
            openapi_examples={
                "A date-time": {"value": "2018-02-12T09:00:00Z"},
                "A bounded interval": {
                    "value": "2018-02-12T09:00:00Z/2018-03-18T09:00:00Z"
                },
                "Half-bounded intervals (start)": {"value": "2018-02-12T09:00:00Z/.."},
                "A list of date-times": {
                    "value": "2018-02-12T09:00:00Z,2019-01-12T09:00:00Z"
                },
                "A list of intervals": {
                    "value": "2018-02-12T09:00:00Z/2018-03-18T09:00:00Z,2018-04-12T09:00:00Z/2018-05-09T00:00:00Z"
                },
            },
        ),
    ] = None
    step: Annotated[
        Optional[str],
        Query(
            description="Time step between timeseries points/intervals, expressed as "
            "[ISO 8601 duration](https://en.wikipedia.org/wiki/ISO_8601#Durations). "
            "Without a step, every dataset time in the interval(s) is a result."
        ),
    ] = None
    temporal_mode: Annotated[
        TemporalMode,
        Query(
            description="Point: each step reads the dataset time nearest to it. "
            "Interval: each step reads every dataset time between it and the next step, "
            "and averages them per pixel before summarization."
        ),
    ] = TemporalMode.interval


def generate_datetime_ranges(
    start_datetime: datetime,
    end_datetime: datetime,
    step: str,
    temporal_mode: TemporalMode = TemporalMode.interval,
    limit: Optional[int] = None,
) -> List[Union[Tuple[datetime], Tuple[datetime, datetime]]]:
    """Split a datetime range into step-sized sub-ranges (as in titiler-cmr).

    In ``point`` mode each element is a 1-tuple ``(datetime,)`` for the start
    of each step. In ``interval`` mode each element is a 2-tuple
    ``(start, end)`` where the end is nudged back by 1 second (or 1
    microsecond for sub-second steps) to avoid overlap with the next interval.

    If the computed list would be empty (e.g. ``start_datetime == end_datetime``),
    returns ``[(start_datetime, end_datetime)]``.

    Raises:
        HTTPException: 400 if ``step`` is not a positive ISO 8601 duration, or
            if more than ``limit`` ranges would be generated.
    """
    try:
        step_delta = parse_duration(step)
    except ISO8601Error as e:
        raise HTTPException(
            status_code=400, detail=f"{step!r} is not an ISO 8601 duration"
        ) from e

    current = start_datetime
    step_timedelta = (current + step_delta) - current
    if step_timedelta <= timedelta(0):
        raise HTTPException(status_code=400, detail="step must be a positive duration")
    is_small_timestep = step_timedelta <= timedelta(seconds=1)

    ranges: List[Union[Tuple[datetime], Tuple[datetime, datetime]]] = []
    while current < end_datetime:
        if limit is not None and len(ranges) > limit:
            raise _too_many_steps(len(ranges))

        if temporal_mode == TemporalMode.point:
            next_step = current + step_delta
            ranges.append((current,))
        else:
            next_step = min(current + step_delta, end_datetime)
            if next_step == end_datetime:
                ranges.append((current, next_step))
                break

            if is_small_timestep:
                ranges.append((current, next_step - timedelta(microseconds=1)))
            else:
                ranges.append((current, next_step - timedelta(seconds=1)))

        current = next_step

        if current == end_datetime:
            ranges.append((end_datetime,))

    if not ranges:
        return [(start_datetime, end_datetime)]

    return ranges


def _too_many_steps(count: int) -> HTTPException:
    return HTTPException(
        status_code=400,
        detail=f"this request ({count}) exceeds the maximum number of distinct "
        f"time series points/intervals of {settings.timeseries_max_steps}",
    )


def _parse_datetime(value: str) -> datetime:
    """Parse an rfc3339 date-time (or date) as a naive UTC datetime."""
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError) as e:
        raise HTTPException(
            status_code=400, detail=f"{value!r} is an invalid temporal input"
        ) from e
    if pd.isna(ts):
        raise HTTPException(
            status_code=400, detail=f"{value!r} is an invalid temporal input"
        )
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts.to_pydatetime()


def parse_temporal(
    value: str,
) -> Tuple[Optional[datetime], Optional[datetime], Optional[datetime]]:
    """Parse one temporal value into ``(datetime, start, end)``.

    A date-time sets only ``datetime``; an interval sets ``start`` and/or
    ``end`` (``..`` or an empty side leaves it open).
    """
    value = value.strip()
    if "/" not in value:
        return _parse_datetime(value), None, None

    start_str, end_str = value.split("/", 1)
    start = None if start_str in ("", "..") else _parse_datetime(start_str)
    end = None if end_str in ("", "..") else _parse_datetime(end_str)
    if start is None and end is None:
        raise HTTPException(
            status_code=400, detail=f"{value!r} must have a start or an end"
        )
    if start is not None and end is not None and start > end:
        raise HTTPException(status_code=400, detail=f"{value!r} starts after it ends")
    return None, start, end


TimeIndex = Union[pd.DatetimeIndex, xr.CFTimeIndex]


def get_time_index(da: xr.DataArray) -> Tuple[str, TimeIndex]:
    """Return the variable's time dimension name and its datetime index.

    Raises:
        HTTPException: 400 unless the variable is (time, y, x) with a sorted,
            decoded datetime coordinate.
    """
    if da.ndim != 3:
        raise HTTPException(
            status_code=400,
            detail="timeseries needs a variable with one non-spatial (time) dimension; "
            "use `sel` to select every other dimension, but not time",
        )
    dim = str(da.dims[0])
    times = da.indexes.get(dim)
    if not isinstance(times, (pd.DatetimeIndex, xr.CFTimeIndex)):
        raise HTTPException(
            status_code=400,
            detail=f"dimension {dim!r} does not have a decoded datetime coordinate",
        )
    if not times.is_monotonic_increasing:
        raise HTTPException(
            status_code=400, detail=f"dimension {dim!r} is not sorted in time"
        )
    return dim, times


def _index_value(dt: datetime, times: TimeIndex) -> Any:
    """Convert a naive UTC datetime to a value comparable with ``times``."""
    if isinstance(times, xr.CFTimeIndex):
        try:
            return cftime.datetime(
                dt.year,
                dt.month,
                dt.day,
                dt.hour,
                dt.minute,
                dt.second,
                dt.microsecond,
                calendar=times.calendar,
            )
        except ValueError as e:
            raise HTTPException(
                status_code=400,
                detail=f"{dt.isoformat()} is not a date in the dataset's "
                f"{times.calendar} calendar",
            ) from e
    ts = pd.Timestamp(dt)
    return ts.tz_localize("UTC") if times.tz is not None else ts


def _to_datetime(value: Any) -> datetime:
    """Convert a time index value to a naive UTC datetime."""
    if isinstance(value, pd.Timestamp):
        if value.tzinfo is not None:
            value = value.tz_convert("UTC").tz_localize(None)
        return value.to_pydatetime()
    try:
        return datetime(
            value.year,
            value.month,
            value.day,
            value.hour,
            value.minute,
            value.second,
            value.microsecond,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=f"{value.isoformat()} has no standard-calendar equivalent; "
            "give both ends of the interval",
        ) from e


@dataclass(frozen=True)
class TimeStep:
    """One point/interval of a timeseries.

    Attributes:
        key: The point/interval, as it is reported in responses.
        indices: Positions, along the time dimension, of the slices it reads.
    """

    key: str
    indices: Tuple[int, ...]


def resolve_timesteps(  # noqa: C901
    times: TimeIndex,
    params: TimeseriesParams,
    max_steps: Optional[int] = None,
) -> List[TimeStep]:
    """Resolve timeseries parameters against a dataset's time index.

    Points outside the dataset's time range and intervals without any
    dataset time are left out.

    Raises:
        HTTPException: 400 for invalid temporal parameters, or if the request
            resolves to more than ``max_steps`` points/intervals.
    """
    first, last = times[0], times[-1]

    def native(lo: Any, hi: Any) -> List[TimeStep]:
        idx = np.flatnonzero((times >= lo) & (times <= hi))
        return [TimeStep(times[i].isoformat(), (int(i),)) for i in idx]

    def point(dt: datetime) -> List[TimeStep]:
        value = _index_value(dt, times)
        if value < first or value > last:
            return []
        i = times.get_indexer([value], method="nearest")[0]
        return [TimeStep(dt.isoformat(), (int(i),))]

    def interval(start: datetime, end: datetime) -> List[TimeStep]:
        lo, hi = _index_value(start, times), _index_value(end, times)
        idx = np.flatnonzero((times >= lo) & (times <= hi))
        if not len(idx):
            return []
        return [
            TimeStep(f"{start.isoformat()}/{end.isoformat()}", tuple(map(int, idx)))
        ]

    steps: List[TimeStep] = []
    if params.temporal is None:
        steps = native(first, last)
    else:
        for value in params.temporal.split(","):
            datetime_, start, end = parse_temporal(value)
            if datetime_ is not None:
                steps.extend(point(datetime_))
                continue

            start = start or _to_datetime(first)
            end = end or _to_datetime(last)
            if params.step:
                remaining = None if max_steps is None else max_steps - len(steps)
                for datetime_range in generate_datetime_ranges(
                    start, end, params.step, params.temporal_mode, limit=remaining
                ):
                    steps.extend(
                        point(datetime_range[0])
                        if len(datetime_range) == 1
                        else interval(*datetime_range)
                    )
            else:
                steps.extend(
                    native(_index_value(start, times), _index_value(end, times))
                )

            if max_steps is not None and len(steps) > max_steps:
                raise _too_many_steps(len(steps))

    if max_steps is not None and len(steps) > max_steps:
        raise _too_many_steps(len(steps))

    return steps
