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
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from time import time
from typing import Annotated, Any, Dict, List, Optional, Tuple, Union

import cftime
import numpy as np
import pandas as pd
import xarray as xr
from attrs import define
from fastapi import Body, Depends, HTTPException, Query
from geojson_pydantic import Feature
from geojson_pydantic.geometries import Geometry
from isodate import ISO8601Error, parse_duration
from pydantic import BaseModel
from rasterio.crs import CRS
from rasterio.features import bounds as feature_bounds
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from rio_tiler.constants import WGS84_CRS
from rio_tiler.models import ImageData
from rio_tiler.utils import get_array_statistics
from rioxarray.exceptions import NoDataInBounds, OneDimensionalRaster
from titiler.core.dependencies import (
    CoordCRSParams,
    CoverScaleParams,
    DefaultDependency,
)
from titiler.core.factory import BaseFactory, FactoryExtension
from titiler.core.resources.responses import GeoJSONResponse, JSONResponse

from titiler.multidim.settings import ApiSettings

logger = logging.getLogger(__name__)

settings = ApiSettings()

# {temporal: {band: stats}}. Stats are passed through unvalidated because
# BandStatistics would reject the null sent for the numeric fields of a step
# with no valid pixels in the feature.
TimeseriesStatistics = Dict[str, Dict[str, Dict[str, Any]]]


class TimeseriesStatisticsInGeoJSON(BaseModel):
    """Statistics model in geojson response."""

    statistics: TimeseriesStatistics

    model_config = {"extra": "allow"}


TimeseriesStatisticsGeoJSON = Feature[Geometry, TimeseriesStatisticsInGeoJSON]


class TimeseriesStep(BaseModel):
    """One point/interval of a timeseries and the dataset times it reads."""

    temporal: str
    times: List[str]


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


def clip_to_feature(
    da: xr.DataArray, shape: Dict[str, Any], shape_crs: CRS
) -> xr.DataArray:
    """Clip a (time, y, x) variable to a feature's bounds, oriented north-up.

    Stays lazy: rioxarray's clip_box is an ``isel``.

    Raises:
        HTTPException: 400 if the feature does not intersect the dataset.
    """
    try:
        aoi = da.rio.clip_box(*feature_bounds(shape), crs=shape_crs, auto_expand=True)
    except (NoDataInBounds, OneDimensionalRaster) as e:
        raise HTTPException(
            status_code=400, detail="The GeoJSON feature does not intersect the dataset"
        ) from e

    # recalc: rioxarray can carry a cached GeoTransform that no longer
    # matches the coordinates after an isel
    transform = aoi.rio.transform(recalc=True)
    if transform.e > 0:
        aoi = aoi.isel({aoi.rio.y_dim: slice(None, None, -1)})
    if transform.a < 0:
        aoi = aoi.isel({aoi.rio.x_dim: slice(None, None, -1)})
    return aoi.rio.write_transform(aoi.rio.transform(recalc=True))


def _as_indexer(indices: Sequence[int]) -> Union[slice, List[int]]:
    """Use a slice for contiguous indices, which every backend reads best."""
    if list(indices) == list(range(indices[0], indices[-1] + 1)):
        return slice(indices[0], indices[-1] + 1)
    return list(indices)


def compute_timeseries_statistics(  # noqa: C901
    aoi: xr.DataArray,
    steps: Sequence[TimeStep],
    coverage: np.ndarray,
    outside: Optional[np.ndarray] = None,
    nodata: Optional[float] = None,
    description: Optional[str] = None,
    batch_bytes: int = settings.timeseries_read_batch_bytes,
    stats_options: Optional[Dict[str, Any]] = None,
    hist_options: Optional[Dict[str, Any]] = None,
) -> TimeseriesStatistics:
    """Compute the statistics of every step for the pixels a feature covers.

    Each time slice a step needs is read once, in batches of contiguous
    slices of at most ``batch_bytes``, and dropped once no remaining step
    needs it. A step of several slices is summarized from their per-pixel
    mean. Pixels outside the feature, NaN, or equal to
    ``nodata`` are masked; the others are weighted by their coverage.

    Args:
        aoi: (time, y, x) DataArray, north-up, matching ``coverage``.
        steps: The points/intervals to summarize.
        coverage: (y, x) fraction of each pixel covered by the feature.
        outside: (y, x) True for pixels outside the feature. Defaults to
            the pixels with zero coverage.
        nodata: Value to mask, in addition to NaN.
        description: Band description reported in the statistics.
        batch_bytes: Bytes of time slices to read per storage read.
        stats_options: ``get_array_statistics`` options (categorical, ...).
        hist_options: ``numpy.histogram`` options (bins, range).
    """
    time_dim = aoi.dims[0]
    if outside is None:
        outside = coverage == 0
    is_float = aoi.dtype.kind == "f"
    check_nodata = nodata is not None and not np.isnan(nodata)
    if check_nodata:
        # compare in the data's dtype: float32 data never equals a float64
        # nodata such as 0.1
        nodata_value = np.asarray(nodata).astype(aoi.dtype)

    refs = Counter(i for step in steps for i in step.indices)
    needed = sorted(refs)
    slice_bytes = max(1, int(np.prod(aoi.shape[1:])) * aoi.dtype.itemsize)
    batch_size = max(1, batch_bytes // slice_bytes)

    cache: Dict[int, np.ma.MaskedArray] = {}
    pending = list(steps)
    results: TimeseriesStatistics = {}

    def summarize(step: TimeStep) -> None:
        slices = [cache[i] for i in step.indices]
        if len(slices) == 1:
            data = slices[0]
        else:
            # per-pixel mean of the valid values; masked where none is valid
            data = np.ma.stack(slices).astype("float64").mean(axis=0)
        stats = get_array_statistics(
            data[np.newaxis],
            coverage=coverage,
            **(stats_options or {}),
            **(hist_options or {}),
        )[0]
        results[step.key] = {"b1": {**stats, "description": description or "b1"}}
        for i in step.indices:
            refs[i] -= 1
            if not refs[i]:
                del cache[i]

    # batches follow time order, so within one batch the indices are contiguous
    # whenever the steps are
    batches: List[List[int]] = []
    for i in needed:
        if batches and len(batches[-1]) < batch_size:
            batches[-1].append(i)
        else:
            batches.append([i])

    for batch in batches:
        block = aoi.isel({time_dim: _as_indexer(batch)}).values
        mask = np.broadcast_to(outside, block.shape).copy()
        if is_float:
            mask |= ~np.isfinite(block)
        if check_nodata:
            mask |= block == nodata_value
        masked = np.ma.MaskedArray(block, mask=mask)
        for position, i in enumerate(batch):
            cache[i] = masked[position]

        waiting = []
        for step in pending:
            if all(i in cache for i in step.indices):
                summarize(step)
            else:
                waiting.append(step)
        pending = waiting

    # steps are summarized in read order; report them in request order
    return {step.key: results[step.key] for step in steps}


def _open_reader(factory: BaseFactory, src_path: List[str], reader_params: Any):
    """Open the single dataset of a timeseries request."""
    if len(src_path) != 1:
        raise HTTPException(
            status_code=400, detail="timeseries endpoints accept exactly one url"
        )
    return factory.dataset_reader(src_path[0], **reader_params.as_dict())


@define
class TimeseriesExtension(FactoryExtension):
    """Timeseries extension"""

    def register(self, factory: BaseFactory) -> None:
        """Register timeseries endpoints to the XarrayMosaicTilerFactory"""
        self.register_steps(factory=factory)
        self.register_statistics(factory=factory)

    def register_steps(self, factory: BaseFactory):
        """Register the endpoint listing a timeseries' points/intervals"""

        @factory.router.get(
            "/timeseries",
            response_model=List[TimeseriesStep],
            response_class=JSONResponse,
            responses={
                200: {
                    "description": "Return the points/intervals of a timeseries query "
                    "and the dataset times each one reads"
                }
            },
            tags=["Timeseries"],
        )
        def get_timeseries_steps(
            src_path=Depends(factory.path_dependency),
            reader_params=Depends(factory.reader_dependency),
            timeseries_params=Depends(TimeseriesParams),
        ):
            """Get the points/intervals of a timeseries query."""
            with _open_reader(factory, src_path, reader_params) as src:
                _, times = get_time_index(src.input)
                steps = resolve_timesteps(
                    times, timeseries_params, max_steps=settings.timeseries_max_steps
                )
            return [
                {"temporal": s.key, "times": [times[i].isoformat() for i in s.indices]}
                for s in steps
            ]

    def register_statistics(self, factory: BaseFactory):
        """Register timeseries statistics endpoint"""

        @factory.router.post(
            "/timeseries/statistics",
            summary="Summary statistics for each point/interval along a timeseries",
            response_model=TimeseriesStatisticsGeoJSON,
            response_model_exclude_none=True,
            response_class=GeoJSONResponse,
            responses={
                200: {
                    "content": {"application/geo+json": {}},
                    "description": "Return timeseries statistics for a geojson feature.",
                }
            },
            tags=["Timeseries", "Statistics"],
        )
        def timeseries_geojson_statistics(
            geojson: Annotated[
                Feature,
                Body(description="GeoJSON Feature.", embed=False),
            ],
            src_path=Depends(factory.path_dependency),
            reader_params=Depends(factory.reader_dependency),
            timeseries_params=Depends(TimeseriesParams),
            coord_crs=Depends(CoordCRSParams),
            dataset_params=Depends(factory.dataset_dependency),
            cover_scale=Depends(CoverScaleParams),
            stats_params=Depends(factory.stats_dependency),
            histogram_params=Depends(factory.histogram_dependency),
        ):
            """For all points/intervals along a timeseries, calculate summary statistics
            for the pixels that intersect a GeoJSON feature.
            """
            if geojson.geometry is None:
                raise HTTPException(
                    status_code=400, detail="The GeoJSON feature has no geometry"
                )
            start_time = time()
            shape = geojson.model_dump(exclude_none=True)
            shape_crs = coord_crs or WGS84_CRS

            with _open_reader(factory, src_path, reader_params) as src:
                da = src.input
                _, times = get_time_index(da)
                steps = resolve_timesteps(
                    times, timeseries_params, max_steps=settings.timeseries_max_steps
                )

                nodata = getattr(dataset_params, "nodata", None)
                if nodata is None:
                    nodata = src.options.get("nodata", da.rio.nodata)

                aoi = clip_to_feature(da, shape, shape_crs)
                height, width = aoi.shape[1:]
                pixels = height * width * sum(len(s.indices) for s in steps)
                if pixels > settings.timeseries_max_pixels:
                    raise HTTPException(
                        status_code=400,
                        detail=f"This request would read {pixels:.0f} pixels, more than "
                        f"the limit of {settings.timeseries_max_pixels:.0f}. Try again "
                        "with a smaller feature or fewer time steps.",
                    )

                # an ImageData on the AOI's grid, to rasterize the feature's coverage
                grid = ImageData(
                    np.ma.zeros((1, height, width), dtype="uint8"),
                    bounds=aoi.rio.bounds(),
                    crs=aoi.rio.crs,
                )
                coverage = grid.get_coverage_array(
                    shape, shape_crs=shape_crs, cover_scale=cover_scale or 10
                )
                # mask outside pixels as rio-tiler's feature() does, so the
                # results match /statistics
                geometry = shape["geometry"]
                if shape_crs != grid.crs:
                    geometry = transform_geom(shape_crs, grid.crs, geometry)
                inside = rasterize(
                    [(geometry, 1)],
                    out_shape=(height, width),
                    transform=grid.transform,
                    all_touched=True,
                    fill=0,
                    dtype="uint8",
                ).astype(bool)

                logger.info(
                    "Reading timeseries: steps=%d aoi=%dx%d", len(steps), width, height
                )
                statistics = compute_timeseries_statistics(
                    aoi,
                    steps,
                    coverage,
                    outside=~inside,
                    nodata=nodata,
                    description=src.variable,
                    stats_options=stats_params.as_dict(),
                    hist_options=histogram_params.as_dict(),
                )

            logger.info("Timeseries statistics total time: %.2fs", time() - start_time)
            geojson.properties = geojson.properties or {}
            geojson.properties["statistics"] = statistics
            return geojson
