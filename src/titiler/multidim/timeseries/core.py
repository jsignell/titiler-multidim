"""Zonal time series core.

One function, `zonal_timeseries`, computes area-based statistics for every
selected time step of a (time, y, x) variable. Both ``POST
/timeseries/statistics`` and openEO's ``aggregate_spatial`` call it; they
only translate their request into these arguments and the result into
their response format.

Performance model (see the PR description for the reasoning):

* The geometry is rasterized once onto the variable's native grid; data is
  never reprojected or resampled.
* A read plan is built *before* any data is read. It splits the request into
  windows (one per geometry, or one union window when that touches fewer
  storage chunks) and time blocks aligned to the store's time chunks, sized
  to stay under ``max_block_bytes``. The estimated read volume is computed
  from that same plan, so the estimate and the execution cannot drift apart,
  and a request over ``max_read_bytes`` is rejected without any I/O.
* Blocks are read one at a time and reduced to per-time-step sufficient
  statistics (weighted sums, min, max, counts), then discarded. Peak memory
  is bounded by the block size, not by the length of the time range.
* Temporal aggregation (day/month/year) combines the sufficient statistics,
  so a monthly mean is the exact pooled mean over all valid pixels in the
  month, not a mean of daily means.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import shapely
import xarray as xr
from rasterio.crs import CRS
from rasterio.warp import transform_geom
from titiler.xarray.io import X_DIM_NAMES, Y_DIM_NAMES

from titiler.multidim.reader import WhereConditionError, XarrayReader, parse_where
from titiler.multidim.timeseries.errors import (
    TimeseriesBudgetExceeded,
    TimeseriesDeadlineExceeded,
    TimeseriesInputError,
)
from titiler.multidim.timeseries.timesel import (
    Period,
    TimeSelection,
    period_groups,
    resolve_time_positions,
    time_labels,
)

logger = logging.getLogger(__name__)

WGS84 = CRS.from_epsg(4326)
# working dtype for reductions; the block budget is counted in it
_WORK_ITEMSIZE = np.dtype("float64").itemsize

Coverage = Literal["center", "touched", "none"]

STAT_NAMES = (
    "mean",
    "std",
    "sd",
    "min",
    "max",
    "valid_pixels",
    "masked_pixels",
    "valid_percent",
)


@dataclass(frozen=True)
class DatasetSpec:
    """Which variable of which dataset to read (the titiler-multidim reader options)."""

    url: str
    variable: str
    group: str | None = None
    decode_times: bool = True
    sel: Sequence[str] | None = None
    where: Sequence[str] = ()


@dataclass(frozen=True)
class ZonalOptions:
    """How pixels are assigned to a geometry and weighted.

    Attributes:
        all_touched: Use every cell the geometry touches, instead of cells
            whose center is inside it. Center mode falls back to touched
            per geometry when no cell center is inside (a polygon smaller
            than a grid cell); the result reports which was used.
        area_weighted: On geographic grids, weight cells by cos(latitude) so
            means are area means. No effect on projected grids.
    """

    all_touched: bool = False
    area_weighted: bool = True


@dataclass(frozen=True)
class Limits:
    """Per-request budgets. See `ApiSettings.timeseries_*`."""

    max_read_bytes: int
    max_block_bytes: int
    max_time_steps: int
    max_features: int
    deadline_seconds: float | None

    @classmethod
    def from_settings(cls, settings: Any) -> "Limits":
        """Build limits from `ApiSettings`."""
        return cls(
            max_read_bytes=settings.timeseries_max_read_bytes,
            max_block_bytes=settings.timeseries_max_block_bytes,
            max_time_steps=settings.timeseries_max_time_steps,
            max_features=settings.timeseries_max_features,
            deadline_seconds=settings.timeseries_deadline_seconds,
        )


# --------------------------------------------------------------------------
# Grid geometry


@dataclass
class _Zone:
    """One geometry rasterized onto the variable's grid."""

    index: int
    coverage: Coverage
    rows: slice = slice(0, 0)
    cols: slice = slice(0, 0)
    mask: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    weights: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))

    @property
    def total_cells(self) -> int:
        return int(np.count_nonzero(self.mask))


@dataclass
class _Window:
    rows: slice
    cols: slice
    zones: list[_Zone]

    @property
    def cells(self) -> int:
        return (self.rows.stop - self.rows.start) * (self.cols.stop - self.cols.start)


def _cell_edges(
    centers: np.ndarray, fallback_res: float
) -> tuple[np.ndarray, np.ndarray]:
    """Lower/upper cell edges from cell centers (handles irregular spacing)."""
    c = centers.astype("float64")
    if c.size == 1:
        half = abs(fallback_res) / 2
        return c - half, c + half
    mid = (c[1:] + c[:-1]) / 2
    edges = np.concatenate([[2 * c[0] - mid[0]], mid, [2 * c[-1] - mid[-1]]])
    return np.minimum(edges[:-1], edges[1:]), np.maximum(edges[:-1], edges[1:])


def _rasterize(  # noqa: C901
    index: int,
    geom: Mapping[str, Any],
    crs: CRS,
    x: np.ndarray,
    y: np.ndarray,
    x_edges: tuple[np.ndarray, np.ndarray],
    y_edges: tuple[np.ndarray, np.ndarray],
    options: ZonalOptions,
    max_cells: int,
) -> _Zone:
    """Rasterize one EPSG:4326 GeoJSON geometry onto the grid (no data read)."""
    try:
        native = geom if crs == WGS84 else transform_geom(WGS84, crs, geom)
        shape = shapely.geometry.shape(native)
    except Exception as e:  # malformed GeoJSON or failed reprojection
        raise TimeseriesInputError(f"invalid geometry #{index}: {e}") from e
    if not shape.is_valid:
        shape = shapely.make_valid(shape)
    if shape.is_empty or shape.area == 0:
        raise TimeseriesInputError(
            f"geometry #{index} has no area; zonal statistics need a "
            "Polygon or MultiPolygon"
        )

    minx, miny, maxx, maxy = shape.bounds
    (xlo, xhi), (ylo, yhi) = x_edges, y_edges
    cols = np.flatnonzero((xhi >= minx) & (xlo <= maxx))
    rows = np.flatnonzero((yhi >= miny) & (ylo <= maxy))
    if cols.size == 0 or rows.size == 0:
        return _Zone(index=index, coverage="none")

    r0, r1 = int(rows.min()), int(rows.max()) + 1
    c0, c1 = int(cols.min()), int(cols.max()) + 1
    if (r1 - r0) * (c1 - c0) > max_cells:
        raise TimeseriesBudgetExceeded(
            f"geometry #{index} covers {(r1 - r0) * (c1 - c0):,} grid cells, "
            f"more than one time step may hold in memory ({max_cells:,}); "
            "use a smaller area"
        )

    shapely.prepare(shape)
    coverage: Coverage = "touched" if options.all_touched else "center"
    mask = None
    if coverage == "center":
        xx, yy = np.meshgrid(x[c0:c1], y[r0:r1])
        mask = shapely.intersects_xy(shape, xx, yy)
        if not mask.any():
            coverage = "touched"
    if coverage == "touched":
        bx0, by0 = np.meshgrid(xlo[c0:c1], ylo[r0:r1])
        bx1, by1 = np.meshgrid(xhi[c0:c1], yhi[r0:r1])
        mask = shapely.intersects(shape, shapely.box(bx0, by0, bx1, by1))
    assert mask is not None

    if not mask.any():
        return _Zone(index=index, coverage="none")

    # trim to the cells actually used, so reads are as small as possible
    used_rows = np.flatnonzero(mask.any(axis=1))
    used_cols = np.flatnonzero(mask.any(axis=0))
    mask = mask[used_rows[0] : used_rows[-1] + 1, used_cols[0] : used_cols[-1] + 1]
    r0, r1 = r0 + int(used_rows[0]), r0 + int(used_rows[-1]) + 1
    c0, c1 = c0 + int(used_cols[0]), c0 + int(used_cols[-1]) + 1

    if options.area_weighted and crs.is_geographic:
        row_w = np.cos(np.deg2rad(y[r0:r1].astype("float64")))
    else:
        row_w = np.ones(r1 - r0)
    weights = mask * row_w[:, None]

    return _Zone(
        index=index,
        coverage=coverage,
        rows=slice(r0, r1),
        cols=slice(c0, c1),
        mask=mask,
        weights=weights,
    )


# --------------------------------------------------------------------------
# Storage chunk grid and read plan


class _ChunkGrid:
    """Maps positions of the normalized (time, y, x) array to storage chunks.

    `get_variable` renames, transposes, sorts (0-360 longitudes) and applies
    `sel`, so positions in `da` are not storage positions. Each axis is
    mapped back through its coordinate values, once per request.
    """

    def __init__(self, ds: xr.Dataset, variable: str, da: xr.DataArray):
        src = ds[variable]
        encoding = src.encoding
        preferred = encoding.get("preferred_chunks") or {}
        chunks = encoding.get("chunks") or encoding.get("chunksizes")
        self.contiguous = not preferred and not chunks

        self.chunk_shape: dict[str, int] = {}
        for i, dim in enumerate(src.dims):
            if dim in preferred:
                size = int(preferred[dim])
            elif chunks:
                size = int(chunks[i])
            else:
                size = 1  # contiguous storage: count elements, not chunks
            self.chunk_shape[str(dim)] = max(1, size)

        # a chunk is fetched whole, including dims fixed by `sel`
        self.chunk_elements = math.prod(self.chunk_shape.values())
        self.itemsize = np.dtype(encoding.get("dtype", src.dtype)).itemsize

        tdim = str(da.dims[0])
        names = {
            tdim: tdim,
            "y": "y" if "y" in src.dims else _first(Y_DIM_NAMES, src.dims),
            "x": "x" if "x" in src.dims else _first(X_DIM_NAMES, src.dims),
        }
        self.ids = {
            dim: self._axis_ids(ds, da, dim, src_dim) for dim, src_dim in names.items()
        }

    def _axis_ids(
        self, ds: xr.Dataset, da: xr.DataArray, dim: str, src_dim: str | None
    ) -> np.ndarray:
        n = da.sizes[dim]
        size = self.chunk_shape.get(src_dim or "", 1)
        if src_dim is None or src_dim not in ds.dims:
            return np.arange(n)  # unknown mapping: assume one chunk per element
        if src_dim not in ds.indexes:
            return np.arange(n) // size
        src_index = ds.indexes[src_dim]
        values = da[dim].values
        positions = src_index.get_indexer(values)
        if dim == "x" and (positions < 0).any():
            # get_variable shifted 0..360 longitudes to -180..180
            alt = src_index.get_indexer(np.where(values < 0, values + 360, values))
            positions = np.where(positions < 0, alt, positions)
        if (positions < 0).any():
            logger.warning(
                "timeseries: could not map %s to storage positions; "
                "estimating one chunk per element",
                dim,
            )
            return np.arange(n)
        return positions // size

    def chunks_touched(
        self, tdim: str, t_positions: np.ndarray, window: _Window
    ) -> int:
        ny = np.unique(self.ids["y"][window.rows]).size
        nx = np.unique(self.ids["x"][window.cols]).size
        nt = np.unique(self.ids[tdim][t_positions]).size
        return nt * ny * nx


def _first(candidates: Sequence[str], dims: Sequence[Any]) -> str | None:
    return next((c for c in candidates if c in dims), None)


@dataclass
class _Block:
    window: int
    steps: np.ndarray  # positions into the selected time steps
    chunks: int


@dataclass
class ReadPlan:
    """What a request will read, computed before reading anything."""

    time_steps: int
    windows: list[_Window]
    blocks: list[_Block]
    chunks: int
    bytes: int
    chunk_shape: dict[str, int]
    contiguous: bool

    def summary(self) -> dict[str, Any]:
        """JSON-friendly description, used by dry runs and logs."""
        return {
            "time_steps": self.time_steps,
            "windows": len(self.windows),
            "blocks": len(self.blocks),
            "chunks": self.chunks,
            "estimated_bytes": self.bytes,
            "chunk_shape": self.chunk_shape,
            "contiguous_storage": self.contiguous,
        }


def _plan_windows(zones: list[_Zone], grid: _ChunkGrid) -> list[_Window]:
    """One window per geometry, or one union window if it touches fewer chunks."""
    active = [z for z in zones if z.coverage != "none"]
    if not active:
        return []
    separate = [_Window(z.rows, z.cols, [z]) for z in active]
    if len(active) == 1:
        return separate

    union = _Window(
        slice(min(z.rows.start for z in active), max(z.rows.stop for z in active)),
        slice(min(z.cols.start for z in active), max(z.cols.stop for z in active)),
        active,
    )

    def spatial_chunks(w: _Window) -> int:
        return (
            np.unique(grid.ids["y"][w.rows]).size
            * np.unique(grid.ids["x"][w.cols]).size
        )

    # Separate windows fetch a shared chunk once per window, so the union
    # wins when geometries share chunks. On a tie the I/O is the same and
    # separate windows hold fewer cells in memory.
    if spatial_chunks(union) < sum(spatial_chunks(w) for w in separate):
        return [union]
    return separate


def _plan_blocks(
    window_index: int,
    window: _Window,
    tdim: str,
    t_positions: np.ndarray,
    grid: _ChunkGrid,
    max_block_bytes: int,
) -> list[_Block]:
    """Split the time steps into blocks aligned to storage time chunks."""
    step_bytes = window.cells * _WORK_ITEMSIZE
    max_steps = max(1, max_block_bytes // step_bytes)

    # runs of consecutive selected steps that share a storage time chunk
    tids = grid.ids[tdim][t_positions]
    breaks = np.flatnonzero(np.diff(tids)) + 1
    runs = np.split(np.arange(len(t_positions)), breaks)

    blocks: list[list[np.ndarray]] = [[]]
    filled = 0
    for run in runs:
        # a run longer than a block is split, which re-fetches that chunk;
        # the estimate below counts every re-fetch
        for start in range(0, len(run), max_steps):
            piece = run[start : start + max_steps]
            if filled + len(piece) > max_steps and filled:
                blocks.append([])
                filled = 0
            blocks[-1].append(piece)
            filled += len(piece)

    out = []
    for pieces in blocks:
        if not pieces:
            continue
        steps = np.concatenate(pieces)
        out.append(
            _Block(
                window=window_index,
                steps=steps,
                chunks=grid.chunks_touched(tdim, t_positions[steps], window),
            )
        )
    return out


# --------------------------------------------------------------------------
# Results


@dataclass
class ZoneResult:
    """Statistics for one geometry, one entry per output label."""

    coverage: Coverage
    stats: list[dict[str, float | int | None]]


@dataclass
class ZonalTimeseries:
    """Result of `zonal_timeseries`; front ends serialize this."""

    labels: list[str]
    zones: list[ZoneResult]
    plan: ReadPlan


class _Accumulator:
    """Per-time-step sufficient statistics for one geometry."""

    def __init__(self, n: int, total_cells: int):
        self.total_cells = total_cells
        self.w = np.zeros(n)  # sum of weights of valid cells
        self.w2 = np.zeros(n)  # sum of squared weights (for sample sd)
        self.s1 = np.zeros(n)  # weighted sum
        self.s2 = np.zeros(n)  # weighted sum of squares
        self.vmin = np.full(n, np.inf)
        self.vmax = np.full(n, -np.inf)
        self.valid = np.zeros(n, dtype="int64")

    def add(self, steps: np.ndarray, data: np.ndarray, zone: _Zone, nodata):
        weights = zone.weights
        valid = np.isfinite(data) & zone.mask
        if nodata is not None and not np.isnan(nodata):
            valid &= data != nodata
        w = np.where(valid, weights, 0.0)
        v = np.where(valid, data, 0.0)
        wv = w * v
        self.w[steps] = w.sum(axis=(1, 2))
        self.w2[steps] = (w * w).sum(axis=(1, 2))
        self.s1[steps] = wv.sum(axis=(1, 2))
        self.s2[steps] = (wv * v).sum(axis=(1, 2))
        self.vmin[steps] = np.where(valid, data, np.inf).min(axis=(1, 2))
        self.vmax[steps] = np.where(valid, data, -np.inf).max(axis=(1, 2))
        self.valid[steps] = valid.sum(axis=(1, 2))

    def reduce(self, groups: list[np.ndarray]) -> list[dict[str, float | int | None]]:
        out = []
        for idx in groups:
            w, w2 = self.w[idx].sum(), self.w2[idx].sum()
            s1, s2 = self.s1[idx].sum(), self.s2[idx].sum()
            valid = int(self.valid[idx].sum())
            total = self.total_cells * len(idx)
            stats: dict[str, float | int | None] = dict.fromkeys(STAT_NAMES)
            stats["valid_pixels"] = valid
            stats["masked_pixels"] = total - valid
            stats["valid_percent"] = round(100 * valid / total, 2) if total else 0.0
            if valid and w > 0:
                mean = s1 / w
                var = max(s2 / w - mean * mean, 0.0)
                stats["mean"] = float(mean)
                stats["std"] = float(math.sqrt(var))  # population, like numpy/rio-tiler
                denom = w * w - w2  # reliability-weights correction
                stats["sd"] = (
                    float(math.sqrt(var * w * w / denom)) if denom > 0 else None
                )
                stats["min"] = float(self.vmin[idx].min())
                stats["max"] = float(self.vmax[idx].max())
            out.append(stats)
        return out


# --------------------------------------------------------------------------
# Entry point


def _open(spec: DatasetSpec, reader_cls: type[XarrayReader]) -> XarrayReader:
    try:
        return reader_cls(
            spec.url,
            variable=spec.variable,
            group=spec.group,
            decode_times=spec.decode_times,
            sel=list(spec.sel) if spec.sel else None,
            where=list(spec.where),
        )
    except (KeyError, AssertionError, ValueError, WhereConditionError) as e:
        raise TimeseriesInputError(f"cannot read {spec.variable!r}: {e}") from e


def zonal_timeseries(  # noqa: C901
    dataset: DatasetSpec,
    geometries: Sequence[Mapping[str, Any]],
    time_selection: TimeSelection,
    *,
    limits: Limits,
    period: Period | None = None,
    options: ZonalOptions = ZonalOptions(),
    dry_run: bool = False,
    reader_cls: type[XarrayReader] = XarrayReader,
) -> ZonalTimeseries:
    """Compute zonal statistics for every selected time step.

    Args:
        dataset: Dataset and variable to read. After `sel`, the variable must
            have exactly one non-spatial dimension, which is treated as time.
        geometries: GeoJSON geometries in EPSG:4326.
        time_selection: Which time steps to read.
        limits: Budgets; a plan over budget raises before any data is read.
        period: Optional calendar aggregation (day, month, year).
        options: Pixel assignment and weighting.
        dry_run: Build the plan and return it without reading data (and
            without enforcing the read budget).
        reader_cls: Reader used to open the dataset; the app's XarrayReader,
            so URL handling, icechunk and `where=` match the tile endpoints.

    Raises:
        TimeseriesInputError, TimeseriesBudgetExceeded,
        TimeseriesDeadlineExceeded.
    """
    started = time.monotonic()
    if not geometries:
        raise TimeseriesInputError("at least one geometry is required")
    if len(geometries) > limits.max_features:
        raise TimeseriesBudgetExceeded(
            f"{len(geometries)} geometries requested; the limit is {limits.max_features}"
        )

    with _open(dataset, reader_cls) as reader:
        da = reader.input
        if da.ndim != 3:
            raise TimeseriesInputError(
                f"{dataset.variable!r} has dimensions {tuple(da.dims)} after "
                "selection; a time series needs exactly one non-spatial "
                "dimension (use sel= to fix the others, not the time dimension)"
            )
        tdim = str(da.dims[0])

        t_positions = resolve_time_positions(da.get_index(tdim), time_selection)
        if t_positions.size == 0:
            raise TimeseriesInputError("the time selection matches no time steps")
        if t_positions.size > limits.max_time_steps:
            raise TimeseriesBudgetExceeded(
                f"{t_positions.size:,} time steps selected; the limit is "
                f"{limits.max_time_steps:,}"
            )
        t_values = da[tdim].values[t_positions]

        groups: list[np.ndarray]
        if period:
            grouped = period_groups(t_values, period)
            labels = [label for label, _ in grouped]
            groups = [pos for _, pos in grouped]
        else:
            labels = time_labels(t_values)
            groups = [np.array([i]) for i in range(len(t_positions))]

        crs = da.rio.crs or WGS84
        x, y = da.x.values, da.y.values
        res_x, res_y = da.rio.resolution()
        x_edges = _cell_edges(x, res_x)
        y_edges = _cell_edges(y, res_y)
        max_cells = max(1, limits.max_block_bytes // _WORK_ITEMSIZE)
        zones = [
            _rasterize(i, g, crs, x, y, x_edges, y_edges, options, max_cells)
            for i, g in enumerate(geometries)
        ]
        if all(z.coverage == "none" for z in zones):
            raise TimeseriesInputError("no geometry intersects the dataset")

        grid = _ChunkGrid(reader.ds, dataset.variable, da)
        windows = _plan_windows(zones, grid)
        blocks = [
            block
            for wi, window in enumerate(windows)
            for block in _plan_blocks(
                wi, window, tdim, t_positions, grid, limits.max_block_bytes
            )
        ]
        # `where=` reads each condition variable's window too; assume it is
        # chunked like the data variable
        where_vars = {c.variable for c in parse_where(dataset.where)}
        read_factor = 1 + len(where_vars - {dataset.variable})
        chunks = sum(b.chunks for b in blocks) * read_factor
        plan = ReadPlan(
            time_steps=int(t_positions.size),
            windows=windows,
            blocks=blocks,
            chunks=chunks,
            bytes=chunks * grid.chunk_elements * grid.itemsize,
            chunk_shape=grid.chunk_shape,
            contiguous=grid.contiguous,
        )
        logger.info("timeseries plan: %s", plan.summary())

        if dry_run:
            return ZonalTimeseries(labels=labels, zones=[], plan=plan)
        if plan.bytes > limits.max_read_bytes:
            raise TimeseriesBudgetExceeded(
                f"this request would read about {_human(plan.bytes)} "
                f"({plan.chunks:,} storage chunks of shape {grid.chunk_shape}); "
                f"the limit is {_human(limits.max_read_bytes)}. Use a shorter "
                "time range or a smaller area. Datasets chunked with few time "
                "steps per chunk are expensive to read as long time series."
            )

        accumulators = {
            z.index: _Accumulator(len(t_positions), z.total_cells)
            for z in zones
            if z.coverage != "none"
        }
        nodata = da.rio.nodata
        deadline = (
            started + limits.deadline_seconds if limits.deadline_seconds else None
        )

        for done, block in enumerate(blocks):
            if deadline is not None and time.monotonic() > deadline:
                raise TimeseriesDeadlineExceeded(
                    f"stopped after {done} of {len(blocks)} read blocks "
                    f"({limits.deadline_seconds:.0f} s limit); use a shorter "
                    "time range or a smaller area"
                )
            window = windows[block.window]
            tpos = t_positions[block.steps]
            tsel = (
                slice(int(tpos[0]), int(tpos[-1]) + 1)
                if tpos[-1] - tpos[0] + 1 == tpos.size
                else tpos
            )
            data = np.asarray(
                da.isel({tdim: tsel, "y": window.rows, "x": window.cols}).values,
                dtype="float64",
            )
            for zone in window.zones:
                r = slice(
                    zone.rows.start - window.rows.start,
                    zone.rows.stop - window.rows.start,
                )
                c = slice(
                    zone.cols.start - window.cols.start,
                    zone.cols.stop - window.cols.start,
                )
                accumulators[zone.index].add(block.steps, data[:, r, c], zone, nodata)
            del data

    results = []
    for zone in zones:
        if zone.coverage == "none":
            empty = dict.fromkeys(STAT_NAMES)
            empty.update(valid_pixels=0, masked_pixels=0, valid_percent=0.0)
            results.append(ZoneResult("none", [dict(empty) for _ in groups]))
        else:
            results.append(
                ZoneResult(zone.coverage, accumulators[zone.index].reduce(groups))
            )

    logger.info(
        "timeseries done: %d blocks, %s, %.2f s",
        len(blocks),
        _human(plan.bytes),
        time.monotonic() - started,
    )
    return ZonalTimeseries(labels=labels, zones=results, plan=plan)


def _human(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024:
            return f"{n:.0f} {unit}"
        n /= 1024  # type: ignore[assignment]
    return f"{n:.1f} TiB"


def geometries_from_geojson(obj: Mapping[str, Any]) -> tuple[list[dict], list[dict]]:
    """Split a GeoJSON Geometry/Feature/FeatureCollection into geometries and properties."""
    kind = obj.get("type")
    if kind == "FeatureCollection":
        feats = list(obj.get("features") or [])
    elif kind == "Feature":
        feats = [obj]
    elif kind in ("Polygon", "MultiPolygon", "GeometryCollection"):
        feats = [{"type": "Feature", "geometry": obj, "properties": {}}]
    else:
        raise TimeseriesInputError(
            f"expected a GeoJSON Polygon, MultiPolygon, Feature or "
            f"FeatureCollection, got {kind!r}"
        )
    geoms = []
    for i, f in enumerate(feats):
        g = f.get("geometry")
        if not g:
            raise TimeseriesInputError(f"feature #{i} has no geometry")
        geoms.append(dict(g))
    return geoms, feats


__all__ = [
    "DatasetSpec",
    "Limits",
    "ReadPlan",
    "STAT_NAMES",
    "TimeSelection",
    "ZonalOptions",
    "ZonalTimeseries",
    "ZoneResult",
    "geometries_from_geojson",
    "zonal_timeseries",
]
