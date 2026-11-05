"""Tests for zonal time series: the shared core and both front ends."""

import numpy as np
import pandas as pd
import pytest
import shapely
import xarray as xr

from titiler.multidim.timeseries.core import (
    DatasetSpec,
    Limits,
    ZonalOptions,
    zonal_timeseries,
)
from titiler.multidim.timeseries.errors import (
    TimeseriesBudgetExceeded,
    TimeseriesDeadlineExceeded,
    TimeseriesInputError,
)
from titiler.multidim.timeseries.timesel import TimeSelection

NETCDF = "tests/fixtures/testfile.nc"  # time(5, daily), lat(180), lon(360)
ZARR = "tests/fixtures/zarr_store_v3.zarr"  # time(10, int), lat(36), lon(72)

LIMITS = Limits(
    max_read_bytes=1024**3,
    max_block_bytes=256 * 1024**2,
    max_time_steps=100_000,
    max_features=20,
    deadline_seconds=None,
)

BOX = {
    "type": "Polygon",
    "coordinates": [[[-10, -5], [20, -5], [20, 30], [-10, 30], [-10, -5]]],
}
FEATURE = {"type": "Feature", "properties": {"name": "box"}, "geometry": BOX}


def _mean_reducer(process_id="mean"):
    return {
        "process_graph": {
            "r": {
                "process_id": process_id,
                "arguments": {"data": {"from_parameter": "data"}},
                "result": True,
            }
        }
    }


def _graph(url, variable, geometries, reducer="mean", extent=None, period=None):
    nodes = {
        "load": {
            "process_id": "load_url",
            "arguments": {
                "url": url,
                "format": "NetCDF" if url.endswith(".nc") else "Zarr",
                "options": {"variable": variable},
            },
        }
    }
    last = "load"
    if extent:
        nodes["ft"] = {
            "process_id": "filter_temporal",
            "arguments": {"data": {"from_node": last}, "extent": extent},
        }
        last = "ft"
    if period:
        nodes["atp"] = {
            "process_id": "aggregate_temporal_period",
            "arguments": {
                "data": {"from_node": last},
                "period": period,
                "reducer": _mean_reducer(),
            },
        }
        last = "atp"
    nodes["agg"] = {
        "process_id": "aggregate_spatial",
        "arguments": {
            "data": {"from_node": last},
            "geometries": geometries,
            "reducer": _mean_reducer(reducer),
        },
    }
    nodes["save"] = {
        "process_id": "save_result",
        "arguments": {"data": {"from_node": "agg"}, "format": "JSON"},
        "result": True,
    }
    return {"process": {"process_graph": nodes}}


def _reference(path, variable, geometry, weighted):
    """Brute-force zonal means with plain xarray/shapely."""
    da = xr.open_dataset(path, engine="zarr" if path.endswith(".zarr") else None)[
        variable
    ]
    xx, yy = np.meshgrid(da.lon.values, da.lat.values)
    mask = shapely.intersects_xy(shapely.geometry.shape(geometry), xx, yy)
    w = mask * (np.cos(np.deg2rad(da.lat.values))[:, None] if weighted else 1.0)
    out = []
    for t in range(da.sizes["time"]):
        v = da.isel(time=t).values.astype("float64")
        valid = np.isfinite(v) & mask
        out.append((np.where(valid, v * w, 0)).sum() / np.where(valid, w, 0).sum())
    return np.array(out)


@pytest.fixture
def gappy_zarr(tmp_path):
    """Monthly data, 0..360 longitudes, NaN gaps, small chunks."""
    times = pd.date_range("2020-01-01", periods=12, freq="15D")
    lat = np.arange(-9.5, 10, 1.0)
    lon = np.arange(0, 360, 2.5)
    rng = np.random.default_rng(0)
    data = rng.normal(size=(len(times), len(lat), len(lon)))
    data[2, 5:9, :] = np.nan
    data[7, :, 10:20] = np.nan
    ds = xr.Dataset(
        {"v": (("time", "lat", "lon"), data)},
        coords={"time": times, "lat": lat, "lon": lon},
    )
    path = str(tmp_path / "gappy.zarr")
    ds.to_zarr(path, encoding={"v": {"chunks": (3, 10, 40)}}, zarr_format=3)
    return path


# --------------------------------------------------------------------------
# Core


@pytest.mark.parametrize("weighted", [True, False])
def test_core_matches_reference(weighted):
    """Means equal a brute-force xarray computation."""
    result = zonal_timeseries(
        DatasetSpec(NETCDF, "data"),
        [BOX],
        TimeSelection(),
        limits=LIMITS,
        options=ZonalOptions(area_weighted=weighted),
    )
    means = [s["mean"] for s in result.zones[0].stats]
    np.testing.assert_allclose(means, _reference(NETCDF, "data", BOX, weighted))
    assert result.zones[0].coverage == "center"
    assert len(result.labels) == 5


def test_streaming_blocks_match_single_block(gappy_zarr):
    """Small blocks (one per time chunk, or smaller) give identical results."""
    geoms = [
        BOX,
        {**BOX, "coordinates": [[[100, -5], [120, -5], [120, 5], [100, 5], [100, -5]]]},
    ]
    big = zonal_timeseries(
        DatasetSpec(gappy_zarr, "v"), geoms, TimeSelection(), limits=LIMITS
    )
    tiny = Limits(**{**LIMITS.__dict__, "max_block_bytes": 8 * 40 * 20})
    small = zonal_timeseries(
        DatasetSpec(gappy_zarr, "v"), geoms, TimeSelection(), limits=tiny
    )
    assert len(small.plan.blocks) > len(big.plan.blocks)
    for a, b in zip(big.zones, small.zones):
        for sa, sb in zip(a.stats, b.stats):
            assert sa.keys() == sb.keys()
            for k in sa:
                if sa[k] is None:
                    assert sb[k] is None
                else:
                    assert sa[k] == pytest.approx(sb[k])


def test_nan_gaps_counted(gappy_zarr):
    """Pixels that are NaN count as masked, not as zeros."""
    result = zonal_timeseries(
        DatasetSpec(gappy_zarr, "v"), [BOX], TimeSelection(), limits=LIMITS
    )
    stats = result.zones[0].stats
    assert stats[0]["masked_pixels"] == 0
    assert stats[2]["masked_pixels"] > 0
    assert (
        stats[2]["valid_pixels"] + stats[2]["masked_pixels"] == stats[0]["valid_pixels"]
    )


def test_monthly_mean_is_pooled(gappy_zarr):
    """A monthly mean pools all valid pixels in the month."""
    daily = zonal_timeseries(
        DatasetSpec(gappy_zarr, "v"),
        [BOX],
        TimeSelection(),
        limits=LIMITS,
        options=ZonalOptions(area_weighted=False),
    )
    monthly = zonal_timeseries(
        DatasetSpec(gappy_zarr, "v"),
        [BOX],
        TimeSelection(),
        limits=LIMITS,
        options=ZonalOptions(area_weighted=False),
        period="month",
    )
    assert monthly.labels[0] == "2020-01"
    jan = [i for i, label in enumerate(daily.labels) if label.startswith("2020-01")]
    valid = np.array([daily.zones[0].stats[i]["valid_pixels"] for i in jan])
    means = np.array([daily.zones[0].stats[i]["mean"] for i in jan])
    assert monthly.zones[0].stats[0]["mean"] == pytest.approx(
        (means * valid).sum() / valid.sum()
    )


def test_chunk_estimate_and_longitude_mapping(gappy_zarr):
    """The plan counts storage chunks, through the 0..360 -> -180..180 shift."""
    # lon 0..10 (east of 0) and lat -5..5: one lat chunk, one lon chunk, 4 time chunks
    east = {
        "type": "Polygon",
        "coordinates": [[[1, -4], [9, -4], [9, 4], [1, 4], [1, -4]]],
    }
    plan = zonal_timeseries(
        DatasetSpec(gappy_zarr, "v"),
        [east],
        TimeSelection(),
        limits=LIMITS,
        dry_run=True,
    ).plan
    assert plan.chunks == 4 * 2 * 1  # lat -4..4 spans both lat chunks of 10
    assert plan.bytes == plan.chunks * 3 * 10 * 40 * 8
    # a polygon west of 0 is stored at lon 350..360, the last lon chunk
    west = {
        "type": "Polygon",
        "coordinates": [[[-9, 1], [-1, 1], [-1, 4], [-9, 4], [-9, 1]]],
    }
    plan = zonal_timeseries(
        DatasetSpec(gappy_zarr, "v"),
        [west],
        TimeSelection(),
        limits=LIMITS,
        dry_run=True,
    ).plan
    assert plan.chunks == 4 * 1 * 1


def test_union_window_for_nearby_features(gappy_zarr):
    """Features in the same chunks share one window; distant ones do not."""
    a = {"type": "Polygon", "coordinates": [[[1, 1], [3, 1], [3, 3], [1, 3], [1, 1]]]}
    b = {"type": "Polygon", "coordinates": [[[5, 1], [7, 1], [7, 3], [5, 3], [5, 1]]]}
    far = {
        "type": "Polygon",
        "coordinates": [[[150, 1], [152, 1], [152, 3], [150, 3], [150, 1]]],
    }
    near = zonal_timeseries(
        DatasetSpec(gappy_zarr, "v"),
        [a, b],
        TimeSelection(),
        limits=LIMITS,
        dry_run=True,
    )
    apart = zonal_timeseries(
        DatasetSpec(gappy_zarr, "v"),
        [a, far],
        TimeSelection(),
        limits=LIMITS,
        dry_run=True,
    )
    assert len(near.plan.windows) == 1
    assert len(apart.plan.windows) == 2


def test_budget_rejects_before_reading(gappy_zarr, monkeypatch):
    """Over-budget plans raise without reading any block."""
    reads = []
    monkeypatch.setattr(
        "titiler.multidim.timeseries.core._Accumulator.add",
        lambda *a, **k: reads.append(1),
    )
    limits = Limits(**{**LIMITS.__dict__, "max_read_bytes": 1000})
    with pytest.raises(TimeseriesBudgetExceeded, match="would read about"):
        zonal_timeseries(
            DatasetSpec(gappy_zarr, "v"), [BOX], TimeSelection(), limits=limits
        )
    assert reads == []


def test_deadline():
    """The deadline is checked between blocks."""
    limits = Limits(**{**LIMITS.__dict__, "deadline_seconds": 1e-9})
    with pytest.raises(TimeseriesDeadlineExceeded):
        zonal_timeseries(
            DatasetSpec(NETCDF, "data"), [BOX], TimeSelection(), limits=limits
        )


def test_small_polygon_falls_back_to_touched():
    """A polygon inside one cell uses that cell and says so."""
    tiny = {
        "type": "Polygon",
        "coordinates": [
            [[10.1, 10.1], [10.2, 10.1], [10.2, 10.2], [10.1, 10.2], [10.1, 10.1]]
        ],
    }
    result = zonal_timeseries(
        DatasetSpec(NETCDF, "data"), [tiny], TimeSelection(), limits=LIMITS
    )
    assert result.zones[0].coverage == "touched"
    assert result.zones[0].stats[0]["valid_pixels"] == 1


def test_numeric_time_and_where():
    """Integer time coordinates select by value; where= masks like tiles do."""
    plain = zonal_timeseries(
        DatasetSpec(ZARR, "CDD0"),
        [BOX],
        TimeSelection(start="2", end="5"),
        limits=LIMITS,
    )
    assert plain.labels == ["2", "3", "4", "5"]
    masked = zonal_timeseries(
        DatasetSpec(ZARR, "CDD0", where=("FROST_DAYS>0.5",)),
        [BOX],
        TimeSelection(start="2", end="5"),
        limits=LIMITS,
    )
    assert all(
        m["valid_pixels"] <= p["valid_pixels"]
        for m, p in zip(masked.zones[0].stats, plain.zones[0].stats)
    )


def test_input_errors():
    """Invalid requests raise input errors."""
    with pytest.raises(TimeseriesInputError, match="matches no time steps"):
        zonal_timeseries(
            DatasetSpec(NETCDF, "data"),
            [BOX],
            TimeSelection(start="2030-01-01"),
            limits=LIMITS,
        )
    with pytest.raises(TimeseriesInputError, match="exactly one non-spatial"):
        zonal_timeseries(
            DatasetSpec(NETCDF, "data", sel=("time=2020-01-01",)),
            [BOX],
            TimeSelection(),
            limits=LIMITS,
        )
    with pytest.raises(TimeseriesInputError, match="no area"):
        zonal_timeseries(
            DatasetSpec(NETCDF, "data"),
            [{"type": "Point", "coordinates": [0, 0]}],
            TimeSelection(),
            limits=LIMITS,
        )
    with pytest.raises(TimeseriesInputError, match="cannot read"):
        zonal_timeseries(
            DatasetSpec(NETCDF, "nope"), [BOX], TimeSelection(), limits=LIMITS
        )


# --------------------------------------------------------------------------
# Front ends


def test_rest_unweighted_matches_existing_statistics(app):
    """With area_weighted=false, each step's mean equals GET-style /statistics."""
    params = {"url": NETCDF, "variable": "data"}
    ts = app.post(
        "/timeseries/statistics",
        params={**params, "area_weighted": "false"},
        json=FEATURE,
    )
    assert ts.status_code == 200
    body = ts.json()
    assert body["properties"]["name"] == "box"
    for label, stats in body["properties"]["statistics"].items():
        single = app.post(
            "/statistics", params={**params, "sel": f"time={label}"}, json=FEATURE
        ).json()["properties"]["statistics"]["b1"]
        assert stats["b1"]["mean"] == pytest.approx(single["mean"])
        assert stats["b1"]["count"] == single["count"]


@pytest.mark.parametrize(
    "reducer,stat",
    [
        ("mean", "mean"),
        ("min", "min"),
        ("max", "max"),
        ("sd", "sd"),
        ("count", "valid_pixels"),
    ],
)
def test_openeo_matches_rest(app, reducer, stat):
    """Both front ends return the same numbers for the same request."""
    rest = app.post(
        "/timeseries/statistics",
        params={"url": NETCDF, "variable": "data"},
        json=FEATURE,
    ).json()
    oeo = app.post("/openeo/result", json=_graph(NETCDF, "data", FEATURE, reducer))
    assert oeo.status_code == 200, oeo.text
    values = oeo.json()["features"][0]["properties"]["values"]
    assert values.keys() == rest["properties"]["statistics"].keys()
    for label, value in values.items():
        assert value == rest["properties"]["statistics"][label]["b1"][stat]


def test_openeo_time_filter_end_is_exclusive(app):
    """filter_temporal excludes its end; time_range includes it."""
    rest = app.post(
        "/timeseries/statistics",
        params={
            "url": NETCDF,
            "variable": "data",
            "time_range": "2020-01-02/2020-01-03",
        },
        json=FEATURE,
    ).json()["properties"]["statistics"]
    oeo = app.post(
        "/openeo/result",
        json=_graph(NETCDF, "data", FEATURE, extent=["2020-01-02", "2020-01-04"]),
    ).json()["features"][0]["properties"]["values"]
    assert list(oeo) == list(rest) == ["2020-01-02T00:00:00", "2020-01-03T00:00:00"]


def test_openeo_monthly_matches_rest(app):
    """aggregate_temporal_period equals temporal_resolution."""
    rest = app.post(
        "/timeseries/statistics",
        params={"url": NETCDF, "variable": "data", "temporal_resolution": "month"},
        json=FEATURE,
    ).json()["properties"]["statistics"]
    oeo = app.post(
        "/openeo/result", json=_graph(NETCDF, "data", FEATURE, period="month")
    ).json()
    assert oeo["features"][0]["properties"]["values"] == {
        "2020-01": rest["2020-01"]["b1"]["mean"]
    }


def test_rest_feature_collection_and_dry_run(app):
    """FeatureCollections keep their features; dry runs return the plan."""
    fc = {
        "type": "FeatureCollection",
        "features": [FEATURE, {**FEATURE, "properties": {"name": "two"}}],
    }
    r = app.post(
        "/timeseries/statistics", params={"url": NETCDF, "variable": "data"}, json=fc
    )
    assert [f["properties"]["name"] for f in r.json()["features"]] == ["box", "two"]
    dry = app.post(
        "/timeseries/statistics",
        params={"url": NETCDF, "variable": "data", "dry_run": "true"},
        json=FEATURE,
    ).json()
    assert dry["within_budget"] is True and dry["time_steps"] == 5


def test_rest_errors(app):
    """REST errors use FastAPI's detail format."""
    r = app.post(
        "/timeseries/statistics",
        params={"url": NETCDF, "variable": "data", "time_range": "2030-01-01/.."},
        json=FEATURE,
    )
    assert r.status_code == 400 and "no time steps" in r.json()["detail"]
    r = app.post(
        "/timeseries/statistics",
        params={"url": [NETCDF, NETCDF], "variable": "data"},
        json=FEATURE,
    )
    assert r.status_code == 400


def test_openeo_errors(app):
    """openEO errors use openEO's code/message format."""
    graph = _graph(NETCDF, "data", FEATURE, reducer="median")
    r = app.post("/openeo/result", json=graph)
    assert r.status_code == 400 and r.json()["code"] == "ProcessParameterInvalid"

    graph = _graph(NETCDF, "data", FEATURE)
    graph["process"]["process_graph"]["load"]["process_id"] = "load_collection"
    r = app.post("/openeo/result", json=graph)
    assert r.json()["code"] == "ProcessUnsupported"

    graph = _graph(NETCDF, "data", FEATURE, reducer="min", period="month")
    r = app.post("/openeo/result", json=graph)
    assert r.status_code == 400 and "mean" in r.json()["message"]

    graph = _graph(NETCDF, "data", FEATURE, extent=["2030-01-01", None])
    r = app.post("/openeo/result", json=graph)
    assert r.status_code == 400 and "no time steps" in r.json()["message"]


def test_openeo_discovery(app):
    """Capabilities and process discovery."""
    caps = app.get("/openeo/").json()
    assert caps["api_version"] == "1.2.0"
    assert {"path": "/result", "methods": ["POST"]} in caps["endpoints"]
    ids = {p["id"] for p in app.get("/openeo/processes").json()["processes"]}
    assert {"load_url", "aggregate_spatial", "save_result", "mean"} <= ids
