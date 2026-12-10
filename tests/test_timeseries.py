"""Tests for the /timeseries endpoints."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from titiler.multidim.timeseries import (
    TemporalMode,
    TimeseriesParams,
    TimeStep,
    compute_timeseries_statistics,
    generate_datetime_ranges,
    resolve_timesteps,
)

BOX = {
    "type": "Feature",
    "properties": {"name": "box"},
    "geometry": {
        "type": "Polygon",
        "coordinates": [[[-10, -10], [10, -10], [10, 10], [-10, 10], [-10, -10]]],
    },
}
TRIANGLE = {
    "type": "Feature",
    "properties": {},
    "geometry": {
        "type": "Polygon",
        "coordinates": [[[-20, -15], [25, -15], [0, 30], [-20, -15]]],
    },
}


def _dataset(times, calendar=None):
    """1-degree global grid, latitude ascending; value = day number + lat/100."""
    lat = np.arange(-89.5, 90, 1.0)
    lon = np.arange(-179.5, 180, 1.0)
    data = (
        np.arange(len(times), dtype="float32")[:, None, None]
        + (lat / 100).astype("float32")[None, :, None]
        + np.zeros((1, 1, lon.size), dtype="float32")
    )
    # a hole of missing data on the first day
    data[0, (lat > 0) & (lat < 5), :] = np.nan
    ds = xr.Dataset(
        {"value": (("time", "lat", "lon"), data)},
        coords={"time": times, "lat": lat, "lon": lon},
    )
    if calendar:
        ds.time.encoding.update(
            {"calendar": calendar, "units": "days since 2000-01-01"}
        )
    return ds


@pytest.fixture
def daily_nc(tmp_path):
    """Ten daily steps starting 2020-01-01."""
    path = tmp_path / "daily.nc"
    _dataset(pd.date_range("2020-01-01", periods=10, freq="D")).to_netcdf(path)
    return str(path)


@pytest.fixture
def noleap_nc(tmp_path):
    """Ten daily steps on a noleap calendar, across the end of February."""
    path = tmp_path / "noleap.nc"
    times = xr.date_range(
        "2001-02-24", periods=10, freq="D", calendar="noleap", use_cftime=True
    )
    _dataset(times, calendar="noleap").to_netcdf(path)
    return str(path)


def test_generate_datetime_ranges():
    start, end = datetime(2020, 1, 1), datetime(2020, 1, 5)
    assert generate_datetime_ranges(start, end, "P2D") == [
        (datetime(2020, 1, 1), datetime(2020, 1, 2, 23, 59, 59)),
        (datetime(2020, 1, 3), datetime(2020, 1, 5)),
    ]
    assert generate_datetime_ranges(start, end, "P2D", TemporalMode.point) == [
        (datetime(2020, 1, 1),),
        (datetime(2020, 1, 3),),
        (datetime(2020, 1, 5),),
    ]
    # calendar months
    assert (
        len(generate_datetime_ranges(datetime(2020, 1, 1), datetime(2021, 1, 1), "P1M"))
        == 12
    )


@pytest.mark.parametrize("step", ["P0D", "-P1D", "1 day"])
def test_generate_datetime_ranges_bad_step(step):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as e:
        generate_datetime_ranges(datetime(2020, 1, 1), datetime(2020, 2, 1), step)
    assert e.value.status_code == 400


def test_generate_datetime_ranges_limit():
    from fastapi import HTTPException

    with pytest.raises(HTTPException):
        generate_datetime_ranges(
            datetime(2000, 1, 1), datetime(2020, 1, 1), "PT1S", limit=100
        )


def test_resolve_timesteps():
    times = pd.date_range("2020-01-01", periods=10, freq="D")

    def keys(**kwargs):
        return [
            (s.key, s.indices)
            for s in resolve_timesteps(times, TimeseriesParams(**kwargs))
        ]

    assert len(keys()) == 10
    assert keys(temporal="2020-01-03/2020-01-04") == [
        ("2020-01-03T00:00:00", (2,)),
        ("2020-01-04T00:00:00", (3,)),
    ]
    # nearest time for points; points outside the dataset range are left out
    assert keys(temporal="2020-01-03T13:00:00Z,2019-12-31,2020-02-01") == [
        ("2020-01-03T13:00:00", (3,))
    ]
    # open-ended intervals stop at the dataset's ends
    assert keys(temporal="../2020-01-02") == [
        ("2020-01-01T00:00:00", (0,)),
        ("2020-01-02T00:00:00", (1,)),
    ]
    assert keys(temporal="2020-01-09/..", step="P1D", temporal_mode="point") == [
        ("2020-01-09T00:00:00", (8,)),
        ("2020-01-10T00:00:00", (9,)),
    ]
    # intervals without a dataset time are left out
    assert keys(temporal="2020-01-01/2020-01-10T12:00:00", step="P3D") == [
        ("2020-01-01T00:00:00/2020-01-03T23:59:59", (0, 1, 2)),
        ("2020-01-04T00:00:00/2020-01-06T23:59:59", (3, 4, 5)),
        ("2020-01-07T00:00:00/2020-01-09T23:59:59", (6, 7, 8)),
        ("2020-01-10T00:00:00/2020-01-10T12:00:00", (9,)),
    ]
    assert keys(temporal="2021-01-01/2021-02-01", step="P1D") == []


def test_compute_timeseries_statistics_batches():
    """Batched reads give the same statistics as one read."""
    rng = np.random.default_rng(0)
    da = xr.DataArray(
        rng.random((6, 4, 5)).astype("float32"),
        dims=("time", "y", "x"),
        coords={
            "time": pd.date_range("2020-01-01", periods=6),
            "y": [3, 2, 1, 0],
            "x": range(5),
        },
    )
    coverage = np.ones((4, 5))
    coverage[0, 0] = 0
    steps = [
        TimeStep("a", (0, 1, 2)),
        TimeStep("b", (4,)),
        TimeStep("c", (1, 5)),
    ]
    whole = compute_timeseries_statistics(da, steps, coverage)
    one_slice = compute_timeseries_statistics(da, steps, coverage, batch_bytes=1)
    assert whole == one_slice
    assert list(whole) == ["a", "b", "c"]
    assert whole["b"]["b1"]["mean"] == pytest.approx(
        np.ma.masked_array(da.values[4], mask=coverage == 0).mean()
    )


def test_timeseries_steps(app, daily_nc):
    response = app.get(
        "/timeseries",
        params={
            "url": daily_nc,
            "variable": "value",
            "temporal": "2020-01-01/2020-01-05",
            "step": "P2D",
        },
    )
    assert response.status_code == 200, response.text
    assert response.json() == [
        {
            "temporal": "2020-01-01T00:00:00/2020-01-02T23:59:59",
            "times": ["2020-01-01T00:00:00", "2020-01-02T00:00:00"],
        },
        {
            "temporal": "2020-01-03T00:00:00/2020-01-05T00:00:00",
            "times": [
                "2020-01-03T00:00:00",
                "2020-01-04T00:00:00",
                "2020-01-05T00:00:00",
            ],
        },
    ]


def test_timeseries_steps_cftime(app, noleap_nc):
    response = app.get(
        "/timeseries",
        params={
            "url": noleap_nc,
            "variable": "value",
            "temporal": "2001-02-27/2001-03-02",
        },
    )
    assert response.status_code == 200, response.text
    # no February 29 in a noleap calendar
    assert [s["temporal"] for s in response.json()] == [
        "2001-02-27T00:00:00",
        "2001-02-28T00:00:00",
        "2001-03-01T00:00:00",
        "2001-03-02T00:00:00",
    ]


def test_timeseries_non_datetime_time(app):
    response = app.get(
        "/timeseries",
        params={"url": "tests/fixtures/zarr_store_v3.zarr", "variable": "CDD0"},
    )
    assert response.status_code == 400
    assert "decoded datetime" in response.json()["detail"]
