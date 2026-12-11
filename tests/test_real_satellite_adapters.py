"""Offline unit tests for Lee speckle filter, Otsu thresholding, and IR raster ingestion."""

from __future__ import annotations

import bz2
import math
import struct
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from disaster_intel.adapters.cog_reader import lee_speckle_filter, otsu_threshold
from disaster_intel.adapters.himawari_hsd import sample_2d_ir_swath
from disaster_intel.adapters.insat import INSATAdapter
from disaster_intel.adapters.sentinel1 import Sentinel1Adapter, power_to_db
from disaster_intel.clock import FakeClock
from disaster_intel.grid import CoastalGrid


@pytest.mark.unit
def test_lee_speckle_filter_reduces_variance_on_noisy_patch() -> None:
    rng = np.random.default_rng(42)
    # Uniform target with multiplicative gamma speckle around amplitude 0.25
    speckle = rng.gamma(shape=4.0, scale=0.25, size=(64, 64))
    noisy = 0.25 * speckle
    filtered = lee_speckle_filter(noisy, window_size=5)
    assert filtered.shape == noisy.shape
    assert np.all(np.isfinite(filtered))
    assert float(np.std(filtered)) < 0.65 * float(np.std(noisy))
    assert float(np.median(filtered)) == pytest.approx(0.25, abs=0.04)


@pytest.mark.unit
def test_otsu_threshold_separates_bimodal_water_and_land_db() -> None:
    rng = np.random.default_rng(7)
    water_db = rng.normal(-24.0, 1.5, size=2000)
    land_db = rng.normal(-10.5, 1.5, size=2000)
    combined = np.concatenate([water_db, land_db])
    thresh = otsu_threshold(combined)
    assert -20.5 <= thresh <= -14.5

    # Unimodal dense forest must fall back safely to default -18 dB
    unimodal_forest = rng.normal(-10.0, 0.4, size=500)
    assert otsu_threshold(unimodal_forest, default_db=-18.0) == -18.0


@pytest.mark.unit
def test_sentinel1_projected_utm_power_geotiff_and_ephemeral_cleanup(tmp_path: Path) -> None:
    # Create an authentic UTM Zone 43N raster around Shirur (432275 E, 1614576 N)
    # Top half: calm water (gamma0 = 0.004 -> -23.98 dB); bottom half: land (0.08 -> -10.97 dB)
    tif_path = tmp_path / "shirur_rtc_test.tif"
    arr = np.full((60, 60), 0.08, dtype=np.float32)
    arr[:30, :] = 0.004
    transform = from_origin(431500.0, 1616000.0, 50.0, 50.0)
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=60,
        width=60,
        count=1,
        dtype="float32",
        crs="EPSG:32643",
        transform=transform,
    ) as dst:
        dst.write(arr, 1)

    adapter = Sentinel1Adapter()
    ts = datetime(2024, 8, 23, 0, 56, tzinfo=UTC)
    readings = adapter.process_geotiff(
        tif_path,
        timestamp=ts,
        ephemeral=True,
        step=2,
        is_power=True,
        apply_lee_filter=True,
        adaptive_otsu=True,
        filter_to_grid=True,
    )
    assert not tif_path.exists()  # Zero Disk Retention
    assert len(readings) >= 2
    assert power_to_db(0.01) == pytest.approx(-20.0)
    assert any(
        r.variable == "sar_water_fraction" and 0.0 < r.value < 1.0 for r in readings
    )


@pytest.mark.unit
def test_insat_geotiff_and_3hour_gridsat_cooling_rate(tmp_path: Path) -> None:
    tif1 = tmp_path / "ir_t0.tif"
    tif2 = tmp_path / "ir_t1.tif"
    # Small raster centered on Shirur (14.60 N, 74.37 E)
    transform = from_origin(74.20, 14.80, 0.07, 0.07)
    arr1 = np.full((6, 6), 245.0, dtype=np.float32)
    arr2 = np.full((6, 6), 215.0, dtype=np.float32)  # -30K over 3 hours -> -2.5 K/15min
    for path, arr in ((tif1, arr1), (tif2, arr2)):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=6,
            width=6,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=transform,
        ) as dst:
            dst.write(arr, 1)

    adapter = INSATAdapter(max_cooling_gap_min=240.0)
    t0 = datetime(2024, 7, 15, 12, 0, tzinfo=UTC)
    t1 = t0 + timedelta(hours=3)
    r1 = adapter.process_geotiff(tif1, timestamp=t0, bbox=(74.1, 14.3, 74.8, 14.9), ephemeral=True)
    r2 = adapter.process_geotiff(tif2, timestamp=t1, bbox=(74.1, 14.3, 74.8, 14.9), ephemeral=True)

    assert not tif1.exists()
    assert not tif2.exists()
    tbs_t1 = [r.value for r in r2 if r.variable == "insat_cloud_top_tb"]
    cools_t1 = [r.value for r in r2 if r.variable == "insat_convective_cooling_rate"]
    assert len(tbs_t1) > 0 and len(r1) > 0
    assert tbs_t1[0] == pytest.approx(215.0, abs=0.1)
    assert cools_t1[0] == pytest.approx(-2.5, abs=0.1)


def _build_synthetic_hsd_bz2(target_tb_k: float) -> bytes:
    """Construct a minimal authentic JMA Himawari-9 B13 S0410 HSD binary (.DAT.bz2)."""
    ncols, nlines, first_line = 5500, 550, 1651
    cwl_um = 10.407
    rad_gain = -0.00202
    rad_offset = 15.80
    c0, c1, c2 = 0.0, 1.0, 0.0
    c_light = 299792458.0
    h_planck = 6.62606957e-34
    k_boltz = 1.3806488e-23
    lam_m = cwl_um * 1e-6

    # Forward Planck: Tb -> radiance W/(m^2 sr um) -> integer count
    rad_si = (2.0 * h_planck * c_light**2 / lam_m**5) / (
        math.exp(h_planck * c_light / (k_boltz * lam_m * target_tb_k)) - 1.0
    )
    rad = rad_si * 1e-6
    count_val = round((rad - rad_offset) / rad_gain)

    l1, l2, l3, l4, l5, l6, l7 = 282, 50, 127, 139, 147, 50, 47
    total_hdr_len = l1 + l2 + l3 + l4 + l5 + l6 + l7

    buf = bytearray(total_hdr_len)
    buf[0] = 1
    struct.pack_into("<H", buf, 1, l1)
    struct.pack_into("<I", buf, 70, total_hdr_len)

    off = l1
    buf[off] = 2
    struct.pack_into("<HHHHH", buf, off + 1, l2, 16, ncols, nlines, 0)

    off += l2
    buf[off] = 3
    struct.pack_into("<H", buf, off + 1, l3)
    struct.pack_into(
        "<dIIffddd",
        buf,
        off + 3,
        140.7,
        20466275,
        20466275,
        2750.5,
        2750.5,
        42164.0,
        6378.137,
        6356.7523,
    )

    off += l3
    buf[off] = 4
    struct.pack_into("<H", buf, off + 1, l4)

    off += l4
    buf[off] = 5
    struct.pack_into("<H", buf, off + 1, l5)
    struct.pack_into("<HdHHHdd", buf, off + 3, 13, cwl_um, 12, 65535, 65534, rad_gain, rad_offset)
    struct.pack_into(
        "<ddddddddd",
        buf,
        off + 35,
        c0,
        c1,
        c2,
        0.0,
        1.0,
        0.0,
        c_light,
        h_planck,
        k_boltz,
    )

    off += l5
    buf[off] = 6
    struct.pack_into("<H", buf, off + 1, l6)

    off += l6
    buf[off] = 7
    struct.pack_into("<HBBH", buf, off + 1, l7, 10, 4, first_line)

    pixels = np.full((nlines, ncols), count_val, dtype="<u2")
    return bz2.compress(bytes(buf) + pixels.tobytes())


@pytest.mark.unit
def test_himawari_hsd_cgms_planck_and_live_cooling_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify binary HSD unpack, CGMS geolocation, Planck calibration, and 10-min dTb/dt."""
    t0 = datetime(2026, 12, 11, 13, 30, tzinfo=UTC)
    t1 = t0 + timedelta(minutes=10)
    hsd_scan0 = _build_synthetic_hsd_bz2(245.0)
    hsd_scan1 = _build_synthetic_hsd_bz2(225.0)  # -20 K over 10 min => -30.0 K/15min

    url_map = {
        "20261211_1330": hsd_scan0,
        "20261211_1340": hsd_scan1,
    }

    def fake_get(self: object, url: str) -> object:
        del self
        resp = MagicMock()
        for stamp, payload in url_map.items():
            if stamp in url:
                resp.status_code = 200
                resp.content = payload
                return resp
        resp.status_code = 404
        resp.content = b""
        return resp

    monkeypatch.setattr("httpx.Client.get", fake_get)

    clock = FakeClock(datetime(2026, 12, 11, 13, 52, tzinfo=UTC))
    adapter = INSATAdapter(clock=clock)
    meta, readings = adapter.fetch_live_ir(
        lookback_minutes=60,
        num_scans=2,
        bbox=(74.25, 14.48, 74.50, 14.72),
    )

    assert len(meta["scans"]) == 2
    assert meta["latest_scan_utc"] == t1.isoformat()
    assert meta["lag_minutes"] == pytest.approx(12.0, abs=0.1)

    t1_tbs = [r for r in readings if r.timestamp == t1 and r.variable == "insat_cloud_top_tb"]
    t1_cool = [
        r for r in readings if r.timestamp == t1 and r.variable == "insat_convective_cooling_rate"
    ]
    assert len(t1_tbs) > 5
    assert all(r.source == "himawari-9-b13" for r in t1_tbs)
    assert t1_tbs[0].value == pytest.approx(225.0, abs=0.25)
    assert t1_cool[0].value == pytest.approx(-30.0, abs=0.4)


@pytest.mark.unit
def test_sample_2d_ir_swath_geolocates_curvilinear_grid() -> None:
    """Verify 2D (H, W) lat/lon swath sampling for INSAT-3D L1B & GMGSI grids."""
    grid = CoastalGrid(use_cache=True)
    lat_1d = np.linspace(14.3, 14.9, 16)
    lon_1d = np.linspace(74.1, 74.8, 16)
    lon_2d, lat_2d = np.meshgrid(lon_1d, lat_1d)
    tb_2d = np.full(lat_2d.shape, 212.5, dtype=np.float64)

    items = sample_2d_ir_swath(tb_2d, lat_2d, lon_2d, grid=grid, bbox=(74.25, 14.48, 74.50, 14.72))
    assert len(items) > 0
    assert all(it["cloud_top_tb"] == pytest.approx(212.5) for it in items)


