"""Offline unit tests for Lee speckle filter, Otsu thresholding, and IR raster ingestion."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from disaster_intel.adapters.cog_reader import lee_speckle_filter, otsu_threshold
from disaster_intel.adapters.insat import INSATAdapter
from disaster_intel.adapters.sentinel1 import Sentinel1Adapter, power_to_db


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

