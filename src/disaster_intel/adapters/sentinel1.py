"""Increment 14 — Sentinel-1 C-SAR Radar Adapter and All-Weather Water Masking.

Provides:
- Linear amplitude to decibel backscatter calibration:
  sigma0 = 10 * log10(amplitude^2) = 20 * log10(amplitude)
- Specular water thresholding: calm open water backscatter <= -18 dB
- Spatial pooling: aggregation of radar pixels into H3 Res-7 cells
- Adapter producing RawReadings for sar_water_fraction and sar_vh_backscatter_db
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from disaster_intel.adapters.base import (
    AdapterMetrics,
    ParseError,
    SourceAdapter,
    SourceError,
)
from disaster_intel.clock import Clock, SystemClock
from disaster_intel.grid import CoastalGrid
from disaster_intel.models import PointGeometry, RawReading

if TYPE_CHECKING:
    from collections.abc import Sequence

WATER_THRESHOLD_DB: float = -18.0


def amplitude_to_db(amplitude: float) -> float:
    """Convert linear radar amplitude to backscatter sigma0 in decibels (dB).

    Formula:
        sigma0 = 10 * log10(amplitude^2) = 20 * log10(amplitude)

    Raises:
        ValueError: If amplitude is non-positive or non-finite.
    """
    if not math.isfinite(amplitude) or amplitude <= 0.0:
        raise ValueError(f"Amplitude must be a positive finite float, got {amplitude}")
    return 20.0 * math.log10(amplitude)


def power_to_db(power: float) -> float:
    """Convert linear RTC intensity / gamma0 power to decibels (dB): 10 * log10(power)."""
    if not math.isfinite(power) or power <= 0.0:
        raise ValueError(f"Power must be a positive finite float, got {power}")
    return 10.0 * math.log10(power)


from disaster_intel.adapters.cog_reader import (  # noqa: E402
    get_mpc_sas_token,
    lee_speckle_filter,
    otsu_threshold,
    read_cog_window,
    sign_mpc_href,
)


def db_to_amplitude(db: float) -> float:
    """Convert backscatter sigma0 in decibels (dB) back to linear amplitude.

    Formula:
        amplitude = 10^(db / 20)
    """
    if not math.isfinite(db):
        raise ValueError(f"dB value must be a finite float, got {db}")
    return float(10.0 ** (db / 20.0))


def classify_water(vh_db: float, threshold_db: float = WATER_THRESHOLD_DB) -> bool:
    """Classify a radar pixel as open water based on specular reflection.

    Calm open water reflects the C-band radar beam specularly away from the receiver,
    yielding very low cross-polarization backscatter (typically <= -18 dB).
    Rough or vegetated terrain produces diffuse scattering (typically > -18 dB).
    """
    return vh_db <= threshold_db


@dataclass(frozen=True, slots=True)
class Sentinel1Pixel:
    """Single geo-located radar pixel reading."""

    lat: float
    lon: float
    vh_amplitude: float
    vv_amplitude: float | None = None


@dataclass(frozen=True, slots=True)
class Sentinel1CellAggregate:
    """Aggregated radar statistics for an H3 Res-7 cell."""

    cell: str
    timestamp: datetime
    water_fraction: float
    mean_vh_db: float
    pixel_count: int
    water_pixel_count: int


class Sentinel1Adapter(SourceAdapter):
    """Source adapter for Sentinel-1 C-Band Synthetic Aperture Radar (SAR) GRD products."""

    source_name: str = "sentinel-1"

    def __init__(
        self,
        grid: CoastalGrid | None = None,
        water_threshold_db: float = WATER_THRESHOLD_DB,
        clock: Clock | None = None,
    ) -> None:
        self.grid = grid or CoastalGrid(use_cache=True)
        self.water_threshold_db = water_threshold_db
        self.clock = clock or SystemClock()
        self.metrics = AdapterMetrics()

    def aggregate_pixels(
        self,
        pixels: Sequence[Sentinel1Pixel],
        timestamp: datetime,
        *,
        is_power: bool = False,
        water_threshold_db: float | None = None,
        filter_to_grid: bool = False,
    ) -> list[Sentinel1CellAggregate]:
        """Group radar pixels by H3 Res-7 cell and compute water fraction and mean backscatter."""
        cell_pixels: dict[str, list[float]] = defaultdict(list)
        cell_water: dict[str, int] = defaultdict(int)
        thresh = self.water_threshold_db if water_threshold_db is None else water_threshold_db

        for p in pixels:
            if not (-90.0 <= p.lat <= 90.0 and -180.0 <= p.lon <= 180.0):
                self.metrics.record_skip("invalid_coordinate")
                continue
            if not math.isfinite(p.vh_amplitude) or p.vh_amplitude <= 0.0:
                self.metrics.record_skip("invalid_amplitude")
                continue

            vh_db = power_to_db(p.vh_amplitude) if is_power else amplitude_to_db(p.vh_amplitude)
            cell = self.grid.latlng_to_cell(p.lat, p.lon)
            if filter_to_grid and cell not in self.grid:
                continue
            cell_pixels[cell].append(vh_db)
            if classify_water(vh_db, thresh):
                cell_water[cell] += 1

        aggregates: list[Sentinel1CellAggregate] = []
        for cell, dbs in cell_pixels.items():
            count = len(dbs)
            water_count = cell_water[cell]
            water_frac = water_count / count if count > 0 else 0.0
            mean_db = sum(dbs) / count if count > 0 else 0.0

            aggregates.append(
                Sentinel1CellAggregate(
                    cell=cell,
                    timestamp=timestamp,
                    water_fraction=water_frac,
                    mean_vh_db=mean_db,
                    pixel_count=count,
                    water_pixel_count=water_count,
                )
            )

        return aggregates

    def parse_payload(self, payload: Any) -> list[RawReading]:
        """Parse raw Sentinel-1 scene JSON payload into domain RawReading objects."""
        if not isinstance(payload, dict):
            self.metrics.record_parse_error()
            raise ParseError("Payload must be a JSON dictionary")

        raw_ts = payload.get("timestamp")
        if not raw_ts or not isinstance(raw_ts, str):
            self.metrics.record_parse_error()
            raise ParseError("Payload missing valid ISO-8601 'timestamp' field")

        try:
            ts = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
            ts = ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)
        except Exception as e:
            self.metrics.record_parse_error()
            raise ParseError(f"Invalid timestamp format '{raw_ts}': {e}") from e

        pixel_data = payload.get("pixels") if "pixels" in payload else payload.get("readings")
        if pixel_data is None:
            self.metrics.record_parse_error()
            raise ParseError("Payload missing 'pixels' or 'readings' array")

        if not isinstance(pixel_data, list) or len(pixel_data) == 0:
            self.metrics.record_parse_error()
            raise ParseError("Sentinel-1 payload contains empty or invalid pixel list")

        parsed_pixels: list[Sentinel1Pixel] = []
        for item in pixel_data:
            if not isinstance(item, dict):
                self.metrics.record_skip("malformed_pixel")
                continue
            lat = item.get("lat")
            lon = item.get("lon")
            vh_amp = item.get("vh_amplitude")
            vv_amp = item.get("vv_amplitude")

            if lat is None or lon is None or vh_amp is None:
                self.metrics.record_skip("missing_pixel_fields")
                continue

            try:
                p_lat = float(lat)
                p_lon = float(lon)
                p_vh = float(vh_amp)
                p_vv = float(vv_amp) if vv_amp is not None else None
            except (ValueError, TypeError):
                self.metrics.record_skip("invalid_pixel_types")
                continue

            parsed_pixels.append(
                Sentinel1Pixel(
                    lat=p_lat,
                    lon=p_lon,
                    vh_amplitude=p_vh,
                    vv_amplitude=p_vv,
                )
            )

        if not parsed_pixels:
            self.metrics.record_parse_error()
            raise ParseError("No valid pixels found in Sentinel-1 payload")

        aggregates = self.aggregate_pixels(parsed_pixels, ts)

        readings: list[RawReading] = []
        for agg in aggregates:
            cell_lat, cell_lon = self.grid.cell_to_latlng(agg.cell)
            geom = PointGeometry(lat=cell_lat, lon=cell_lon)

            # 1. sar_water_fraction reading
            readings.append(
                RawReading(
                    source=self.source_name,
                    variable="sar_water_fraction",
                    value=agg.water_fraction,
                    timestamp=agg.timestamp,
                    geometry=geom,
                    unit="fraction",
                )
            )

            # 2. sar_vh_backscatter_db reading
            readings.append(
                RawReading(
                    source=self.source_name,
                    variable="sar_vh_backscatter_db",
                    value=agg.mean_vh_db,
                    timestamp=agg.timestamp,
                    geometry=geom,
                    unit="dB",
                )
            )

        self.metrics.readings_produced += len(readings)
        return readings

    @classmethod
    def query_cdse_catalog(
        cls,
        bbox: tuple[float, float, float, float],
        start_date: str | datetime,
        end_date: str | datetime,
        product_type: str = "S1A_IW_GRDH",
        limit: int = 10,
        timeout: float = 20.0,
    ) -> list[dict[str, Any]]:
        """Query Copernicus Data Space Ecosystem (CDSE) OData catalog for real Sentinel-1 orbits.

        Args:
            bbox: (min_lat, min_lon, max_lat, max_lon) in WGS84 degrees.
            start_date: Start ISO-8601 timestamp string or datetime.
            end_date: End ISO-8601 timestamp string or datetime.
            product_type: Prefix of product (default S1A_IW_GRDH).
            limit: Maximum number of products to return.
            timeout: HTTP request timeout in seconds.

        Returns:
            List of product metadata dicts with 'id', 'name', 'content_date', and 'footprint'.
        """
        import httpx

        min_lat, min_lon, max_lat, max_lon = bbox
        if isinstance(start_date, datetime):
            start_str = start_date.strftime("%Y-%m-%dT%H:%M:%S.000Z")
        else:
            start_str = start_date if "Z" in start_date else f"{start_date}T00:00:00.000Z"

        if isinstance(end_date, datetime):
            end_str = end_date.strftime("%Y-%m-%dT%H:%M:%S.000Z")
        else:
            end_str = end_date if "Z" in end_date else f"{end_date}T23:59:59.000Z"

        polygon_wkt = (
            f"POLYGON(({min_lon:.4f} {min_lat:.4f}, "
            f"{max_lon:.4f} {min_lat:.4f}, "
            f"{max_lon:.4f} {max_lat:.4f}, "
            f"{min_lon:.4f} {max_lat:.4f}, "
            f"{min_lon:.4f} {min_lat:.4f}))"
        )

        filter_expr = (
            f"startswith(Name,'{product_type}') and "
            f"ContentDate/Start gt {start_str} and "
            f"ContentDate/Start lt {end_str} and "
            f"OData.CSC.Intersects(area=geography'SRID=4326;{polygon_wkt}')"
        )

        url = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
        params = {
            "$filter": filter_expr,
            "$top": str(limit),
            "$select": "Id,Name,ContentDate,GeoFootprint",
        }

        try:
            resp = httpx.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            products: list[dict[str, Any]] = []
            for item in data.get("value", []):
                products.append(
                    {
                        "id": item.get("Id"),
                        "name": item.get("Name"),
                        "content_date": item.get("ContentDate", {}),
                        "footprint": item.get("GeoFootprint", {}),
                    }
                )
            return products
        except Exception as e:
            raise SourceError(f"Failed to query CDSE catalogue: {e}") from e

    def process_geotiff(
        self,
        geotiff_path: Path | str,
        timestamp: datetime | None = None,
        vh_band: int = 1,
        vv_band: int | None = None,
        ephemeral: bool = False,
        step: int = 4,
        *,
        is_power: bool = False,
        apply_lee_filter: bool = True,
        adaptive_otsu: bool = False,
        filter_to_grid: bool = False,
    ) -> list[RawReading]:
        """Process a GeoTIFF scene, extract backscatter and water fraction, and pool to H3 cells.

        Enforces the Zero Disk Retention Rule: If ephemeral=True, the raw GeoTIFF is deleted
        immediately after cell aggregation.
        """
        import numpy as np
        import rasterio
        from rasterio.warp import transform as warp_transform

        path = Path(geotiff_path)
        if not path.exists():
            raise FileNotFoundError(f"GeoTIFF file not found: {path}")

        ts = timestamp or self.clock.now()
        pixels: list[Sentinel1Pixel] = []
        thresh_db = self.water_threshold_db

        try:
            with rasterio.open(path) as src:
                vh_raw = src.read(vh_band).astype(np.float32)
                vv_raw = src.read(vv_band).astype(np.float32) if vv_band is not None else None

                if apply_lee_filter and vh_raw.shape[0] >= 5 and vh_raw.shape[1] >= 5:
                    vh_data = lee_speckle_filter(vh_raw)
                    vv_data = (
                        lee_speckle_filter(vv_raw)
                        if vv_raw is not None and vv_raw.shape[0] >= 5 and vv_raw.shape[1] >= 5
                        else vv_raw
                    )
                else:
                    vh_data = vh_raw
                    vv_data = vv_raw

                sub_vh = vh_data[::step, ::step]
                sub_vv = vv_data[::step, ::step] if vv_data is not None else None
                rows_idx, cols_idx = np.where(np.isfinite(sub_vh) & (sub_vh > 0.0))
                if len(rows_idx) > 0:
                    full_r = rows_idx * step
                    full_c = cols_idx * step
                    xs, ys = src.xy(full_r, full_c)
                    xs_arr = np.asarray(xs, dtype=np.float64)
                    ys_arr = np.asarray(ys, dtype=np.float64)
                    if src.crs is not None and not src.crs.is_geographic:
                        lons, lats = warp_transform(src.crs, "EPSG:4326", xs_arr, ys_arr)
                    else:
                        lons, lats = xs_arr.tolist(), ys_arr.tolist()

                    vals_vh = sub_vh[rows_idx, cols_idx]
                    vals_vv = sub_vv[rows_idx, cols_idx] if sub_vv is not None else None
                    if adaptive_otsu:
                        db_vals = (
                            10.0 * np.log10(vals_vh) if is_power else 20.0 * np.log10(vals_vh)
                        )
                        thresh_db = otsu_threshold(db_vals, default_db=self.water_threshold_db)

                    for i in range(len(rows_idx)):
                        pixels.append(
                            Sentinel1Pixel(
                                lat=float(lats[i]),
                                lon=float(lons[i]),
                                vh_amplitude=float(vals_vh[i]),
                                vv_amplitude=float(vals_vv[i]) if vals_vv is not None else None,
                            )
                        )
        finally:
            if ephemeral and path.exists():
                path.unlink()

        if not pixels:
            return []

        return self._readings_from_pixels(
            pixels,
            ts,
            is_power=is_power,
            water_threshold_db=thresh_db,
            filter_to_grid=filter_to_grid,
        )

    def _readings_from_pixels(
        self,
        pixels: Sequence[Sentinel1Pixel],
        timestamp: datetime,
        *,
        is_power: bool = False,
        water_threshold_db: float | None = None,
        filter_to_grid: bool = False,
    ) -> list[RawReading]:
        aggregates = self.aggregate_pixels(
            pixels,
            timestamp,
            is_power=is_power,
            water_threshold_db=water_threshold_db,
            filter_to_grid=filter_to_grid,
        )
        readings: list[RawReading] = []
        for agg in aggregates:
            cell_lat, cell_lon = self.grid.cell_to_latlng(agg.cell)
            geom = PointGeometry(lat=cell_lat, lon=cell_lon)
            readings.append(
                RawReading(
                    source=self.source_name,
                    variable="sar_water_fraction",
                    value=agg.water_fraction,
                    timestamp=agg.timestamp,
                    geometry=geom,
                    unit="fraction",
                )
            )
            readings.append(
                RawReading(
                    source=self.source_name,
                    variable="sar_vh_backscatter_db",
                    value=agg.mean_vh_db,
                    timestamp=agg.timestamp,
                    geometry=geom,
                    unit="dB",
                )
            )

        self.metrics.readings_produced += len(readings)
        return readings

    def query_mpc_stac(
        self,
        bbox: tuple[float, float, float, float],
        start_dt: datetime,
        end_dt: datetime,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Query Microsoft Planetary Computer STAC API for open Sentinel-1 RTC scenes."""
        import httpx

        url = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
        start_s = start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        end_s = end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        dt_range = f"{start_s}/{end_s}"
        payload = {
            "collections": ["sentinel-1-rtc"],
            "bbox": list(bbox),
            "datetime": dt_range,
            "sortby": [{"field": "properties.datetime", "direction": "desc"}],
            "limit": limit,
        }
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                features = resp.json().get("features", [])
                return [dict(item) for item in features]
        except Exception as e:
            self.metrics.record_source_error()
            raise SourceError(f"Planetary Computer Sentinel-1 STAC query failed: {e}") from e

    def fetch_and_ingest_mpc_scene(
        self,
        bbox: tuple[float, float, float, float] = (74.25, 14.48, 74.50, 14.72),
        start_dt: datetime | None = None,
        end_dt: datetime | None = None,
        scene_item: dict[str, Any] | None = None,
        overview_level: int = 0,
        step: int = 8,
        apply_lee_filter: bool = True,
        adaptive_otsu: bool = True,
    ) -> tuple[dict[str, Any], list[RawReading]]:
        """Stream overlapping Sentinel-1 RTC COG tiles via HTTP Range with Zero Disk Retention."""
        import httpx
        import numpy as np
        from rasterio.warp import transform as warp_transform

        s_dt = start_dt or datetime(2024, 7, 1, tzinfo=UTC)
        e_dt = end_dt or self.clock.now()
        item = scene_item
        if item is None:
            items = self.query_mpc_stac(bbox=bbox, start_dt=s_dt, end_dt=e_dt, limit=5)
            if not items:
                raise SourceError(f"No Sentinel-1 RTC scenes found for bbox={bbox}")
            item = items[0]

        raw_ts = str(item.get("properties", {}).get("datetime", ""))
        scene_ts = (
            datetime.fromisoformat(raw_ts.replace("Z", "+00:00")) if raw_ts else self.clock.now()
        )
        assets = item.get("assets", {})
        if "vh" not in assets:
            raise SourceError(f"Scene {item.get('id')} missing 'vh' COG asset")

        # Intersect requested bbox with item footprint; keep COG stream bounded (~<=0.6 deg)
        read_bbox = bbox
        item_bbox = item.get("bbox")
        if isinstance(item_bbox, list) and len(item_bbox) >= 4:
            ix0 = max(bbox[0], float(item_bbox[0]))
            iy0 = max(bbox[1], float(item_bbox[1]))
            ix1 = min(bbox[2], float(item_bbox[2]))
            iy1 = min(bbox[3], float(item_bbox[3]))
            if ix1 > ix0 and iy1 > iy0:
                if (ix1 - ix0) > 0.6:
                    mid_x = 0.5 * (ix0 + ix1)
                    ix0, ix1 = mid_x - 0.3, mid_x + 0.3
                if (iy1 - iy0) > 0.6:
                    mid_y = 0.5 * (iy0 + iy1)
                    iy0, iy1 = mid_y - 0.3, mid_y + 0.3
                read_bbox = (ix0, iy0, ix1, iy1)

        with httpx.Client(follow_redirects=True, timeout=120.0) as client:
            token = get_mpc_sas_token("sentinel-1-rtc", client)
            signed_vh = sign_mpc_href(str(assets["vh"]["href"]), token)
            vh_raw, cog_meta = read_cog_window(
                signed_vh, read_bbox, overview_level=overview_level, client=client
            )
            vv_raw: Any = None
            if "vv" in assets:
                signed_vv = sign_mpc_href(str(assets["vv"]["href"]), token)
                vv_raw, _ = read_cog_window(
                    signed_vv, read_bbox, overview_level=overview_level, client=client
                )

        vh_filt = (
            lee_speckle_filter(vh_raw)
            if apply_lee_filter and vh_raw.shape[0] >= 5 and vh_raw.shape[1] >= 5
            else vh_raw
        )
        vv_filt = (
            lee_speckle_filter(vv_raw)
            if vv_raw is not None
            and apply_lee_filter
            and vv_raw.shape[0] >= 5
            and vv_raw.shape[1] >= 5
            else vv_raw
        )

        sub_vh = vh_filt[::step, ::step]
        sub_vv = vv_filt[::step, ::step] if vv_filt is not None else None
        rows_idx, cols_idx = np.where(np.isfinite(sub_vh) & (sub_vh > 0.0))
        if len(rows_idx) == 0:
            return ({"scene_id": item.get("id"), **cog_meta, "pixel_count": 0}, [])

        origin_x = float(cog_meta["origin_x"])
        origin_y = float(cog_meta["origin_y"])
        scale_x = float(cog_meta["scale_x"])
        scale_y = float(cog_meta["scale_y"])
        xs = origin_x + (cols_idx * step + 0.5) * scale_x
        ys = origin_y - (rows_idx * step + 0.5) * scale_y
        crs_str = str(cog_meta["crs"])
        if crs_str != "EPSG:4326":
            lons, lats = warp_transform(crs_str, "EPSG:4326", xs, ys)
        else:
            lons, lats = xs.tolist(), ys.tolist()

        vals_vh = sub_vh[rows_idx, cols_idx]
        vals_vv = sub_vv[rows_idx, cols_idx] if sub_vv is not None else None
        thresh_db = (
            otsu_threshold(10.0 * np.log10(vals_vh), default_db=self.water_threshold_db)
            if adaptive_otsu
            else self.water_threshold_db
        )

        pixels = [
            Sentinel1Pixel(
                lat=float(lats[i]),
                lon=float(lons[i]),
                vh_amplitude=float(vals_vh[i]),
                vv_amplitude=float(vals_vv[i]) if vals_vv is not None else None,
            )
            for i in range(len(rows_idx))
        ]
        readings = self._readings_from_pixels(
            pixels,
            scene_ts,
            is_power=True,
            water_threshold_db=thresh_db,
            filter_to_grid=True,
        )
        scene_summary = {
            "scene_id": item.get("id"),
            "timestamp": scene_ts.isoformat(),
            "bbox": list(bbox),
            "overview_level": cog_meta["overview_level"],
            "crs": crs_str,
            "tiles_decoded": cog_meta["tiles_decoded"],
            "bytes_streamed": cog_meta["bytes_read"],
            "total_cog_bytes": cog_meta["total_cog_bytes"],
            "lee_filtered": apply_lee_filter,
            "otsu_threshold_db": round(thresh_db, 3),
            "pixel_count": len(pixels),
            "cells_covered": len(readings) // 2,
            "zero_disk_retention": True,
        }
        return scene_summary, readings
