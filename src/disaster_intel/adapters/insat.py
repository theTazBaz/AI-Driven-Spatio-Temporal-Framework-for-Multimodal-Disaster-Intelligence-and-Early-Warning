"""Increment 16 — ISRO INSAT-3D/3DR Geostationary Rapid-Scan Ingestion.

Provides:
- Ingestion of 15-minute geostationary thermal infrared (TIR-1, ~10.8 µm) readings.
- Cloud-top brightness temperature (Tb) in Kelvin.
- Cold-top convective storm threshold detection (Tb <= 210 K / -63°C).
- Convective cooling rate (dT_B / dt <= -10 K/15min) as early flash flood / cloudburst indicator.
- Stateful tracking across sequential 15-minute scans.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from disaster_intel.adapters.base import (
    AdapterMetrics,
    ParseError,
    SourceAdapter,
)
from disaster_intel.clock import Clock, SystemClock
from disaster_intel.grid import CoastalGrid
from disaster_intel.models import PointGeometry, RawReading

COLD_TOP_THRESHOLD_K: float = 210.0
RAPID_COOLING_THRESHOLD_K_PER_15MIN: float = -10.0
MIN_VALID_TEMPERATURE_K: float = 140.0
MAX_VALID_TEMPERATURE_K: float = 350.0


def celsius_to_kelvin(celsius: float) -> float:
    """Convert Celsius temperature to Kelvin."""
    return celsius + 273.15


def kelvin_to_celsius(kelvin: float) -> float:
    """Convert Kelvin temperature to Celsius."""
    return kelvin - 273.15


def is_deep_convection(tb_kelvin: float, threshold_k: float = COLD_TOP_THRESHOLD_K) -> bool:
    """Check if cloud-top temperature indicates severe deep convection (cumulonimbus)."""
    return tb_kelvin <= threshold_k


def is_rapid_cooling(
    rate_k_per_15min: float,
    threshold: float = RAPID_COOLING_THRESHOLD_K_PER_15MIN,
) -> bool:
    """Check if cooling rate indicates rapid convective updraft intensification."""
    return rate_k_per_15min <= threshold


def calculate_cooling_rate(
    tb_current: float,
    tb_previous: float,
    dt_minutes: float = 15.0,
) -> float:
    """Calculate normalized convective cooling rate in Kelvin per 15 minutes.

    Formula:
        rate = (tb_current - tb_previous) * (15.0 / dt_minutes)
    """
    if dt_minutes <= 0.0:
        raise ValueError(f"Time delta must be positive, got {dt_minutes}")
    return (tb_current - tb_previous) * (15.0 / dt_minutes)


@dataclass(frozen=True, slots=True)
class INSATReading:
    """Geo-located INSAT rapid-scan infrared observation."""

    lat: float
    lon: float
    cloud_top_tb: float
    previous_tb: float | None = None
    cooling_rate: float | None = None


class INSATAdapter(SourceAdapter):
    """Source adapter for ISRO INSAT-3D/3DR and compatible geostationary 11 um IR scans."""

    source_name: str = "insat-3d"
    resolution_deg: float = 0.04  # ~4 km at nadir

    def __init__(
        self,
        grid: CoastalGrid | None = None,
        clock: Clock | None = None,
        source_name: str = "insat-3d",
        max_cooling_gap_min: float = 60.0,
    ) -> None:
        self.grid = grid or CoastalGrid(use_cache=True)
        self.clock = clock or SystemClock()
        self.source_name = source_name
        self.max_cooling_gap_min = max_cooling_gap_min
        self.metrics = AdapterMetrics()
        # Stateful history: (lat_round, lon_round) -> (timestamp, tb_k)
        self._history: dict[tuple[float, float], tuple[datetime, float]] = {}

    def parse_payload(self, payload: Any) -> list[RawReading]:
        """Parse raw INSAT rapid-scan JSON payload into domain RawReading objects."""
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

        readings_data = payload.get("readings") or payload.get("pixels") or payload.get("data")
        if readings_data is None:
            self.metrics.record_parse_error()
            raise ParseError("Payload missing 'readings' or 'pixels' array")

        if not isinstance(readings_data, list) or len(readings_data) == 0:
            self.metrics.record_parse_error()
            raise ParseError("INSAT payload contains empty or invalid readings list")

        interval_min = float(payload.get("interval_minutes", 15.0))
        readings: list[RawReading] = []

        for item in readings_data:
            if not isinstance(item, dict):
                self.metrics.record_skip("malformed_item")
                continue

            lat = item.get("lat")
            lon = item.get("lon")
            tb_raw = item.get("cloud_top_tb") or item.get("tb")

            if lat is None or lon is None or tb_raw is None:
                self.metrics.record_skip("missing_fields")
                continue

            try:
                p_lat = float(lat)
                p_lon = float(lon)
                p_tb = float(tb_raw)
            except (ValueError, TypeError):
                self.metrics.record_skip("invalid_types")
                continue

            if not (-90.0 <= p_lat <= 90.0 and -180.0 <= p_lon <= 180.0):
                self.metrics.record_skip("invalid_coordinate")
                continue

            if not math.isfinite(p_tb):
                self.metrics.record_skip("invalid_value")
                continue

            # Convert to Kelvin based on explicit unit if provided, defaulting to Kelvin
            unit_str = str(item.get("unit", "K")).strip().lower()
            tb_k = celsius_to_kelvin(p_tb) if unit_str in ("celsius", "c", "°c") else p_tb

            # Validate physical temperature range for terrestrial troposphere (140 K - 350 K)
            if not (MIN_VALID_TEMPERATURE_K <= tb_k <= MAX_VALID_TEMPERATURE_K):
                self.metrics.record_skip("unphysical_temperature")
                continue

            # Compute convective cooling rate
            coord_key = (round(p_lat, 4), round(p_lon, 4))
            cooling_rate: float

            if "cooling_rate" in item and item["cooling_rate"] is not None:
                cooling_rate = float(item["cooling_rate"])
            elif "previous_tb" in item and item["previous_tb"] is not None:
                prev_tb = float(item["previous_tb"])
                prev_k = celsius_to_kelvin(prev_tb) if prev_tb <= 60.0 else prev_tb
                cooling_rate = calculate_cooling_rate(tb_k, prev_k, interval_min)
            elif coord_key in self._history:
                prev_ts, prev_k = self._history[coord_key]
                dt_sec = (ts - prev_ts).total_seconds()
                dt_m = dt_sec / 60.0
                if 5.0 <= dt_m <= self.max_cooling_gap_min:
                    cooling_rate = calculate_cooling_rate(tb_k, prev_k, dt_m)
                else:
                    cooling_rate = 0.0
            else:
                cooling_rate = 0.0

            # Update scan history
            self._history[coord_key] = (ts, tb_k)

            geom = PointGeometry(lat=p_lat, lon=p_lon)

            # 1. Cloud-top brightness temperature
            readings.append(
                RawReading(
                    source=self.source_name,
                    variable="insat_cloud_top_tb",
                    value=tb_k,
                    timestamp=ts,
                    geometry=geom,
                    unit="K",
                )
            )

            # 2. Convective cooling rate
            readings.append(
                RawReading(
                    source=self.source_name,
                    variable="insat_convective_cooling_rate",
                    value=cooling_rate,
                    timestamp=ts,
                    geometry=geom,
                    unit="K/15min",
                )
            )

        self.metrics.readings_produced += len(readings)
        return readings

    def process_hdf5_or_netcdf(
        self,
        file_path: Any,
        timestamp: datetime | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        ephemeral: bool = False,
        dataset_var: str | None = None,
        step: int = 1,
        geo_bounds: tuple[float, float, float, float] | None = None,
    ) -> list[RawReading]:
        """Process raw INSAT-3D/3DR HDF5 (IMG_TIR1_TEMP) or NOAA GridSat-B1 NetCDF4 (irwin_cdr).

        Enforces Zero Disk Retention when ephemeral=True by unlinking file_path in finally.
        Note: ISRO MOSDAC INSAT-3D open-data downloads require portal login; NOAA CDR GridSat-B1
        provides an unauthenticated CF-1.6 / HDF5 equivalent using identical 11 um IR brightness
        temperature physics.
        """
        from pathlib import Path

        import numpy as np
        import rasterio

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Satellite IR file not found: {path}")

        ts = timestamp or self.clock.now()
        target_bbox = bbox or (73.96, 11.86, 76.04, 15.53)
        min_lon, min_lat, max_lon, max_lat = target_bbox

        try:
            with rasterio.open(path) as root:
                subdatasets = list(getattr(root, "subdatasets", []) or [])

            var_candidates = (
                [dataset_var] if dataset_var else ["irwin_cdr", "IMG_TIR1_TEMP", "IMG_TIR1"]
            )
            chosen_var: str | None = None
            for cand in var_candidates:
                if any(cand in s for s in subdatasets):
                    chosen_var = cand
                    break
            if chosen_var is None:
                chosen_var = dataset_var or "irwin_cdr"

            with rasterio.open(f'HDF5:"{path}"://{chosen_var}') as src_ir:
                arr = src_ir.read(1).astype(np.float64)
                tags = src_ir.tags()

            # Read metadata scale/offset/fill from NETCDF subdataset tags when present
            scale = 1.0
            offset = 0.0
            fill_val = -31999.0
            try:
                with rasterio.open(f"NETCDF:{path}:{chosen_var}") as nc_meta:
                    nt = nc_meta.tags()
                    if f"{chosen_var}#scale_factor" in nt:
                        scale = float(nt[f"{chosen_var}#scale_factor"])
                    elif nc_meta.scales and nc_meta.scales[0]:
                        scale = float(nc_meta.scales[0])
                    if f"{chosen_var}#add_offset" in nt:
                        offset = float(nt[f"{chosen_var}#add_offset"])
                    elif nc_meta.offsets and nc_meta.offsets[0]:
                        offset = float(nc_meta.offsets[0])
                    if f"{chosen_var}#_FillValue" in nt:
                        fill_val = float(nt[f"{chosen_var}#_FillValue"])
                    elif nc_meta.nodata is not None:
                        fill_val = float(nc_meta.nodata)
            except Exception:
                scale = float(tags.get("scale_factor", 0.01 if chosen_var == "irwin_cdr" else 1.0))
                offset = float(tags.get("add_offset", 200.0 if chosen_var == "irwin_cdr" else 0.0))

            lats = self._read_1d_axis(path, ("lat", "Latitude", "latitude"))
            lons = self._read_1d_axis(path, ("lon", "Longitude", "longitude"))
            if lats is None or lons is None:
                if geo_bounds is not None:
                    b_w, b_s, b_e, b_n = geo_bounds
                else:
                    b_w, b_s, b_e, b_n = -180.0, -70.0, 180.0, 70.0
                lats = np.linspace(b_s, b_n, arr.shape[0])
                lons = np.linspace(b_w, b_e, arr.shape[1])

            lat_indices = np.where((lats >= min_lat) & (lats <= max_lat))[0][::step]
            lon_indices = np.where((lons >= min_lon) & (lons <= max_lon))[0][::step]

            pixel_items: list[dict[str, float]] = []
            dlat = float(abs(lats[1] - lats[0])) if len(lats) > 1 else 0.04
            if dlat > 0.025 and len(lat_indices) > 0 and len(lon_indices) > 0:
                # Coarse geostationary grid (>2.5km): bilinearly sample at active H3 cell centers
                for cell in self.grid.cells:
                    clat, clon = self.grid.cell_to_latlng(cell)
                    if not (min_lat <= clat <= max_lat and min_lon <= clon <= max_lon):
                        continue
                    tb_k = self._sample_grid_bilinear(
                        arr, lats, lons, clat, clon, scale, offset, fill_val
                    )
                    if (
                        tb_k is not None
                        and MIN_VALID_TEMPERATURE_K <= tb_k <= MAX_VALID_TEMPERATURE_K
                    ):
                        pixel_items.append({"lat": clat, "lon": clon, "cloud_top_tb": tb_k})
            else:
                for r in lat_indices:
                    p_lat = float(lats[r])
                    for c in lon_indices:
                        raw_v = float(arr[r, c])
                        if not math.isfinite(raw_v) or abs(raw_v - fill_val) < 1e-6:
                            continue
                        tb_k = raw_v * scale + offset
                        if MIN_VALID_TEMPERATURE_K <= tb_k <= MAX_VALID_TEMPERATURE_K:
                            pixel_items.append(
                                {"lat": p_lat, "lon": float(lons[c]), "cloud_top_tb": tb_k}
                            )

            return self.parse_payload({"timestamp": ts.isoformat(), "readings": pixel_items})
        finally:
            if ephemeral and path.exists():
                path.unlink()

    @staticmethod
    def _sample_grid_bilinear(
        arr: Any,
        lats: Any,
        lons: Any,
        target_lat: float,
        target_lon: float,
        scale: float,
        offset: float,
        fill_val: float,
    ) -> float | None:
        import numpy as np

        lat_asc = bool(lats[-1] > lats[0]) if len(lats) > 1 else True
        lon_asc = bool(lons[-1] > lons[0]) if len(lons) > 1 else True
        y_arr = lats if lat_asc else lats[::-1]
        x_arr = lons if lon_asc else lons[::-1]
        if target_lat < float(y_arr[0]) or target_lat > float(y_arr[-1]):
            return None
        if target_lon < float(x_arr[0]) or target_lon > float(x_arr[-1]):
            return None

        yi = int(np.searchsorted(y_arr, target_lat))
        xi = int(np.searchsorted(x_arr, target_lon))
        y0 = max(0, min(len(lats) - 2, yi - 1))
        y1 = min(len(lats) - 1, y0 + 1)
        x0 = max(0, min(len(lons) - 2, xi - 1))
        x1 = min(len(lons) - 1, x0 + 1)

        ry0, ry1 = (y0, y1) if lat_asc else (len(lats) - 1 - y0, len(lats) - 1 - y1)
        rx0, rx1 = (x0, x1) if lon_asc else (len(lons) - 1 - x0, len(lons) - 1 - x1)
        dy = float(y_arr[y1] - y_arr[y0]) or 1.0
        dx = float(x_arr[x1] - x_arr[x0]) or 1.0
        wy = (target_lat - float(y_arr[y0])) / dy
        wx = (target_lon - float(x_arr[x0])) / dx

        corners = [
            (float(arr[ry0, rx0]), (1.0 - wy) * (1.0 - wx)),
            (float(arr[ry0, rx1]), (1.0 - wy) * wx),
            (float(arr[ry1, rx0]), wy * (1.0 - wx)),
            (float(arr[ry1, rx1]), wy * wx),
        ]
        weighted_sum = 0.0
        weight_total = 0.0
        for raw_v, w in corners:
            if math.isfinite(raw_v) and abs(raw_v - fill_val) > 1e-6 and raw_v > -30000:
                weighted_sum += (raw_v * scale + offset) * w
                weight_total += w
        if weight_total <= 0.0:
            return None
        return weighted_sum / weight_total

    @staticmethod
    def _read_1d_axis(file_path: Any, names: tuple[str, ...]) -> Any:
        import numpy as np
        import rasterio

        for name in names:
            try:
                with rasterio.open(f'HDF5:"{file_path}"://{name}') as axis_src:
                    return axis_src.read(1).ravel().astype(np.float64)
            except Exception:
                continue
        return None

    def process_geotiff(
        self,
        geotiff_path: Any,
        timestamp: datetime | None = None,
        band: int = 1,
        ephemeral: bool = False,
        step: int = 1,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> list[RawReading]:
        """Process a georeferenced GeoTIFF of 11 um cloud-top brightness temperatures."""
        from pathlib import Path

        import numpy as np
        import rasterio

        path = Path(geotiff_path)
        if not path.exists():
            raise FileNotFoundError(f"GeoTIFF file not found: {path}")

        ts = timestamp or self.clock.now()
        min_lon, min_lat, max_lon, max_lat = bbox or (73.96, 11.86, 76.04, 15.53)
        try:
            with rasterio.open(path) as src:
                arr = src.read(band).astype(np.float64)
                scale = float(src.scales[0]) if src.scales and src.scales[0] else 1.0
                offset = float(src.offsets[0]) if src.offsets and src.offsets[0] else 0.0
                nodata = src.nodata
                pixel_items: list[dict[str, float]] = []
                for r in range(0, arr.shape[0], step):
                    for c in range(0, arr.shape[1], step):
                        raw_v = float(arr[r, c])
                        if not math.isfinite(raw_v) or (nodata is not None and raw_v == nodata):
                            continue
                        lon, lat = src.xy(r, c)
                        if not (min_lat <= lat <= max_lat and min_lon <= lon <= max_lon):
                            continue
                        tb_k = raw_v * scale + offset
                        if MIN_VALID_TEMPERATURE_K <= tb_k <= MAX_VALID_TEMPERATURE_K:
                            pixel_items.append({"lat": lat, "lon": lon, "cloud_top_tb": tb_k})
            return self.parse_payload({"timestamp": ts.isoformat(), "readings": pixel_items})
        finally:
            if ephemeral and path.exists():
                path.unlink()

    def fetch_and_ingest_gridsat_b1(
        self,
        timestamps: list[datetime],
        bbox: tuple[float, float, float, float] | None = None,
        ephemeral: bool = True,
        step: int = 1,
    ) -> tuple[dict[str, Any], list[RawReading]]:
        """Stream public NOAA CDR GridSat-B1 11 um IR scans over HTTPS with Zero Disk Retention."""
        import os
        import tempfile

        import httpx

        all_readings: list[RawReading] = []
        scans_meta: list[dict[str, Any]] = []
        base_url = "https://noaa-cdr-gridsat-b1-pds.s3.amazonaws.com/data"

        with httpx.Client(follow_redirects=True, timeout=120.0) as client:
            for ts in sorted(timestamps):
                ts_utc = ts.astimezone(UTC)
                stamp = ts_utc.strftime("%Y.%m.%d.%H")
                url = f"{base_url}/{ts_utc.year}/GRIDSAT-B1.{stamp}.v02r01.nc"
                fd, tmp_name = tempfile.mkstemp(suffix=".nc")
                os.close(fd)
                tmp_path = tmp_name
                n_bytes = 0
                try:
                    with client.stream("GET", url) as resp:
                        resp.raise_for_status()
                        with open(tmp_path, "wb") as fh:
                            for chunk in resp.iter_bytes(65536):
                                fh.write(chunk)
                                n_bytes += len(chunk)
                    scan_readings = self.process_hdf5_or_netcdf(
                        tmp_path,
                        timestamp=ts_utc,
                        bbox=bbox,
                        ephemeral=ephemeral,
                        dataset_var="irwin_cdr",
                        step=step,
                    )
                    all_readings.extend(scan_readings)
                    tbs = [r.value for r in scan_readings if r.variable == "insat_cloud_top_tb"]
                    cools = [
                        r.value
                        for r in scan_readings
                        if r.variable == "insat_convective_cooling_rate"
                    ]
                    scans_meta.append(
                        {
                            "timestamp": ts_utc.isoformat(),
                            "url": url,
                            "bytes_streamed": n_bytes,
                            "pixels_in_bbox": len(tbs),
                            "min_tb_k": round(min(tbs), 2) if tbs else None,
                            "min_cooling_k_15min": round(min(cools), 3) if cools else None,
                        }
                    )
                finally:
                    if ephemeral and os.path.exists(tmp_path):
                        os.unlink(tmp_path)

        meta = {
            "provider": "NOAA CDR GridSat-B1 (11 um IRWIN, CF-1.6 HDF5)",
            "mosdac_note": (
                "Direct ISRO MOSDAC INSAT-3D opendata endpoints require portal login; "
                "open NOAA GridSat-B1 11 um IR used cleanly with identical schema support "
                "for INSAT-3D HDF5."
            ),
            "bbox": list(bbox or (73.96, 11.86, 76.04, 15.53)),
            "scans": scans_meta,
            "zero_disk_retention": ephemeral,
            "total_readings": len(all_readings),
        }
        return meta, all_readings
