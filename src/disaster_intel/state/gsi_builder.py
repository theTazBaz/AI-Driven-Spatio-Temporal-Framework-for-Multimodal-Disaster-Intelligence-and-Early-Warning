"""Build real H3 Res-7 GSI susceptibility and lithology layers for Western Ghats.

Fuses three open, unauthenticated scientific datasets covering the 5,930-cell
Coastal Karnataka / Western Ghats study grid:
1. Geological Survey of India (GSI) NGDR 1:50,000 Lithology Polygons
   (streamed via HTTP Range from overlapping row groups of NGDR_Lithology_50k).
2. Official GSI Landslide Inventory (point occurrences + NH/SH runouts).
3. IIT Delhi India Landslide Susceptibility Map (ILSM class & probability,
   Zenodo 6592301).

Note: Direct GSI Bhusanket ArcGIS REST ImageServer/FeatureServer endpoints
require portal tokens (HTTP/ArcGIS code 499), so only open public GSI/ILSM
datasets are used here without any auth bypass.
"""

from __future__ import annotations

import contextlib
import gzip
import json
import struct
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h3
import httpx
import numpy as np
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import rasterio

from disaster_intel.adapters.cog_reader import HttpRangeFile
from disaster_intel.grid import CoastalGrid

NGDR_50K_URL = (
    "https://data.bharatlas.com/environment/gsi-lithology-50k/"
    "NGDR_Lithology_50k.34be2296.parquet"
)
GSI_INVENTORY_URL = (
    "https://data.bharatlas.com/environment/gsi-landslide-inventory/"
    "GSI_Landslide_Inventory.geojson"
)
ILSM_CLASS_URL = "https://zenodo.org/api/records/6592301/files/ILSM%20class%20.tif/content"
ILSM_PROB_URL = "https://zenodo.org/api/records/6592301/files/Probability.tif/content"

DEFAULT_GSI_DATA_PATH = Path(__file__).resolve().parent / "data" / "gsi_westghats_res7.json.gz"

# Ordinal hazard class -> baseline susceptibility score aligned with GSI_SUSCEPTIBILITY_CATEGORIES
ILSM_CLASS_SCORES: dict[int, float] = {
    0: 0.10,
    1: 0.25,
    2: 0.45,
    3: 0.70,
    4: 0.95,
}

# Ordered geotechnical cohesion mapping for official GSI NGDR 1:50k lithologies
_NGDR_COHESION_RULES: tuple[tuple[tuple[str, ...], float], ...] = (
    (("ALLUVIUM", "BEACH", "SAND", "CLAYEY", "CHANNEL"), 0.10),
    (("LATERITE",), 0.20),
    (("MYLONITE", "ARGILLITE", "GRAYWACKE"), 0.25),
    (("GNEISS",), 0.30),
    (("CONGLOMERATE", "LIMESTONE", "CALC SILICATE"), 0.35),
    (("PHYLLITE", "SCHIST"), 0.40),
    (
        (
            "CHARNOCKITE",
            "QUARTZITE",
            "IRON",
            "GRANULITE",
            "AMPHIBOLITE",
            "PYRIBOLITE",
            "TITANO-MAGNETITE",
        ),
        0.70,
    ),
    (
        (
            "GRANITE",
            "GRANITOID",
            "BASALT",
            "METABASALT",
            "GABBRO",
            "DOLERITE",
            "SYENITE",
            "DIORITE",
            "RHYOLITE",
            "PORPHYRY",
            "PYROXENITE",
            "PERIDOTITE",
            "ULTRAMAFITE",
        ),
        0.90,
    ),
)

_Ring = list[tuple[float, float]]
_Polygon = list[_Ring]


def map_ngdr_lithology_to_cohesion(lithology: str | None) -> float:
    """Map an official GSI NGDR 1:50k lithology string to rock-mass cohesion in [0.1, 0.9]."""
    if not lithology:
        return 0.10
    upper = lithology.strip().upper()
    for keywords, score in _NGDR_COHESION_RULES:
        if any(kw in upper for kw in keywords):
            return score
    return 0.40


def _parse_wkb_polygons(buf: bytes) -> list[_Polygon]:
    """Decode ISO/EWKB Polygon or MultiPolygon bytes into outer+hole ring coordinate lists."""

    def _read(pos: int) -> tuple[list[_Polygon], int]:
        endian = "<" if buf[pos] == 1 else ">"
        pos += 1
        gtype = struct.unpack(endian + "I", buf[pos : pos + 4])[0]
        pos += 4
        has_z = bool(gtype & 0x80000000) or (1000 <= (gtype & 0xFFFF) < 2000)
        has_m = bool(gtype & 0x40000000) or (2000 <= (gtype & 0xFFFF) < 3000)
        has_zm = 3000 <= (gtype & 0xFFFF) < 4000
        if gtype & 0x20000000:
            pos += 4
        base = gtype & 0xFF
        dims = 2 + (1 if (has_z or has_zm) else 0) + (1 if (has_m or has_zm) else 0)
        stride = dims * 8
        if base == 3:
            n_rings = struct.unpack(endian + "I", buf[pos : pos + 4])[0]
            pos += 4
            rings: _Polygon = []
            for _ in range(n_rings):
                n_pts = struct.unpack(endian + "I", buf[pos : pos + 4])[0]
                pos += 4
                pts = [
                    struct.unpack(endian + "dd", buf[pos + k * stride : pos + k * stride + 16])
                    for k in range(n_pts)
                ]
                pos += n_pts * stride
                rings.append(pts)
            return [rings], pos
        if base == 6:
            n_polys = struct.unpack(endian + "I", buf[pos : pos + 4])[0]
            pos += 4
            polys: list[_Polygon] = []
            for _ in range(n_polys):
                sub, pos = _read(pos)
                polys.extend(sub)
            return polys, pos
        raise ValueError(f"Unsupported WKB geometry type: {gtype}")

    parsed, _ = _read(0)
    return parsed


def _point_in_ring(x: float, y: float, ring: _Ring) -> bool:
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-30) + xi):
            inside = not inside
        j = i
    return inside


def _point_in_multipolygon(x: float, y: float, polys: list[_Polygon]) -> bool:
    for rings in polys:
        if _point_in_ring(x, y, rings[0]) and not any(_point_in_ring(x, y, h) for h in rings[1:]):
            return True
    return False


def _ensure_download(url: str, dest: Path, client: httpx.Client) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with client.stream("GET", url) as resp:
        resp.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in resp.iter_bytes(65536):
                fh.write(chunk)
    return dest


def _load_or_stream_ngdr_subset(
    bbox: tuple[float, float, float, float],
    cache_path: Path,
    client: httpx.Client,
) -> pa.Table:
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return pq.read_table(cache_path)

    min_lon, min_lat, max_lon, max_lat = bbox
    head = client.head(NGDR_50K_URL)
    head.raise_for_status()
    size = int(head.headers["content-length"])
    tail_probe = client.get(NGDR_50K_URL, headers={"Range": f"bytes={size - 8}-{size - 1}"})
    tail_probe.raise_for_status()
    footer_len = struct.unpack("<i", tail_probe.content[:4])[0]
    tail_start = max(0, size - (footer_len + 8))
    tail_resp = client.get(NGDR_50K_URL, headers={"Range": f"bytes={tail_start}-{size - 1}"})
    tail_resp.raise_for_status()

    rf = HttpRangeFile(
        NGDR_50K_URL,
        size,
        client,
        block_size=65536,
        tail_cache=(tail_start, tail_resp.content),
    )
    pf = pq.ParquetFile(rf)
    names = pf.schema.names
    matching_rgs: list[int] = []
    for rg_idx in range(pf.num_row_groups):
        rg = pf.metadata.row_group(rg_idx)
        stats: dict[str, Any] = {}
        for col_idx in range(rg.num_columns):
            st = rg.column(col_idx).statistics
            if st and st.has_min_max:
                stats[names[col_idx]] = st
        if {"xmin", "xmax", "ymin", "ymax"}.issubset(stats) and (
            stats["xmax"].max < min_lon
            or stats["xmin"].min > max_lon
            or stats["ymax"].max < min_lat
            or stats["ymin"].min > max_lat
        ):
            continue
        matching_rgs.append(rg_idx)

    cols = [
        "lithologic",
        "supergroup",
        "group_name",
        "formation",
        "xmin",
        "ymin",
        "xmax",
        "ymax",
        "geometry",
    ]
    tbl = pf.read_row_groups(matching_rgs, columns=cols)
    d = tbl.to_pydict()
    hits = [
        i
        for i in range(tbl.num_rows)
        if d["xmax"][i] >= min_lon
        and d["xmin"][i] <= max_lon
        and d["ymax"][i] >= min_lat
        and d["ymin"][i] <= max_lat
    ]
    sub = tbl.take(hits)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(sub, cache_path)
    return sub


def build_gsi_catalog(
    output_path: Path = DEFAULT_GSI_DATA_PATH,
    work_dir: Path = Path(".cache/tmp_gsi"),
    keep_downloads: bool = True,
) -> dict[str, Any]:
    """Download/stream real GSI NGDR, GSI inventory, and IITD ILSM datasets and aggregate to H3."""
    grid = CoastalGrid(use_cache=True)
    cells = sorted(grid.cells)
    coords = {c: grid.cell_to_latlng(c) for c in cells}
    lats = [coords[c][0] for c in cells]
    lons = [coords[c][1] for c in cells]
    bbox = (min(lons) - 0.1, min(lats) - 0.1, max(lons) + 0.1, max(lats) + 0.1)

    with httpx.Client(follow_redirects=True, timeout=180.0) as client:
        ngdr_tbl = _load_or_stream_ngdr_subset(bbox, work_dir / "ngdr_westghats.parquet", client)
        inv_path = _ensure_download(GSI_INVENTORY_URL, work_dir / "gsi_inventory.geojson", client)
        cls_path = _ensure_download(ILSM_CLASS_URL, work_dir / "ilsm_class.tif", client)
        prob_path = _ensure_download(ILSM_PROB_URL, work_dir / "ilsm_prob.tif", client)

    # 1. Sample 7-point footprint (center + 6 hex vertices) on IITD ILSM class & probability
    sample_pts: list[tuple[float, float]] = []
    slices: list[tuple[int, int]] = []
    for c in cells:
        lat, lon = coords[c]
        boundary = list(h3.cell_to_boundary(c))
        pts = [(lon, lat)] + [(v[1], v[0]) for v in boundary]
        start = len(sample_pts)
        sample_pts.extend(pts)
        slices.append((start, len(sample_pts)))

    with rasterio.open(cls_path) as s_cls, rasterio.open(prob_path) as s_prob:
        cls_vals = np.array([v[0] for v in s_cls.sample(sample_pts)], dtype=np.float64)
        prob_vals = np.array([v[0] for v in s_prob.sample(sample_pts)], dtype=np.float64)

    # 2. Index GSI Landslide Inventory point occurrences
    inv_data = json.loads(inv_path.read_text(encoding="utf-8"))
    inv_direct: Counter[str] = Counter()
    inv_disk1: Counter[str] = Counter()
    for feat in inv_data.get("features", []):
        geom = feat.get("geometry") or {}
        if geom.get("type") == "Point":
            pt = geom["coordinates"]
            c = h3.latlng_to_cell(float(pt[1]), float(pt[0]), 7)
            if c in grid:
                inv_direct[c] += 1
                for nbr in h3.grid_disk(c, 1):
                    if nbr in grid:
                        inv_disk1[nbr] += 1

    # 3. Spatial bucket index for GSI NGDR 1:50k lithology polygons
    d = ngdr_tbl.to_pydict()
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    parsed_polys: list[list[_Polygon]] = []
    for idx in range(ngdr_tbl.num_rows):
        parsed_polys.append(_parse_wkb_polygons(d["geometry"][idx]))
        x0, y0, x1, y1 = d["xmin"][idx], d["ymin"][idx], d["xmax"][idx], d["ymax"][idx]
        for bx in range(int(x0 * 10) - 1, int(x1 * 10) + 2):
            for by in range(int(y0 * 10) - 1, int(y1 * 10) + 2):
                buckets[(bx, by)].append(idx)

    cell_records: dict[str, dict[str, Any]] = {}
    for idx, c in enumerate(cells):
        lat, lon = coords[c]
        # Susceptibility from ILSM probability + class + GSI inventory empirical confirmation
        a, b = slices[idx]
        p_seg = prob_vals[a:b]
        c_seg = cls_vals[a:b]
        valid_p = p_seg[np.isfinite(p_seg)]
        valid_c = c_seg[np.isfinite(c_seg)]
        p_mean = float(np.mean(valid_p)) if len(valid_p) else 0.10
        p_max = float(np.max(valid_p)) if len(valid_p) else 0.10
        c_mode = round(float(np.median(valid_c))) if len(valid_c) else 0
        c_score = ILSM_CLASS_SCORES.get(max(0, min(4, c_mode)), 0.10)
        base_susc = 0.55 * p_mean + 0.25 * p_max + 0.20 * c_score
        inv_boost = 0.10 if inv_direct[c] > 0 else (0.05 if inv_disk1[c] > 0 else 0.0)
        susc = round(min(1.0, max(0.05, base_susc + inv_boost)), 4)

        # Lithology from NGDR 1:50k polygon containment (centroid first, then hex vertices)
        lith_name: str | None = None
        supergroup: str | None = None
        probe_pts = [(lat, lon), *list(h3.cell_to_boundary(c))]
        for plat, plon in probe_pts:
            bx, by = int(plon * 10), int(plat * 10)
            for p_idx in buckets.get((bx, by), []):
                if (
                    d["xmin"][p_idx] <= plon <= d["xmax"][p_idx]
                    and d["ymin"][p_idx] <= plat <= d["ymax"][p_idx]
                    and _point_in_multipolygon(plon, plat, parsed_polys[p_idx])
                ):
                    lith_name = d["lithologic"][p_idx] or d["supergroup"][p_idx] or "UNKNOWN"
                    supergroup = d["supergroup"][p_idx]
                    break
            if lith_name is not None:
                break

        if lith_name is None:
            lith_name = "COASTAL_ALLUVIUM"
        cohesion = round(map_ngdr_lithology_to_cohesion(lith_name), 4)
        cell_records[c] = {
            "s": susc,
            "c": cohesion,
            "lith": lith_name,
            "sg": supergroup,
            "p": round(p_mean, 4),
            "cls": c_mode,
            "inv": int(inv_direct[c]),
        }

    payload: dict[str, Any] = {
        "meta": {
            "sources": [
                "GSI NGDR 1:50k Lithology (NGDR_Lithology_50k.34be2296.parquet)",
                "GSI Landslide Inventory (GSI_Landslide_Inventory.geojson)",
                "IIT Delhi 100m India Landslide Susceptibility Map (Zenodo 6592301)",
            ],
            "bhusanket_note": (
                "Direct GSI Bhusanket ArcGIS services returned code 499 Token Required; "
                "open GSI NGDR 1:50k + GSI Inventory + ILSM datasets used."
            ),
            "cell_count": len(cell_records),
        },
        "cells": cell_records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output_path, "wt", encoding="utf-8") as gz:
        json.dump(payload, gz, separators=(",", ":"))

    if not keep_downloads and work_dir.exists():
        for p in work_dir.iterdir():
            if p.is_file():
                p.unlink()
        with contextlib.suppress(OSError):
            work_dir.rmdir()

    return payload


def rebuild_cached_static_layers() -> None:
    """Refresh .cache/static_layers_res7.json with real GSI layers while keeping DEM elevations."""
    from disaster_intel.state.static_layers import (
        DEFAULT_STATIC_PATH,
        GSIGeologySource,
        StaticFeatures,
        StaticLayers,
    )

    static = StaticLayers.load(DEFAULT_STATIC_PATH)
    gsi = GSIGeologySource()
    updated: dict[str, StaticFeatures] = {}
    grid = CoastalGrid(use_cache=True)
    for cell in sorted(grid.cells):
        feat = static.get(cell)
        if feat is None:
            continue
        lat, lon = grid.cell_to_latlng(cell)
        susc, coh = gsi.get_geology(lat, lon)
        updated[cell] = StaticFeatures(
            elevation_m=feat.elevation_m,
            slope_deg=feat.slope_deg,
            population_density_km2=feat.population_density_km2,
            gsi_susceptibility_index=susc,
            gsi_lithology_cohesion=coh,
        )
    meta = dict(static.meta)
    meta["geology"] = "GSI NGDR 1:50k Lithology + GSI Landslide Inventory + IITD ILSM"
    StaticLayers(updated, meta).save(DEFAULT_STATIC_PATH)


def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build H3 Res-7 real GSI geology catalog")
    parser.add_argument("--output", type=Path, default=DEFAULT_GSI_DATA_PATH)
    parser.add_argument("--work-dir", type=Path, default=Path(".cache/tmp_gsi"))
    parser.add_argument("--no-keep", action="store_true", help="Remove raw temporary downloads")
    parser.add_argument(
        "--rebuild-static",
        action="store_true",
        help="Also refresh .cache/static_layers_res7.json preserving Copernicus DEM fields",
    )
    args = parser.parse_args(argv)
    payload = build_gsi_catalog(
        output_path=args.output,
        work_dir=args.work_dir,
        keep_downloads=not args.no_keep,
    )
    print(f"Saved GSI catalog ({payload['meta']['cell_count']} cells) -> {args.output}")
    if args.rebuild_static:
        rebuild_cached_static_layers()
        print("Rebuilt .cache/static_layers_res7.json with real GSI geology.")


if __name__ == "__main__":
    main()
