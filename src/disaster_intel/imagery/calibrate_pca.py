"""Calibrate 32-D regional PCA projection from real Western Ghats multi-sensor chips.

Streams Sentinel-1 RTC (Planetary Computer), Sentinel-2 L2A (Element84 Earth Search),
and Copernicus DEM GLO-30 COGs via HTTP Range (Zero Disk Retention) for diverse H3 Res-6
parent cells spanning the Western Ghats, passes the real 9-band cubes through the full
12-layer Clay v1 Transformer, fits a 32-component PCA projection matrix, and exports
`pca_clay_32d.npz`, `pca_calibration_meta.json`, and `regional_cell_embeddings.npz`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import h3
import httpx
import numpy as np
from numpy.typing import NDArray

from disaster_intel.adapters.cog_reader import (
    get_mpc_sas_token,
    lee_speckle_filter,
    read_cog_window,
    sign_mpc_href,
)
from disaster_intel.imagery.chips import SatelliteChip, create_chip_for_parent
from disaster_intel.imagery.embedder import ClayEmbedder, PrithviEmbedder
from disaster_intel.imagery.pca import DEFAULT_PCA_WEIGHTS, PCAReducer
from disaster_intel.imagery.pooling import pool_chip_to_cells

# Representative Western Ghats archetypes: coastal estuaries, laterite plains,
# Shirur & Agumbe escarpments, Madikeri/Kudremukh highlands, and eastern plateaus.
CALIBRATION_ANCHORS: tuple[tuple[str, float, float], ...] = (
    ("Shirur_NH66", 14.6036, 74.3712),
    ("Madikeri_Highland", 12.42, 75.74),
    ("Kudremukh_Ridge", 13.21, 75.25),
    ("Agumbe_Ghat", 13.508, 75.087),
    ("Mangaluru_Coast", 12.91, 74.85),
    ("Karwar_Kali", 14.81, 74.16),
    ("Kumta_Plain", 14.43, 74.45),
    ("Udupi_Delta", 13.34, 74.79),
    ("JogFalls_Gorge", 14.23, 74.81),
    ("Yellapur_Plateau", 14.96, 74.71),
)

# Clay v1 official metadata normalization statistics
S1_MEAN = (-12.113, -18.673)
S1_STD = (8.314, 8.017)
S2_BANDS: tuple[tuple[str, int, float, float], ...] = (
    ("blue", 1, 1105.0, 1809.0),
    ("green", 1, 1355.0, 1757.0),
    ("red", 1, 1552.0, 1888.0),
    ("nir08", 0, 2785.0, 1648.0),
    ("swir16", 0, 2388.0, 1470.0),
    ("swir22", 0, 1835.0, 1379.0),
)
DEM_MEAN = 300.0
DEM_STD = 350.0


def _resize_2d(
    arr: NDArray[np.float32], target_hw: tuple[int, int] = (224, 224)
) -> NDArray[np.float32]:
    import torch
    import torch.nn.functional as F

    clean = np.nan_to_num(arr, nan=float(np.nanmedian(arr)) if np.any(np.isfinite(arr)) else 0.0)
    t = torch.from_numpy(clean).unsqueeze(0).unsqueeze(0).float()
    resized = F.interpolate(t, size=target_hw, mode="bilinear", align_corners=False)
    return np.asarray(resized.squeeze(0).squeeze(0).numpy(), dtype=np.float32)


def _fetch_real_9band_chip(
    chip: SatelliteChip,
    client: httpx.Client,
    sas_token: str,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    bbox = (chip.min_lon, chip.min_lat, chip.max_lon, chip.max_lat)
    cube = np.zeros((9, chip.height_px, chip.width_px), dtype=np.float32)
    prov: dict[str, Any] = {"parent_cell": chip.parent_cell, "bbox": list(bbox)}

    # 1. Sentinel-1 RTC (VV, VH) from Microsoft Planetary Computer
    s1_resp = client.post(
        "https://planetarycomputer.microsoft.com/api/stac/v1/search",
        json={
            "collections": ["sentinel-1-rtc"],
            "intersects": {"type": "Point", "coordinates": [chip.center_lon, chip.center_lat]},
            "datetime": "2024-06-01T00:00:00Z/2024-09-15T23:59:59Z",
            "limit": 1,
        },
    )
    s1_resp.raise_for_status()
    s1_items = s1_resp.json().get("features", [])
    if not s1_items:
        raise RuntimeError(f"No Sentinel-1 RTC item covering {chip.parent_cell}")
    s1_item = s1_items[0]
    prov["s1_scene"] = s1_item["id"]
    for idx, pol in enumerate(("vv", "vh")):
        url = sign_mpc_href(s1_item["assets"][pol]["href"], sas_token)
        raw, _ = read_cog_window(url, bbox, overview_level=1, client=client)
        filt = lee_speckle_filter(raw) if raw.shape[0] >= 5 and raw.shape[1] >= 5 else raw
        valid = np.where(np.isfinite(filt) & (filt > 0.0), filt, 1e-6)
        db = 10.0 * np.log10(valid)
        norm = (db - S1_MEAN[idx]) / S1_STD[idx]
        cube[idx] = _resize_2d(norm.astype(np.float32), (chip.height_px, chip.width_px))

    # 2. Sentinel-2 L2A (6 optical bands) from Element84 Earth Search
    s2_resp = client.post(
        "https://earth-search.aws.element84.com/v1/search",
        json={
            "collections": ["sentinel-2-l2a"],
            "intersects": {"type": "Point", "coordinates": [chip.center_lon, chip.center_lat]},
            "datetime": "2024-01-01T00:00:00Z/2024-05-15T23:59:59Z",
            "query": {"eo:cloud_cover": {"lt": 15}},
            "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
            "limit": 1,
        },
    )
    s2_resp.raise_for_status()
    s2_items = s2_resp.json().get("features", [])
    if not s2_items:
        raise RuntimeError(f"No low-cloud Sentinel-2 L2A item covering {chip.parent_cell}")
    s2_item = s2_items[0]
    prov["s2_scene"] = s2_item["id"]
    for offset, (band, ov, mean_v, std_v) in enumerate(S2_BANDS):
        band_url = s2_item["assets"][band]["href"]
        raw, _ = read_cog_window(band_url, bbox, overview_level=ov, client=client)
        norm_arr = np.asarray(
            (raw.astype(np.float32) - np.float32(mean_v)) / np.float32(std_v), dtype=np.float32
        )
        cube[2 + offset] = _resize_2d(norm_arr, (chip.height_px, chip.width_px))

    # 3. Copernicus DEM GLO-30 COG from public S3
    lat_f = math.floor(chip.center_lat)
    lon_f = math.floor(chip.center_lon)
    tile_id = f"Copernicus_DSM_COG_10_N{lat_f:02d}_00_E{lon_f:03d}_00_DEM"
    dem_url = f"https://copernicus-dem-30m.s3.amazonaws.com/{tile_id}/{tile_id}.tif"
    prov["dem_tile"] = tile_id
    dem_raw, _ = read_cog_window(dem_url, bbox, overview_level=0, client=client)
    dem_norm = ((dem_raw.astype(np.float32) - np.float32(DEM_MEAN)) / np.float32(DEM_STD)).astype(
        np.float32
    )
    cube[8] = _resize_2d(dem_norm, (chip.height_px, chip.width_px))

    return cube, prov


def run_calibration(
    output_pca_path: Path = DEFAULT_PCA_WEIGHTS,
    n_components: int = 32,
) -> dict[str, Any]:
    """Stream real regional chips, run full Clay + Prithvi ViTs, and fit 32-D PCA weights."""
    clay = ClayEmbedder(use_full_encoder=True)
    prithvi = PrithviEmbedder(use_full_encoder=True)

    seen_p6: set[str] = set()
    targets: list[tuple[str, str]] = []
    for label, lat, lon in CALIBRATION_ANCHORS:
        p6 = h3.cell_to_parent(h3.latlng_to_cell(lat, lon, 7), 6)
        if p6 not in seen_p6:
            seen_p6.add(p6)
            targets.append((label, p6))

    all_tokens_768: list[NDArray[np.float32]] = []
    prithvi_norms: list[float] = []
    scenes_meta: list[dict[str, Any]] = []
    chips: list[tuple[str, SatelliteChip, NDArray[np.float32]]] = []

    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        sas_token = get_mpc_sas_token("sentinel-1-rtc", client)
        for label, p6 in targets:
            chip = create_chip_for_parent(p6)
            cube, prov = _fetch_real_9band_chip(chip, client, sas_token)
            prov["region"] = label
            emb_768 = clay.embed_chip(chip, cube)  # (14, 14, 768)
            prithvi_768 = prithvi.embed_chip(chip, cube[2:8])
            p_norm = float(np.linalg.norm(prithvi_768.reshape(-1, 768), axis=1).mean())
            prithvi_norms.append(p_norm)
            all_tokens_768.append(emb_768.reshape(-1, 768))
            chips.append((label, chip, emb_768))
            scenes_meta.append(prov)
            print(
                f"Calibrated {label:18s} ({p6}): s1={prov['s1_scene'][:28]} "
                f"s2={prov['s2_scene'][:24]} tokens={emb_768.reshape(-1, 768).shape}"
            )

    matrix = np.concatenate(all_tokens_768, axis=0)  # (N_tokens, 768)
    reducer = PCAReducer(n_components=n_components)
    reducer.fit(matrix)
    assert reducer.components_ is not None and reducer.mean_ is not None

    centered = matrix - reducer.mean_
    _, s_vals, _ = np.linalg.svd(centered, full_matrices=False)
    total_var = float(np.sum(s_vals**2))
    explained_ratio = (s_vals[:n_components] ** 2) / max(1e-12, total_var)
    cum_var = float(np.sum(explained_ratio))

    output_pca_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_pca_path,
        components=reducer.components_,
        mean=reducer.mean_,
        explained_variance_ratio=explained_ratio.astype(np.float32),
    )

    # Pool real H3 Res-7 32-D embeddings across all calibrated parent footprints
    cell_embs_32: dict[str, dict[str, Any]] = {}
    for _label, chip, emb_768 in chips:
        emb_32 = reducer.transform(emb_768).astype(np.float32)
        pooled = pool_chip_to_cells(chip, emb_32)
        for c7, cell_emb in pooled.items():
            cell_embs_32[c7] = {
                "embedding": [round(float(v), 5) for v in cell_emb.embedding],
                "coverage": round(float(cell_emb.coverage), 3),
            }

    cell_cache_path = output_pca_path.parent / "regional_cell_embeddings.json"
    cell_cache_path.write_text(json.dumps(cell_embs_32, indent=2), encoding="utf-8")

    meta = {
        "encoder": "Clay v1 12-layer DOFA ViT (serialized_state_dict.pt)",
        "auxiliary_check": "Prithvi-EO-1.0-100M 12-layer ViT",
        "num_parent_chips": len(chips),
        "total_patch_tokens": int(matrix.shape[0]),
        "n_components": n_components,
        "explained_variance_ratio_sum": round(cum_var, 4),
        "top5_component_variance": [round(float(v), 4) for v in explained_ratio[:5]],
        "prithvi_mean_token_norm": round(float(np.mean(prithvi_norms)), 4),
        "pooled_h3_res7_cells": len(cell_embs_32),
        "chips": scenes_meta,
    }
    meta_path = output_pca_path.parent / "pca_calibration_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit 32-D PCA from real Clay v1 regional chips")
    parser.add_argument("--output", type=Path, default=DEFAULT_PCA_WEIGHTS)
    parser.add_argument("--components", type=int, default=32)
    args = parser.parse_args()
    meta = run_calibration(output_pca_path=args.output, n_components=args.components)
    print("Saved PCA calibration metadata ->", args.output.parent / "pca_calibration_meta.json")
    print(f"Explained variance (32D / 768D): {meta['explained_variance_ratio_sum']:.2%}")


if __name__ == "__main__":
    main()

