"""Himawari-8/9 AHI Standard Data (HSD) & 2D Geostationary IR Swath Reader.

Decodes open-access JMA Himawari-9 Band 13 (10.407 um clean TIR-1 window) HSD
Level-1b binary segments directly in memory via Python stdlib ``bz2`` + ``struct``
and NumPy, applies official CGMS geostationary navigation + inverse Planck
radiometric calibration, and samples brightness temperatures onto active
``CoastalGrid`` H3 Res-7 cell centroids without retaining temporary files.

Also provides vectorized 2D swath sampling so INSAT-3D/3DR L1B HDF5 and NOAA
GMGSI-LW files with 2D ``(H, W)`` Latitude/Longitude coordinate arrays can be
geolocated directly onto H3 cells.
"""

from __future__ import annotations

import bz2
import math
import struct
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from disaster_intel.grid import CoastalGrid

HIMAWARI_S3_URL_TEMPLATE = (
    "https://noaa-himawari9.s3.amazonaws.com/AHI-L1b-FLDK/"
    "{year:04d}/{month:02d}/{day:02d}/{hour:02d}{minute:02d}/"
    "HS_H09_{year:04d}{month:02d}{day:02d}_{hour:02d}{minute:02d}_"
    "B13_FLDK_R20_S{seg:02d}10.DAT.bz2"
)

# Segment S0410 (global lines 1651..2200) covers 100% of Coastal Karnataka /
# Western Ghats (11.9-15.6 N spans global lines ~1997.8..2161.9).
DEFAULT_HIMAWARI_SEGMENT = 4


@dataclass(frozen=True)
class HimawariHSDHeader:
    """Decoded JMA Himawari Standard Data (HSD) Blocks 1, 2, 3, 5, and 7."""

    total_hdr_len: int
    bits_per_pixel: int
    ncols: int
    nlines: int
    compression_flag: int
    sub_lon: float
    cfac: int
    lfac: int
    coff: float
    loff: float
    sat_dist: float
    r_eq: float
    r_pol: float
    band_no: int
    cwl_um: float
    valid_bits: int
    count_err: int
    count_out: int
    rad_gain: float
    rad_offset: float
    c0: float
    c1: float
    c2: float
    C0: float
    C1: float
    C2: float
    c_light: float
    h_planck: float
    k_boltz: float
    tot_segs: int
    seg_no: int
    first_line: int


def unpack_hsd_payload(raw_bytes: bytes) -> tuple[HimawariHSDHeader, NDArray[np.uint16]]:
    """Decompress (if bzip2-compressed) and parse JMA HSD Blocks 1-7 + pixel array."""
    raw = bz2.decompress(raw_bytes) if raw_bytes[:3] == b"BZh" else raw_bytes
    if len(raw) < 256:
        raise ValueError(f"HSD payload too small ({len(raw)} bytes)")

    # Block 1: Basic Information
    b1_num = raw[0]
    if b1_num != 1:
        raise ValueError(f"Expected HSD Block 1 at offset 0, got {b1_num}")
    l1 = int(struct.unpack_from("<H", raw, 1)[0])
    total_hdr_len = int(struct.unpack_from("<I", raw, 70)[0])

    # Block 2: Data Information
    off = l1
    if raw[off] != 2:
        raise ValueError(f"Expected HSD Block 2 at offset {off}, got {raw[off]}")
    l2 = int(struct.unpack_from("<H", raw, off + 1)[0])
    bits_per_pixel, ncols, nlines, comp_flag = (
        int(x) for x in struct.unpack_from("<HHHH", raw, off + 3)
    )

    # Block 3: Projection Information
    off += l2
    if raw[off] != 3:
        raise ValueError(f"Expected HSD Block 3 at offset {off}, got {raw[off]}")
    l3 = int(struct.unpack_from("<H", raw, off + 1)[0])
    sub_lon, cfac, lfac, coff, loff, sat_dist, r_eq, r_pol = struct.unpack_from(
        "<dIIffddd", raw, off + 3
    )

    # Block 4: Navigation Information (skip variable length)
    off += l3
    l4 = int(struct.unpack_from("<H", raw, off + 1)[0])

    # Block 5: Calibration Information
    off += l4
    if raw[off] != 5:
        raise ValueError(f"Expected HSD Block 5 at offset {off}, got {raw[off]}")
    l5 = int(struct.unpack_from("<H", raw, off + 1)[0])
    band_no, cwl_um, valid_bits, count_err, count_out, rad_gain, rad_offset = (
        struct.unpack_from("<HdHHHdd", raw, off + 3)
    )
    c0, c1, c2, uc0, uc1, uc2, c_light, h_planck, k_boltz = struct.unpack_from(
        "<ddddddddd", raw, off + 35
    )

    # Block 6: Inter-calibration (skip)
    off += l5
    l6 = int(struct.unpack_from("<H", raw, off + 1)[0])

    # Block 7: Segment Information
    off += l6
    if raw[off] != 7:
        raise ValueError(f"Expected HSD Block 7 at offset {off}, got {raw[off]}")
    tot_segs, seg_no, first_line = (int(x) for x in struct.unpack_from("<BBH", raw, off + 3))

    expected_data_bytes = int(nlines) * int(ncols) * 2
    if len(raw) < total_hdr_len + expected_data_bytes:
        raise ValueError(
            f"Truncated HSD image segment: need {total_hdr_len + expected_data_bytes} B, "
            f"got {len(raw)} B"
        )

    pixels = np.frombuffer(
        raw, dtype="<u2", count=int(nlines) * int(ncols), offset=total_hdr_len
    ).reshape((nlines, ncols))

    header = HimawariHSDHeader(
        total_hdr_len=total_hdr_len,
        bits_per_pixel=bits_per_pixel,
        ncols=ncols,
        nlines=nlines,
        compression_flag=comp_flag,
        sub_lon=float(sub_lon),
        cfac=int(cfac),
        lfac=int(lfac),
        coff=float(coff),
        loff=float(loff),
        sat_dist=float(sat_dist),
        r_eq=float(r_eq),
        r_pol=float(r_pol),
        band_no=int(band_no),
        cwl_um=float(cwl_um),
        valid_bits=int(valid_bits),
        count_err=int(count_err),
        count_out=int(count_out),
        rad_gain=float(rad_gain),
        rad_offset=float(rad_offset),
        c0=float(c0),
        c1=float(c1),
        c2=float(c2),
        C0=float(uc0),
        C1=float(uc1),
        C2=float(uc2),
        c_light=float(c_light),
        h_planck=float(h_planck),
        k_boltz=float(k_boltz),
        tot_segs=tot_segs,
        seg_no=seg_no,
        first_line=first_line,
    )
    return header, pixels


def latlon_to_hsd_linecol(
    lats: NDArray[np.float64],
    lons: NDArray[np.float64],
    hdr: HimawariHSDHeader,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Map geographic (lat, lon) arrays to 1-based global HSD (line, col) + visible mask."""
    phi = np.radians(lats)
    lam = np.radians(lons)
    lam_0 = math.radians(hdr.sub_lon)

    r_ratio_sq = (hdr.r_pol / hdr.r_eq) ** 2
    e2 = 1.0 - r_ratio_sq

    c_lat = np.arctan(r_ratio_sq * np.tan(phi))
    cos_clat = np.cos(c_lat)
    rl = hdr.r_pol / np.sqrt(1.0 - e2 * cos_clat * cos_clat)

    dlam = lam - lam_0
    px = rl * cos_clat * np.cos(dlam)
    r1 = hdr.sat_dist - px
    r2 = -rl * cos_clat * np.sin(dlam)
    r3 = rl * np.sin(c_lat)
    rn = np.sqrt(r1 * r1 + r2 * r2 + r3 * r3)

    dot = r1 * px - r2 * r2 - r3 * r3 * (hdr.r_eq / hdr.r_pol) ** 2
    visible = (r1 > 0.0) & (dot > 0.0) & (rn > 0.0)

    x_deg = np.degrees(np.arctan2(-r2, np.where(r1 > 0.0, r1, 1.0)))
    sin_arg = np.clip(-r3 / np.where(rn > 0.0, rn, 1.0), -1.0, 1.0)
    y_deg = np.degrees(np.arcsin(sin_arg))

    col = hdr.coff + x_deg * (hdr.cfac / 65536.0)
    line = hdr.loff + y_deg * (hdr.lfac / 65536.0)
    return line, col, visible


def counts_to_brightness_temp_k(
    counts: NDArray[np.float64],
    hdr: HimawariHSDHeader,
) -> NDArray[np.float64]:
    """Convert raw AHI Band 13 counts to brightness temperature in Kelvin via Planck law."""
    rad = hdr.rad_gain * counts + hdr.rad_offset  # W / (m^2 sr um)
    out = np.full(counts.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(rad) & (rad > 0.0)
    if not np.any(valid):
        return out

    lam_m = hdr.cwl_um * 1e-6
    c1_p = 2.0 * hdr.h_planck * (hdr.c_light**2)
    c2_p = hdr.h_planck * hdr.c_light / (hdr.k_boltz * lam_m)

    term = 1.0 + c1_p / ((lam_m**5) * rad[valid] * 1e6)
    pos_term = term > 1.0
    te = np.full(rad[valid].shape, np.nan, dtype=np.float64)
    te[pos_term] = c2_p / np.log(term[pos_term])
    tb = hdr.c0 + hdr.c1 * te + hdr.c2 * (te**2)
    out[valid] = tb
    return out


def parse_himawari_hsd_to_grid(
    raw_bytes: bytes,
    scan_time: datetime,
    grid: CoastalGrid,
    bbox: tuple[float, float, float, float] | None = None,
    stride: int = 1,
) -> tuple[HimawariHSDHeader, list[dict[str, float]]]:
    """Sample calibrated Himawari-9 B13 brightness temperatures onto CoastalGrid centroids."""
    del scan_time
    hdr, pixels = unpack_hsd_payload(raw_bytes)

    target_points: list[tuple[float, float]] = []
    cells = grid.cells[:: max(1, stride)]
    for cell in cells:
        lat, lon = grid.cell_to_latlng(cell)
        if bbox is not None:
            min_lon, min_lat, max_lon, max_lat = bbox
            if not (min_lon <= lon <= max_lon and min_lat <= lat <= max_lat):
                continue
        target_points.append((lat, lon))

    if not target_points:
        return hdr, []

    lats = np.array([p[0] for p in target_points], dtype=np.float64)
    lons = np.array([p[1] for p in target_points], dtype=np.float64)
    line_1b, col_1b, visible = latlon_to_hsd_linecol(lats, lons, hdr)

    row_f = line_1b - float(hdr.first_line)
    col_f = col_1b - 1.0

    in_seg = (
        visible
        & (row_f >= 0.0)
        & (row_f <= float(hdr.nlines - 1))
        & (col_f >= 0.0)
        & (col_f <= float(hdr.ncols - 1))
    )
    if not np.any(in_seg):
        return hdr, []

    r0 = np.floor(row_f[in_seg]).astype(np.int64)
    c0 = np.floor(col_f[in_seg]).astype(np.int64)
    r1 = np.minimum(r0 + 1, hdr.nlines - 1)
    c1 = np.minimum(c0 + 1, hdr.ncols - 1)
    dr = row_f[in_seg] - r0.astype(np.float64)
    dc = col_f[in_seg] - c0.astype(np.float64)

    v00 = pixels[r0, c0].astype(np.float64)
    v01 = pixels[r0, c1].astype(np.float64)
    v10 = pixels[r1, c0].astype(np.float64)
    v11 = pixels[r1, c1].astype(np.float64)

    bad_vals = {float(hdr.count_err), float(hdr.count_out), 65535.0, 0.0}
    ok00 = ~np.isin(v00, list(bad_vals))
    ok01 = ~np.isin(v01, list(bad_vals))
    ok10 = ~np.isin(v10, list(bad_vals))
    ok11 = ~np.isin(v11, list(bad_vals))
    all_ok = ok00 & ok01 & ok10 & ok11

    bilinear_counts = (
        (1.0 - dr) * (1.0 - dc) * v00
        + (1.0 - dr) * dc * v01
        + dr * (1.0 - dc) * v10
        + dr * dc * v11
    )
    nr = np.rint(row_f[in_seg]).astype(np.int64)
    nc = np.rint(col_f[in_seg]).astype(np.int64)
    nearest_counts = pixels[nr, nc].astype(np.float64)
    nearest_ok = ~np.isin(nearest_counts, list(bad_vals))

    sampled_counts = np.where(
        all_ok, bilinear_counts, np.where(nearest_ok, nearest_counts, np.nan)
    )
    tb_k = counts_to_brightness_temp_k(sampled_counts, hdr)

    sel_lats = lats[in_seg]
    sel_lons = lons[in_seg]
    items: list[dict[str, float]] = []
    for idx in range(len(tb_k)):
        val = float(tb_k[idx])
        if 140.0 <= val <= 350.0 and math.isfinite(val):
            items.append(
                {
                    "lat": float(sel_lats[idx]),
                    "lon": float(sel_lons[idx]),
                    "cloud_top_tb": round(val, 3),
                }
            )
    return hdr, items


def sample_2d_ir_swath(
    data: NDArray[np.float64],
    lats_2d: NDArray[np.float64],
    lons_2d: NDArray[np.float64],
    grid: CoastalGrid,
    bbox: tuple[float, float, float, float] | None = None,
    max_distance_deg: float = 0.25,
) -> list[dict[str, float]]:
    """Sample an irregular or geostationary 2D (H, W) IR swath onto CoastalGrid cells."""
    if data.shape != lats_2d.shape or data.shape != lons_2d.shape:
        raise ValueError(
            f"Swath shape mismatch: data={data.shape}, lat={lats_2d.shape}, lon={lons_2d.shape}"
        )

    eff_bbox = bbox if bbox is not None else (73.5, 11.5, 76.5, 15.8)
    min_lon, min_lat, max_lon, max_lat = eff_bbox
    pad = max(0.5, max_distance_deg * 2.0)

    in_box = (
        np.isfinite(lats_2d)
        & np.isfinite(lons_2d)
        & np.isfinite(data)
        & (lats_2d >= min_lat - pad)
        & (lats_2d <= max_lat + pad)
        & (lons_2d >= min_lon - pad)
        & (lons_2d <= max_lon + pad)
    )
    if not np.any(in_box):
        return []

    sub_lats = lats_2d[in_box]
    sub_lons = lons_2d[in_box]
    sub_vals = data[in_box]

    results: list[dict[str, float]] = []
    max_dist_sq = max_distance_deg * max_distance_deg
    for cell in grid.cells:
        c_lat, c_lon = grid.cell_to_latlng(cell)
        if not (min_lon <= c_lon <= max_lon and min_lat <= c_lat <= max_lat):
            continue
        d2 = (sub_lats - c_lat) ** 2 + (sub_lons - c_lon) ** 2
        best_idx = int(np.argmin(d2))
        if float(d2[best_idx]) <= max_dist_sq:
            results.append(
                {
                    "lat": c_lat,
                    "lon": c_lon,
                    "cloud_top_tb": float(sub_vals[best_idx]),
                }
            )
    return results
