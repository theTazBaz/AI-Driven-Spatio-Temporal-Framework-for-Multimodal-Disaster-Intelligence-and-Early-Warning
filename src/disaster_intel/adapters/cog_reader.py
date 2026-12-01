"""Cloud Optimized GeoTIFF (COG) HTTP-Range reader and SAR image filters.

Allows zero-disk-retention windowed streaming of tiled GeoTIFF/COG tiles over
HTTPS using only byte-range requests (no full multi-gigabyte file downloads),
alongside pure-NumPy Lee speckle filtering and Otsu adaptive thresholding.
"""

from __future__ import annotations

import io
import math
from typing import IO, Any, cast

import httpx
import numpy as np
import tifffile
from numpy.typing import NDArray
from rasterio.warp import transform


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only binary stream backed by HTTP Range requests with block cache."""

    def __init__(
        self,
        url: str,
        total_size: int,
        client: httpx.Client,
        block_size: int = 65536,
        tail_cache: tuple[int, bytes] | None = None,
    ) -> None:
        self.url = url
        self.size = total_size
        self._client = client
        self._block_size = max(4096, block_size)
        self._pos = 0
        self._blocks: dict[int, bytes] = {}
        self._tail_start = tail_cache[0] if tail_cache is not None else total_size
        self._tail_bytes = tail_cache[1] if tail_cache is not None else b""
        self.bytes_read = 0
        self.requests_made = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = max(0, offset)
        elif whence == io.SEEK_CUR:
            self._pos = max(0, self._pos + offset)
        elif whence == io.SEEK_END:
            self._pos = max(0, self.size + offset)
        return self._pos

    def _fetch_range(self, start: int, end_inclusive: int) -> bytes:
        resp = self._client.get(self.url, headers={"Range": f"bytes={start}-{end_inclusive}"})
        resp.raise_for_status()
        data = resp.content
        self.bytes_read += len(data)
        self.requests_made += 1
        return data

    def read(self, n: int = -1) -> bytes:
        if n == -1:
            n = self.size - self._pos
        if n <= 0 or self._pos >= self.size:
            return b""
        remaining = min(n, self.size - self._pos)
        if self._pos >= self._tail_start:
            off = self._pos - self._tail_start
            chunk = self._tail_bytes[off : off + remaining]
            self._pos += len(chunk)
            return chunk

        # Large contiguous reads (> block_size) go directly without polluting block cache
        if remaining > self._block_size * 2:
            end_inc = min(self.size, self._pos + remaining) - 1
            data = self._fetch_range(self._pos, end_inc)
            self._pos += len(data)
            return data

        out = bytearray()
        while len(out) < remaining and self._pos < self.size:
            blk_idx = self._pos // self._block_size
            blk_start = blk_idx * self._block_size
            blk = self._blocks.get(blk_idx)
            if blk is None:
                blk_end = min(self.size, blk_start + self._block_size) - 1
                blk = self._fetch_range(blk_start, blk_end)
                if len(self._blocks) > 256:
                    self._blocks.clear()
                self._blocks[blk_idx] = blk
            in_blk = self._pos - blk_start
            take = min(remaining - len(out), len(blk) - in_blk)
            if take <= 0:
                break
            out.extend(blk[in_blk : in_blk + take])
            self._pos += take
        return bytes(out)


def get_mpc_sas_token(collection: str, client: httpx.Client) -> str:
    """Request an anonymous read-only SAS query token for a Planetary Computer collection."""
    resp = client.get(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection}")
    resp.raise_for_status()
    return str(resp.json()["token"])


def sign_mpc_href(href: str, token: str) -> str:
    """Append a Planetary Computer SAS token to a blob asset URL."""
    sep = "&" if "?" in href else "?"
    return f"{href}{sep}{token}"


def _resolve_crs_code(geotags: dict[str, Any]) -> str:
    pcs = geotags.get("ProjectedCSTypeGeoKey")
    if pcs is not None:
        code = int(pcs)
        if code != 32767:
            return f"EPSG:{code}"
    gcs = geotags.get("GeographicTypeGeoKey")
    if gcs is not None:
        code = int(gcs)
        if code != 32767:
            return f"EPSG:{code}"
    return "EPSG:4326"


def read_cog_window(
    url: str,
    bbox_wgs84: tuple[float, float, float, float],
    overview_level: int = 0,
    client: httpx.Client | None = None,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Stream only COG tiles overlapping bbox_wgs84=(min_lon, min_lat, max_lon, max_lat)."""
    own_client = client is None
    http = client or httpx.Client(follow_redirects=True, timeout=120.0)
    try:
        head = http.head(url)
        head.raise_for_status()
        total_size = int(head.headers["content-length"])
        rf = HttpRangeFile(url, total_size, http, block_size=65536)

        with tifffile.TiffFile(cast(IO[bytes], rf)) as tf:
            p0 = tf.pages[0]
            lvl = max(0, min(overview_level, len(tf.pages) - 1))
            page = tf.pages[lvl]
            assert isinstance(p0, tifffile.TiffPage)
            assert isinstance(page, tifffile.TiffPage)
            gt = p0.geotiff_tags or {}
            px_scale0 = gt["ModelPixelScale"]
            tie0 = gt["ModelTiepoint"]
            origin_x = float(tie0[3])
            origin_y = float(tie0[4])

            scale_x = float(px_scale0[0]) * (p0.shape[1] / page.shape[1])
            scale_y = float(px_scale0[1]) * (p0.shape[0] / page.shape[0])
            crs_str = _resolve_crs_code(gt)

            min_lon, min_lat, max_lon, max_lat = bbox_wgs84
            xs_c = [min_lon, max_lon, min_lon, max_lon]
            ys_c = [min_lat, min_lat, max_lat, max_lat]
            if crs_str != "EPSG:4326":
                tx, ty = transform("EPSG:4326", crs_str, xs_c, ys_c)
            else:
                tx, ty = xs_c, ys_c

            e_min, e_max = min(tx), max(tx)
            n_min, n_max = min(ty), max(ty)
            h, w = int(page.shape[0]), int(page.shape[1])
            c0 = max(0, math.floor((e_min - origin_x) / scale_x))
            c1 = min(w, math.ceil((e_max - origin_x) / scale_x))
            r0 = max(0, math.floor((origin_y - n_max) / scale_y))
            r1 = min(h, math.ceil((origin_y - n_min) / scale_y))

            if r1 <= r0 or c1 <= c0:
                raise ValueError(
                    f"COG {url} does not overlap requested bbox {bbox_wgs84} (CRS {crs_str})"
                )

            roi = np.full((r1 - r0, c1 - c0), np.nan, dtype=np.float32)
            fh = tf.filehandle
            tiles_decoded = 0

            if page.is_tiled:
                tw, tl = int(page.tilewidth), int(page.tilelength)
                tiles_across = (w + tw - 1) // tw
                tr0, tr1 = r0 // tl, (r1 - 1) // tl
                tc0, tc1 = c0 // tw, (c1 - 1) // tw
                for tr in range(tr0, tr1 + 1):
                    for tc in range(tc0, tc1 + 1):
                        t_idx = tr * tiles_across + tc
                        byte_cnt = page.databytecounts[t_idx]
                        if byte_cnt <= 0:
                            continue
                        fh.seek(page.dataoffsets[t_idx])
                        raw = fh.read(byte_cnt)
                        tile_arr, _, _ = page.decode(raw, t_idx)
                        tile_arr = np.asarray(tile_arr, dtype=np.float32).squeeze()
                        tiles_decoded += 1

                        py0, py1 = tr * tl, tr * tl + tile_arr.shape[0]
                        px0, px1 = tc * tw, tc * tw + tile_arr.shape[1]
                        iy0, iy1 = max(r0, py0), min(r1, py1)
                        ix0, ix1 = max(c0, px0), min(c1, px1)
                        roi[iy0 - r0 : iy1 - r0, ix0 - c0 : ix1 - c0] = tile_arr[
                            iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0
                        ]
            else:
                full = np.asarray(page.asarray(), dtype=np.float32).squeeze()
                roi = full[r0:r1, c0:c1]
                tiles_decoded = 1

            meta = {
                "crs": crs_str,
                "origin_x": origin_x + c0 * scale_x,
                "origin_y": origin_y - r0 * scale_y,
                "scale_x": scale_x,
                "scale_y": scale_y,
                "overview_level": lvl,
                "shape": roi.shape,
                "tiles_decoded": tiles_decoded,
                "bytes_read": rf.bytes_read,
                "total_cog_bytes": total_size,
                "requests_made": rf.requests_made,
            }
            return roi, meta
    finally:
        if own_client:
            http.close()


def _box_sum_2d(arr: NDArray[np.float64], radius: int) -> NDArray[np.float64]:
    """O(H*W) 2D box sum using zero-padded integral images."""
    h, w = arr.shape
    padded = np.pad(arr, ((radius + 1, radius), (radius + 1, radius)), mode="constant")
    cs = padded.cumsum(axis=0).cumsum(axis=1)
    r2 = 2 * radius + 1
    return np.asarray(
        cs[r2 : r2 + h, r2 : r2 + w]
        - cs[:h, r2 : r2 + w]
        - cs[r2 : r2 + h, :w]
        + cs[:h, :w],
        dtype=np.float64,
    )


def lee_speckle_filter(
    img: NDArray[np.floating[Any]],
    window_size: int = 5,
    damping: float = 1.0,
) -> NDArray[np.float32]:
    """Enhanced Lee adaptive SAR speckle filter over positive linear intensities/amplitudes."""
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for Lee filter, got shape {arr.shape}")
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError(f"window_size must be an odd integer >= 3, got {window_size}")

    valid = np.isfinite(arr) & (arr > 0.0)
    if not np.any(valid):
        return np.full(arr.shape, np.nan, dtype=np.float32)

    radius = window_size // 2
    vals = np.where(valid, arr, 0.0)
    cnt = _box_sum_2d(valid.astype(np.float64), radius)
    safe_cnt = np.maximum(cnt, 1.0)

    mean = _box_sum_2d(vals, radius) / safe_cnt
    sq_mean = _box_sum_2d(vals * vals, radius) / safe_cnt
    var = np.maximum(0.0, sq_mean - mean * mean)

    # Estimate multiplicative speckle noise variance ratio (sigma_v^2) robustly across scene
    interior = valid & (cnt >= max(3.0, 0.5 * window_size * window_size))
    if np.any(interior):
        cv2 = var[interior] / np.maximum(mean[interior] ** 2, 1e-18)
        sigma_v2 = float(np.clip(np.median(cv2), 0.01, 0.50))
    else:
        sigma_v2 = 0.23

    noise_var = (sigma_v2 * (mean**2)) / max(0.1, damping)
    safe_var = np.where(var > 1e-18, var, 1.0)
    weight = np.where(var > 1e-18, np.clip(1.0 - noise_var / safe_var, 0.0, 1.0), 0.0)
    filtered = mean + weight * (vals - mean)
    out = np.where(valid & (filtered > 0.0), filtered, np.nan)
    return out.astype(np.float32)


def otsu_threshold(
    values_db: NDArray[np.floating[Any]],
    bins: int = 256,
    default_db: float = -18.0,
    min_std_db: float = 1.0,
) -> float:
    """Adaptive Otsu bimodal threshold on decibel SAR backscatter."""
    flat = np.asarray(values_db, dtype=np.float64).ravel()
    valid = flat[np.isfinite(flat) & (flat >= -40.0) & (flat <= 10.0)]
    if len(valid) < 50 or float(np.std(valid)) < min_std_db:
        return default_db

    hist, edges = np.histogram(valid, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    weight1 = np.cumsum(hist).astype(np.float64)
    weight2 = np.cumsum(hist[::-1])[::-1].astype(np.float64)

    mean1 = np.cumsum(hist * centers) / np.maximum(weight1, 1.0)
    mean2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(weight2[::-1], 1.0))[::-1]

    variance = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    if not np.any(variance > 0):
        return default_db
    idx = int(np.argmax(variance))
    return float(centers[idx])
