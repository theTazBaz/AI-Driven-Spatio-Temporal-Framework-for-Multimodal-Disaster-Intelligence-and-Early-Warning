"""Download official pretrained Clay v1 and Prithvi-EO-1.0-100M weights and extract patch kernels.

Stores large checkpoints in gitignored `.cache/models/` and writes compact (<10 MB)
pretrained projection matrices into `src/disaster_intel/imagery/weights/` for fast
offline NumPy inference when PyTorch/checkpoints are not bundled.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import types
import zipfile
from pathlib import Path
from typing import Any

import httpx
import numpy as np

DEFAULT_MODEL_CACHE = Path(".cache/models")
DEFAULT_WEIGHTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "disaster_intel"
    / "imagery"
    / "weights"
)

# Clay v1 DOFA wavelengths (micrometers / cm-scale radar per Clay metadata.yaml)
# Channel order: [S1_VV, S1_VH, B02, B03, B04, B8A, B11, B12, DEM]
CLAY_9CH_WAVELENGTHS: tuple[float, ...] = (
    3.5,
    4.0,
    0.493,
    0.560,
    0.665,
    0.865,
    1.610,
    2.190,
    10.0,
)

PRITHVI_FILES: tuple[tuple[str, str], ...] = (
    (
        "https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-1.0-100M/resolve/main/Prithvi_EO_V1_100M.pt",
        "prithvi-eo-1.0-100m/Prithvi_EO_V1_100M.pt",
    ),
    (
        "https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-1.0-100M/raw/main/prithvi_mae.py",
        "prithvi-eo-1.0-100m/prithvi_mae.py",
    ),
    (
        "https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-1.0-100M/raw/main/config.yaml",
        "prithvi-eo-1.0-100m/config.yaml",
    ),
)

CLAY_FILES: tuple[tuple[str, str], ...] = (
    (
        "https://huggingface.co/made-with-clay/Clay-legacy/resolve/main/v1/compiled/clay-v1-encoder-cpu.pt2",
        "clay-v1/clay-v1-encoder-cpu.pt2",
    ),
    (
        "https://raw.githubusercontent.com/Clay-foundation/model/main/configs/metadata.yaml",
        "clay-v1/metadata.yaml",
    ),
    (
        "https://raw.githubusercontent.com/Clay-foundation/model/main/claymodel/__init__.py",
        "clay-v1/__init__.py",
    ),
    (
        "https://raw.githubusercontent.com/Clay-foundation/model/main/claymodel/backbone.py",
        "clay-v1/backbone.py",
    ),
    (
        "https://raw.githubusercontent.com/Clay-foundation/model/main/claymodel/factory.py",
        "clay-v1/factory.py",
    ),
    (
        "https://raw.githubusercontent.com/Clay-foundation/model/main/claymodel/model.py",
        "clay-v1/model.py",
    ),
    (
        "https://raw.githubusercontent.com/Clay-foundation/model/main/claymodel/utils.py",
        "clay-v1/utils.py",
    ),
)


def _download_file(url: str, dest: Path, client: httpx.Client) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(262144):
                fh.write(chunk)
    tmp.replace(dest)


def download_pretrained_checkpoints(cache_dir: Path = DEFAULT_MODEL_CACHE) -> dict[str, Path]:
    """Download Prithvi-EO-1.0-100M and Clay v1 encoder files into `.cache/models/`."""
    paths: dict[str, Path] = {}
    with httpx.Client(follow_redirects=True, timeout=300.0) as client:
        for url, rel in (*PRITHVI_FILES, *CLAY_FILES):
            dst = cache_dir / rel
            _download_file(url, dst, client)
            paths[rel] = dst
    return paths


def extract_patch_projection_weights(
    cache_dir: Path = DEFAULT_MODEL_CACHE,
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
) -> dict[str, Any]:
    """Extract genuine pretrained patch-projection kernels into compact .npz files."""
    import importlib

    import torch
    import torch.nn.functional as F

    weights_dir.mkdir(parents=True, exist_ok=True)

    # 1. Prithvi-EO-1.0-100M (768, 6, 1, 16, 16) -> (768, 6, 16, 16)
    p_ckpt = torch.load(
        cache_dir / "prithvi-eo-1.0-100m" / "Prithvi_EO_V1_100M.pt",
        map_location="cpu",
        weights_only=True,
    )
    p_w = p_ckpt["encoder.patch_embed.proj.weight"][:, :, 0, :, :].numpy().astype(np.float32)
    p_b = p_ckpt["encoder.patch_embed.proj.bias"].numpy().astype(np.float32)
    p_out = weights_dir / "prithvi_patch_embed.npz"
    np.savez_compressed(p_out, weights=p_w, bias=p_b)

    # 2. Clay v1 DOFA DynamicEmbedding -> (768, 9, 8, 8) interpolated -> (768, 9, 16, 16)
    c_dir = cache_dir / "clay-v1"
    pkg = types.ModuleType("claymodel")
    pkg.__path__ = [str(c_dir.resolve())]
    sys.modules["claymodel"] = pkg
    clay_mod = importlib.import_module("claymodel.model")
    clay_utils = importlib.import_module("claymodel.utils")

    enc = clay_mod.Encoder(
        mask_ratio=0.0,
        patch_size=8,
        shuffle=False,
        dim=768,
        depth=12,
        heads=12,
        dim_head=64,
        mlp_ratio=4.0,
    )
    with (
        zipfile.ZipFile(c_dir / "clay-v1-encoder-cpu.pt2") as zf,
        zf.open("serialized_state_dict.pt") as fh,
    ):
        raw_sd = torch.load(io.BytesIO(fh.read()), map_location="cpu", weights_only=True)
    enc.load_state_dict(
        {k.removeprefix("clay_encoder."): v for k, v in raw_sd.items()}, strict=True
    )
    enc.eval()

    with torch.no_grad():
        waves = torch.tensor(CLAY_9CH_WAVELENGTHS, dtype=torch.float32)
        w_emb = enc.patch_embedding.fclayer(clay_utils.posemb_sincos_1d(waves, 128))
        w_gen, b_gen = enc.patch_embedding.weight_generator(w_emb)
        # Apply DOFA's 0.02 factor and area-preserving 8x8 -> 16x16 resampling (* 0.25)
        k_8 = w_gen.view(len(CLAY_9CH_WAVELENGTHS), 768, 8, 8).permute(1, 0, 2, 3) * 0.02
        k_16 = F.interpolate(k_8, size=(16, 16), mode="bilinear", align_corners=False) * 0.25
        c_w = k_16.numpy().astype(np.float32)
        c_b = b_gen.numpy().astype(np.float32)

    c_out = weights_dir / "clay_v1_patch_embed.npz"
    np.savez_compressed(c_out, weights=c_w, bias=c_b)

    meta = {
        "prithvi": {
            "source": "ibm-nasa-geospatial/Prithvi-EO-1.0-100M",
            "checkpoint": "Prithvi_EO_V1_100M.pt",
            "tensor": "encoder.patch_embed.proj.weight[:, :, 0, :, :]",
            "shape": list(p_w.shape),
            "bytes": p_out.stat().st_size,
        },
        "clay_v1": {
            "source": "made-with-clay/Clay-legacy",
            "checkpoint": "v1/compiled/clay-v1-encoder-cpu.pt2 (serialized_state_dict.pt)",
            "generator": "DynamicEmbedding.WavesTransformer (DOFA)",
            "wavelengths_um_or_cm": list(CLAY_9CH_WAVELENGTHS),
            "shape": list(c_w.shape),
            "bytes": c_out.stat().st_size,
        },
    }
    (weights_dir / "weights_manifest.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pretrained Clay v1 and Prithvi weights")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_MODEL_CACHE)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()

    download_pretrained_checkpoints(args.cache_dir)
    if not args.skip_extract:
        meta = extract_patch_projection_weights(args.cache_dir, args.weights_dir)
        print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

