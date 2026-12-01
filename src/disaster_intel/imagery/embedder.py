"""Increment 11 & 15 — Embedder interface, Prithvi, Clay, and Fake embedders.

Embedders extract spatio-temporal representations from satellite imagery chips:
- PrithviEmbedder: NASA-IBM Prithvi-EO-2.0 optical foundation model backbone.
- ClayEmbedder: Multimodal Clay Foundation Model fusing SAR + Optical + DEM.
- FakeEmbedder: Deterministic embedder for offline unit tests without model weights.
- get_embedder: Configuration switch supporting runtime model selection.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from disaster_intel.imagery.chips import SatelliteChip

DEFAULT_CLAY_WEIGHTS = Path(__file__).parent / "weights" / "clay_v1_patch_embed.npz"
DEFAULT_PRITHVI_WEIGHTS = Path(__file__).parent / "weights" / "prithvi_patch_embed.npz"


@runtime_checkable
class Embedder(Protocol):
    """Protocol for satellite imagery foundation model embedders."""

    @property
    def embed_dim(self) -> int:
        """Embedding dimension size."""
        ...

    def embed_chip(
        self,
        chip: SatelliteChip,
        image_data: np.ndarray | None = None,
        cloud_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Embed an imagery chip into a grid of patch tokens.

        Returns:
            np.ndarray: Array of shape (num_patches_y, num_patches_x, embed_dim) as float32.
        """
        ...


class FakeEmbedder:
    """Deterministic, CPU-only fake embedder for testing spatial pooling and specs."""

    def __init__(
        self,
        embed_dim: int = 768,
        mode: Literal["deterministic", "constant", "random"] = "deterministic",
        constant_val: float = 1.0,
        seed: int = 42,
    ) -> None:
        self._embed_dim = embed_dim
        self.mode = mode
        self.constant_val = constant_val
        self.seed = seed

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    def embed_chip(
        self,
        chip: SatelliteChip,
        image_data: np.ndarray | None = None,
        cloud_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        ny = chip.height_px // chip.patch_size_px
        nx = chip.width_px // chip.patch_size_px

        if self.mode == "constant":
            return np.full((ny, nx, self._embed_dim), self.constant_val, dtype=np.float32)

        if self.mode == "random":
            rng = np.random.default_rng(self.seed)
            return rng.standard_normal((ny, nx, self._embed_dim)).astype(np.float32)

        # Deterministic mode: analytical function of row, col, and channel
        out = np.zeros((ny, nx, self._embed_dim), dtype=np.float32)
        for r in range(ny):
            for c in range(nx):
                base = float(r * nx + c + 1)
                for d in range(self._embed_dim):
                    out[r, c, d] = (base + float(d) * 0.1) % 10.0
        return out


class PrithviEmbedder:
    """NASA-IBM Prithvi-EO-1.0-100M geospatial foundation model embedder.

    Produces ViT patch embeddings from 6-band optical Sentinel-2 / HLS data:
    B02 (Blue), B03 (Green), B04 (Red), B8A (Narrow NIR), B11 (SWIR 1), B12 (SWIR 2).
    Uses extracted pretrained patch_embed weights by default for fast CPU inference,
    and full 12-layer ViT transformer weights when ``use_full_encoder=True``.
    """

    DEFAULT_CHECKPOINT_DIR = Path(".cache/models/prithvi-eo-1.0-100m")

    def __init__(
        self,
        embed_dim: int = 768,
        patch_size: int = 16,
        in_channels: int = 6,
        seed: int = 42,
        weights_path: Path | str | None = None,
        use_full_encoder: bool = False,
        model_cache_dir: Path | str | None = None,
    ) -> None:
        self._embed_dim = embed_dim
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.seed = seed
        self.use_full_encoder = use_full_encoder
        self._checkpoint_dir = (
            Path(model_cache_dir) if model_cache_dir else self.DEFAULT_CHECKPOINT_DIR
        )
        self._full_model: Any = None
        self.is_pretrained = False

        target_weights = Path(weights_path) if weights_path else DEFAULT_PRITHVI_WEIGHTS
        if target_weights.is_file() and in_channels == 6 and patch_size == 16 and embed_dim == 768:
            data = np.load(target_weights)
            self._proj_weights = data["weights"].astype(np.float32)
            self._proj_bias = data["bias"].astype(np.float32)
            self.is_pretrained = True
        else:
            rng = np.random.default_rng(seed)
            fan_in = in_channels * patch_size * patch_size
            std = 1.0 / np.sqrt(fan_in)
            kernel_shape = (embed_dim, in_channels, patch_size, patch_size)
            self._proj_weights = rng.normal(0.0, std, kernel_shape).astype(np.float32)
            self._proj_bias = np.zeros((embed_dim,), dtype=np.float32)

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    def _ensure_full_encoder(self) -> Any:
        if self._full_model is not None:
            return self._full_model
        import importlib
        import sys

        import torch
        import yaml  # type: ignore[import-untyped]

        ckpt_file = self._checkpoint_dir / "Prithvi_EO_V1_100M.pt"
        cfg_file = self._checkpoint_dir / "config.yaml"
        mae_file = self._checkpoint_dir / "prithvi_mae.py"
        if not (ckpt_file.is_file() and cfg_file.is_file() and mae_file.is_file()):
            raise FileNotFoundError(
                f"Full Prithvi checkpoint missing in {self._checkpoint_dir}. "
                "Run `uv run python scripts/download_models.py` first."
            )
        dir_str = str(self._checkpoint_dir.resolve())
        if dir_str not in sys.path:
            sys.path.insert(0, dir_str)
        mae_mod = importlib.import_module("prithvi_mae")
        cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        model = mae_mod.PrithviMAE(**cfg["model_args"])
        sd = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=False)
        model.eval()
        self._full_model = model
        self.is_pretrained = True
        return model

    def _forward_full_encoder(self, clean_data: np.ndarray, ny: int, nx: int) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        model = self._ensure_full_encoder()
        with torch.no_grad():
            frame = torch.from_numpy(clean_data).unsqueeze(0).unsqueeze(2).repeat(1, 1, 3, 1, 1)
            feats = model.forward_features(frame)[-1]
            tokens = feats[:, 1:, :].reshape(1, 3, 14, 14, self._embed_dim).mean(dim=1)
            if (ny, nx) != (14, 14):
                spatial = tokens.permute(0, 3, 1, 2)
                spatial = F.adaptive_avg_pool2d(spatial, (ny, nx))
                tokens = spatial.permute(0, 2, 3, 1)
            return np.asarray(tokens.squeeze(0).numpy(), dtype=np.float32)

    def embed_chip(
        self,
        chip: SatelliteChip,
        image_data: np.ndarray | None = None,
        cloud_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        ny = chip.height_px // chip.patch_size_px
        nx = chip.width_px // chip.patch_size_px

        if image_data is None:
            rng = np.random.default_rng(self.seed + hash(chip.parent_cell) % 100000)
            img_shape = (self.in_channels, chip.height_px, chip.width_px)
            image_data = rng.uniform(0.0, 1.0, img_shape).astype(np.float32)

        if image_data.ndim == 4 and image_data.shape[0] == 1:
            image_data = image_data[0]

        if image_data.shape[0] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input bands, got {image_data.shape[0]}")

        img_f32 = image_data.astype(np.float32)
        p = self.patch_size
        if self.use_full_encoder and self.in_channels == 6 and self._embed_dim == 768:
            clean_data = np.nan_to_num(img_f32, nan=0.0)
            nan_mask = np.isnan(img_f32)
            if cloud_mask is not None:
                for r in range(ny):
                    for c in range(nx):
                        if cloud_mask[r, c] == 1:
                            clean_data[:, r * p : (r + 1) * p, c * p : (c + 1) * p] = 0.0
            out = self._forward_full_encoder(clean_data, ny, nx)
            # Propagate NaN blindness on patches where optical inputs were NaN or cloud-masked
            for r in range(ny):
                for c in range(nx):
                    patch_nan = nan_mask[:, r * p : (r + 1) * p, c * p : (c + 1) * p].any()
                    if patch_nan or (cloud_mask is not None and cloud_mask[r, c] == 1):
                        out[r, c] = np.nan
            return out

        out = np.zeros((ny, nx, self._embed_dim), dtype=np.float32)
        for r in range(ny):
            r_start = r * p
            r_end = r_start + p
            for c in range(nx):
                c_start = c * p
                c_end = c_start + p
                if cloud_mask is not None and cloud_mask[r, c] == 1:
                    out[r, c] = np.nan
                else:
                    patch = img_f32[:, r_start:r_end, c_start:c_end]
                    projected = (
                        np.sum(self._proj_weights * patch, axis=(1, 2, 3)) + self._proj_bias
                    )
                    out[r, c] = projected

        return out


class ClayEmbedder:
    """Made With Clay v1 geospatial foundation model embedder (SAR + Optical + DEM).

    Supports multimodal inputs:
    - Sentinel-1 SAR (2 channels: VV, VH) -> indices 0, 1
    - Sentinel-2 Optical (6 channels: B02, B03, B04, B8A, B11, B12) -> indices 2..7
    - Digital Elevation Model DEM (1 channel: elevation) -> index 8

    Uses pretrained DOFA dynamic patch weights by default for fast CPU inference,
    and the full 12-layer Clay v1 ViT Transformer when ``use_full_encoder=True``.
    """

    DEFAULT_CHECKPOINT_DIR = Path(".cache/models/clay-v1")
    WAVELENGTHS_9CH: tuple[float, ...] = (3.5, 4.0, 0.493, 0.560, 0.665, 0.865, 1.610, 2.190, 10.0)

    def __init__(
        self,
        embed_dim: int = 768,
        patch_size: int = 16,
        in_channels: int = 9,
        seed: int = 42,
        weights_path: Path | str | None = None,
        use_full_encoder: bool = False,
        model_cache_dir: Path | str | None = None,
    ) -> None:
        self._embed_dim = embed_dim
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.seed = seed
        self.use_full_encoder = use_full_encoder
        self._checkpoint_dir = (
            Path(model_cache_dir) if model_cache_dir else self.DEFAULT_CHECKPOINT_DIR
        )
        self._full_encoder: Any = None
        self.is_pretrained = False

        target_weights = Path(weights_path) if weights_path else DEFAULT_CLAY_WEIGHTS
        if target_weights.is_file() and in_channels == 9 and patch_size == 16 and embed_dim == 768:
            data = np.load(target_weights)
            self._proj_weights = data["weights"].astype(np.float32)
            self._proj_bias = data["bias"].astype(np.float32)
            self.is_pretrained = True
        else:
            rng = np.random.default_rng(seed)
            fan_in = in_channels * patch_size * patch_size
            std = 1.0 / np.sqrt(fan_in)
            kernel_shape = (embed_dim, in_channels, patch_size, patch_size)
            self._proj_weights = rng.normal(0.0, std, kernel_shape).astype(np.float32)
            self._proj_bias = np.zeros((embed_dim,), dtype=np.float32)

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    def _ensure_full_encoder(self) -> Any:
        if self._full_encoder is not None:
            return self._full_encoder
        import importlib
        import io
        import sys
        import types
        import zipfile

        import torch

        pt2_file = self._checkpoint_dir / "clay-v1-encoder-cpu.pt2"
        mod_file = self._checkpoint_dir / "model.py"
        if not (pt2_file.is_file() and mod_file.is_file()):
            raise FileNotFoundError(
                f"Full Clay v1 checkpoint missing in {self._checkpoint_dir}. "
                "Run `uv run python scripts/download_models.py` first."
            )
        pkg = types.ModuleType("claymodel")
        pkg.__path__ = [str(self._checkpoint_dir.resolve())]
        sys.modules["claymodel"] = pkg
        clay_mod = importlib.import_module("claymodel.model")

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
        with zipfile.ZipFile(pt2_file) as zf, zf.open("serialized_state_dict.pt") as fh:
            raw_sd = torch.load(io.BytesIO(fh.read()), map_location="cpu", weights_only=True)
        stripped = {k.removeprefix("clay_encoder."): v for k, v in raw_sd.items()}
        enc.load_state_dict(stripped, strict=True)
        enc.eval()
        self._full_encoder = enc
        self.is_pretrained = True
        return enc

    def _forward_full_encoder(
        self,
        clean_data: np.ndarray,
        ny: int,
        nx: int,
        gsd_m: float = 35.7,
    ) -> np.ndarray:
        import math

        import torch
        import torch.nn.functional as F

        enc = self._ensure_full_encoder()
        with torch.no_grad():
            cube = torch.from_numpy(clean_data).unsqueeze(0)
            waves = torch.tensor(self.WAVELENGTHS_9CH, dtype=torch.float32)
            feats, _, _, _ = enc(
                {
                    "pixels": cube,
                    "time": torch.zeros((1, 4), dtype=torch.float32),
                    "latlon": torch.zeros((1, 4), dtype=torch.float32),
                    "gsd": torch.tensor(gsd_m, dtype=torch.float32),
                    "waves": waves,
                }
            )
            tokens_raw = feats[:, 1:, :]
            grid_hw = round(math.sqrt(tokens_raw.shape[1]))
            spatial = tokens_raw.reshape(1, grid_hw, grid_hw, self._embed_dim).permute(0, 3, 1, 2)
            if (grid_hw, grid_hw) != (ny, nx):
                spatial = F.adaptive_avg_pool2d(spatial, (ny, nx))
            return np.asarray(spatial.squeeze(0).permute(1, 2, 0).numpy(), dtype=np.float32)

    def embed_chip(
        self,
        chip: SatelliteChip,
        image_data: np.ndarray | None = None,
        cloud_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        ny = chip.height_px // chip.patch_size_px
        nx = chip.width_px // chip.patch_size_px

        if image_data is None:
            rng = np.random.default_rng(self.seed + hash(chip.parent_cell) % 100000)
            img_shape = (self.in_channels, chip.height_px, chip.width_px)
            image_data = rng.uniform(0.1, 0.9, img_shape).astype(np.float32)

        if image_data.ndim == 4 and image_data.shape[0] == 1:
            image_data = image_data[0]

        if image_data.shape[0] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input bands, got {image_data.shape[0]}")

        clean_data = image_data.astype(np.float32).copy()

        optical_nan = np.isnan(clean_data[2:8])
        if optical_nan.any():
            clean_data[2:8][optical_nan] = 0.0

        other_nan = np.isnan(clean_data)
        if other_nan.any():
            clean_data[other_nan] = 0.0

        p = self.patch_size
        if cloud_mask is not None:
            for r in range(ny):
                for c in range(nx):
                    if cloud_mask[r, c] == 1:
                        clean_data[2:8, r * p : (r + 1) * p, c * p : (c + 1) * p] = 0.0

        if self.use_full_encoder and self.in_channels == 9 and self._embed_dim == 768:
            gsd_m = round(8000.0 / max(1, chip.width_px), 2)
            return self._forward_full_encoder(clean_data, ny, nx, gsd_m=gsd_m)

        out = np.zeros((ny, nx, self._embed_dim), dtype=np.float32)

        for r in range(ny):
            r_start = r * p
            r_end = r_start + p
            for c in range(nx):
                c_start = c * p
                c_end = c_start + p
                patch = clean_data[:, r_start:r_end, c_start:c_end]
                projected = np.sum(self._proj_weights * patch, axis=(1, 2, 3)) + self._proj_bias
                out[r, c] = projected

        return out


def get_embedder(embedder_type: str | None = None, **kwargs: Any) -> Embedder:
    """Return configured Embedder instance ('clay', 'prithvi', or 'fake').

    Defaults to env var DISASTER_INTEL_EMBEDDER, or 'clay'.
    """
    selected = (
        (embedder_type or os.environ.get("DISASTER_INTEL_EMBEDDER") or "clay").strip().lower()
    )
    if selected == "clay":
        return ClayEmbedder(**kwargs)
    if selected == "prithvi":
        return PrithviEmbedder(**kwargs)
    if selected == "fake":
        return FakeEmbedder(**kwargs)
    raise ValueError(
        f"Unknown embedder type: '{embedder_type}'. Supported: 'clay', 'prithvi', 'fake'"
    )
