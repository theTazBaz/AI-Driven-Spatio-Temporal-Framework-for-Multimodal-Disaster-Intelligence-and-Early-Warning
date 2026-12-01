"""Tests for real pretrained Prithvi-EO-1.0-100M & Clay v1 weights and calibrated 32-D PCA."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from disaster_intel.imagery.chips import create_chip_for_parent
from disaster_intel.imagery.embedder import (
    DEFAULT_CLAY_WEIGHTS,
    DEFAULT_PRITHVI_WEIGHTS,
    ClayEmbedder,
    PrithviEmbedder,
)
from disaster_intel.imagery.pca import DEFAULT_PCA_WEIGHTS, PCAReducer

SAMPLE_PARENT = "8660ad377ffffff"  # Shirur NH-66 parent hexagon (Res-6)


@pytest.mark.unit
def test_extracted_pretrained_npz_weights_and_manifest() -> None:
    manifest_path = DEFAULT_CLAY_WEIGHTS.parent / "weights_manifest.json"
    assert DEFAULT_CLAY_WEIGHTS.is_file()
    assert DEFAULT_PRITHVI_WEIGHTS.is_file()
    assert manifest_path.is_file()

    # Keep committed weight artifacts well within GitHub blob limits (< 15 MB)
    assert DEFAULT_CLAY_WEIGHTS.stat().st_size < 15 * 1024 * 1024
    assert DEFAULT_PRITHVI_WEIGHTS.stat().st_size < 15 * 1024 * 1024

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "Prithvi-EO-1.0-100M" in manifest["prithvi"]["source"]
    assert "Clay-legacy" in manifest["clay_v1"]["source"]

    clay = ClayEmbedder()
    prithvi = PrithviEmbedder()
    assert clay.is_pretrained is True
    assert prithvi.is_pretrained is True


@pytest.mark.unit
def test_fallback_flag_when_custom_weights_absent(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.npz"
    clay_fallback = ClayEmbedder(weights_path=missing)
    prithvi_fallback = PrithviEmbedder(weights_path=missing)
    assert clay_fallback.is_pretrained is False
    assert prithvi_fallback.is_pretrained is False


@pytest.mark.unit
def test_calibrated_pca_orthogonality_and_projection() -> None:
    assert DEFAULT_PCA_WEIGHTS.is_file()
    data = np.load(DEFAULT_PCA_WEIGHTS)
    components = data["components"]
    assert components.shape == (32, 768)

    # Components must form an orthonormal basis: C @ C.T == I_32
    gram = components @ components.T
    assert np.allclose(gram, np.eye(32, dtype=np.float32), atol=1e-4)

    chip = create_chip_for_parent(SAMPLE_PARENT)
    clay = ClayEmbedder()
    emb_768 = clay.embed_chip(chip)
    reducer = PCAReducer()
    emb_32 = reducer.transform(emb_768)
    assert emb_32.shape == (14, 14, 32)
    assert emb_32.dtype == np.float16
    assert float(np.std(emb_32.astype(np.float32))) > 1e-4


@pytest.mark.slow
def test_full_clay_v1_and_prithvi_100m_transformers_end_to_end() -> None:
    if not (
        (ClayEmbedder.DEFAULT_CHECKPOINT_DIR / "clay-v1-encoder-cpu.pt2").is_file()
        and (PrithviEmbedder.DEFAULT_CHECKPOINT_DIR / "Prithvi_EO_V1_100M.pt").is_file()
    ):
        pytest.skip(
            "Full .cache/models/ checkpoints not downloaded; run scripts/download_models.py"
        )

    chip = create_chip_for_parent(SAMPLE_PARENT)
    rng = np.random.default_rng(555)
    clear_9 = rng.uniform(0.1, 0.9, (9, 224, 224)).astype(np.float32)
    cloudy_9 = clear_9.copy()
    cloudy_9[2:8] = np.nan

    clay_full = ClayEmbedder(use_full_encoder=True)
    emb_clear = clay_full.embed_chip(chip, clear_9)
    emb_cloudy = clay_full.embed_chip(chip, cloudy_9)
    assert emb_clear.shape == (14, 14, 768)
    assert emb_clear.dtype == np.float32
    assert clay_full.is_pretrained is True

    v1 = emb_clear.reshape(-1)
    v2 = emb_cloudy.reshape(-1)
    cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    assert cos > 0.50

    prithvi_full = PrithviEmbedder(use_full_encoder=True)
    emb_opt = prithvi_full.embed_chip(chip, clear_9[2:8])
    assert emb_opt.shape == (14, 14, 768)
    assert np.all(np.isfinite(emb_opt))
    assert prithvi_full.is_pretrained is True

