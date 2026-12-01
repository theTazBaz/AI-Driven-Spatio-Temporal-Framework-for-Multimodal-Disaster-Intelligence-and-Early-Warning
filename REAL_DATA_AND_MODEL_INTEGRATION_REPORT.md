# Technical Documentation: Real-Data, Satellite, Geology & Foundation-Weight Upgrades

**Repository:** `AI-Driven-Spatio-Temporal-Framework-for-Multimodal-Disaster-Intelligence-and-Early-Warning`  
**Date Completed:** 2026-12-01  
**Scope:** End-to-end replacement of coordinate mismatches, geological heuristics, incomplete satellite ingestors, and stand-in foundation-model weights with operational implementations grounded in real Earth-observation and geological datasets.

---

## 1. Summary of Completed Workspaces & Architecture Changes

| Area | Previous State / Gap | New Operational Implementation | Primary Files |
| :--- | :--- | :--- | :--- |
| **Shirur Coordinates & Weather** | Erroneous coords (`14.2818°N, 74.6186°E` / `14.98°N, 74.30°E`, cell `8760ad305ffffff`) & stale weather payload (`14.87–15.01°N`) | Grounded NH-66 Ch. 148.000 coords (**`14.6036°N, 74.3712°E`**, cell **`8760ad372ffffff`**, 7 positive ring-1 cells) + real ERA5-Land telemetry on 5 `0.1°` NWP nodes (`633.3–736.5 mm` precip) | [catalog.py](src/disaster_intel/ground_truth/catalog.py), [shirur_2024_payload.json](data/historical/shirur_2024_payload.json), [labels_shirur_2024.json](data/ground_truth/labels_shirur_2024.json), [shirur_2024.json](data/historical/replays/shirur_2024.json) |
| **GSI Susceptibility & Lithology** | Synthetic 3-band longitude rule (`lon < 74.95`, `74.95..75.20`, `> 75.20`) | Fused official **GSI NGDR 1:50k Lithology** (`16,577` polygons, `61` rock units), **GSI Landslide Inventory** (`1,230` direct hits), and **IITD 100m ILSM** across all **5,930** H3 cells | [gsi_builder.py](src/disaster_intel/state/gsi_builder.py), [static_layers.py](src/disaster_intel/state/static_layers.py), [gsi_westghats_res7.json.gz](src/disaster_intel/state/data/gsi_westghats_res7.json.gz), `.cache/static_layers_res7.json` |
| **Sentinel-1 SAR Integration** | `process_geotiff` lacked speckle filtering, adaptive thresholding, UTM transform, and open COG streaming | Added **HTTP-Range COG window reader**, NumPy **Lee speckle filter**, **Otsu thresholding**, linear $\gamma^0$ dB conversion, UTM-to-WGS84 transform, MPC STAC + SAS ingest; ingested real Shirur scene | [cog_reader.py](src/disaster_intel/adapters/cog_reader.py), [sentinel1.py](src/disaster_intel/adapters/sentinel1.py), [sentinel1_shirur_2024.json](data/historical/sentinel1_shirur_2024.json) |
| **INSAT-3D / Geostationary IR** | JSON-only parser (`parse_payload`), `dt <= 60 min` cooling cap | Added **HDF5 / NetCDF4 / GeoTIFF ingestion** (`IMG_TIR1_TEMP` & `irwin_cdr` via `HDF5:` driver), bilinear H3 resampling, `240 min` gap support; ingested 6 real July 15–16 storm scans | [insat.py](src/disaster_intel/adapters/insat.py), [gridsat_ir_shirur_2024.json](data/historical/gridsat_ir_shirur_2024.json) |
| **Foundation Weights & 32-D PCA** | Random He-init `.npz` stand-ins + uncalibrated PCA | Extracted real pretrained **Prithvi-EO-1.0-100M** & **Clay v1 DOFA** kernels (`<7 MB` `.npz`), added **full 12-layer CPU ViT execution**, calibrated **32-D PCA** across 10 real multi-sensor Western Ghats chips (`93.19%` variance explained) | [download_models.py](scripts/download_models.py), [embedder.py](src/disaster_intel/imagery/embedder.py), [calibrate_pca.py](src/disaster_intel/imagery/calibrate_pca.py), `src/disaster_intel/imagery/weights/` |

---

## 2. Shirur Landslide Coordinates & Re-Picked NWP Weather Nodes

### Coordinate Alignment
- Updated epicentre to GSI Field Season 2024-25 & KSDMA NH-66 Chainage 148.000 coordinates: **`14.6036°N, 74.3712°E`**.
- Resolved H3 Res-7 cell: **`8760ad372ffffff`** (centroid `14.5958°N, 74.3775°E`; Copernicus GLO-90 elevation **`71.0 m`**, local slope **`1.0°`**, updated real GSI susceptibility **`0.671`**).
- Ring-1 positive cells (`7` total in [labels_shirur_2024.json](data/ground_truth/labels_shirur_2024.json)):
  `8760ad309ffffff`, `8760ad30dffffff`, `8760ad354ffffff`, `8760ad370ffffff`, `8760ad372ffffff`, `8760ad373ffffff`, `8760ad376ffffff`.
- Code references synchronized across:
  - [catalog.py](src/disaster_intel/ground_truth/catalog.py) (`load_shirur_2024`)
  - [replay_generator.py](src/disaster_intel/dashboard/replay_generator.py) (`EVENTS` `shirur_2024`)
  - [server.py](src/disaster_intel/dashboard/server.py) (`list_events`, `get_ground_truth` corridor polygon, `get_live_radar` `sample_nodes` & `monitored_cells`, plus MPC Sentinel-1 live ingest hook)
  - [backfill.py](src/disaster_intel/backfill.py) (`BENCHMARK_WINDOWS["shirur_landslide_2024"]`, `quiet_period_baseline`)
  - [evaluation.py](src/disaster_intel/evaluation.py) (`SHIRUR_CELL = "8760ad372ffffff"` + `DefaultImageryLookup` wired to `regional_cell_embeddings.json`)
  - [showcase_demo.py](scripts/showcase_demo.py), [query_live_db.py](scripts/query_live_db.py), [test_ground_truth.py](tests/test_ground_truth.py)

### Weather Node Telemetry (`2024-07-08` to `2024-07-20`, 312 hourly steps each)
Re-selected exact `0.1°` ERA5-Land NWP grid nodes covering Shirur's `k-ring(3)` (`36` cells) from Open-Meteo Archive API into [shirur_2024_payload.json](data/historical/shirur_2024_payload.json):
- Requested nodes: `(14.5, 74.3)`, `(14.5, 74.4)`, `(14.6, 74.3)`, `(14.6, 74.4)`, `(14.7, 74.4)`
- Resolved ERA5-Land cells: `(14.52°N, 74.39°E)` (`717.4 mm`), `(14.59°N, 74.37°E)` (`633.3 mm`), `(14.73°N, 74.43°E)` (`736.5 mm`).
- **Replay Verification:** Regenerated [shirur_2024.json](data/historical/replays/shirur_2024.json) (`40` frames, `70` cells, `217,152` fanned-out observations), confirming **`7 / 7` ground-truth positive cells** fall inside the replay window.

---

## 3. Real GSI Susceptibility & Lithology Implementation (`src/disaster_intel/state/gsi_builder.py`)

### Data Access & Open Scientific Sources
- Direct `bhusanket.gsi.gov.in` GeoServices (`Susceptibility/ImageServer`, `GSI_Landslide_India/FeatureServer`) returned **`499 Token Required`**; `bhukosh.gsi.gov.in` timed out. No portal auth bypass was attempted; strictly open, unauthenticated scientific datasets were integrated:
  1. **GSI NGDR 1:50,000 Lithology Polygons** (`NGDR_Lithology_50k.34be2296.parquet`): Streamed only the 5 spatially overlapping Parquet row groups (`0, 1, 2, 3, 7`) via `HttpRangeFile`, extracting **`16,577`** ISO/EWKB Polygon/MultiPolygon geometries (`61` distinct lithologies matched across `5,891 / 5,930` direct+vertex hits, `39` shoreline cells assigned `COASTAL_ALLUVIUM`).
  2. **Official GSI Landslide Inventory** (`GSI_Landslide_Inventory.geojson`, `30,842` national points): **`1,230`** official documented landslides intersect **`579`** study grid cells directly and **`2,104`** cells within `h3.grid_disk(c, 1)`.
  3. **IIT Delhi India Landslide Susceptibility Map** (Zenodo `6592301`, `ILSM class .tif` & `Probability.tif`, `0.01°` grid): Sampled **7 points per H3 cell** (center + 6 hex vertices).

### Aggregation Formulas
- **Susceptibility Index (`gsi_susceptibility_index` $\in [0.05, 1.0]$):**
  $$\text{base} = 0.55 \cdot p_{\text{mean}} + 0.25 \cdot p_{\text{max}} + 0.20 \cdot \text{ILSM}_{\text{score}}(\text{class}_{\text{mode}})$$
  with empirical GSI slide presence confirmation boost: `+0.10` if direct inventory count $> 0$ in the cell, else `+0.05` if `k=1` neighbor disk $> 0$, clipped to `[0.05, 1.0]`, where `ILSM_CLASS_SCORES = {0: 0.10, 1: 0.25, 2: 0.45, 3: 0.70, 4: 0.95}`.
- **Lithology Cohesion (`gsi_lithology_cohesion` $\in [0.10, 0.90]$):**  
  Maps official NGDR `lithologic` labels (`ALLUVIUM/SAND -> 0.10`, `LATERITE -> 0.20`, `ARGILLITE/GRAYWACKE/MYLONITE -> 0.25`, `GNEISS -> 0.30`, `PHYLLITE/SCHIST -> 0.40`, `CHARNOCKITE/QUARTZITE/IRON/GRANULITE/AMPHIBOLITE -> 0.70`, `GRANITE/BASALT/GABBRO/DOLERITE -> 0.90`).
- **Grid Summary (`5,930` cells saved in `src/disaster_intel/state/data/gsi_westghats_res7.json.gz`, `63.3 KB`):**
  - Susceptibility range: `min = 0.05`, `median = 0.6548`, `max = 1.0`.
  - `.cache/static_layers_res7.json` rebuilt preserving original Copernicus DEM GLO-90 elevations & slopes and updating `meta["geology"] = "GSI NGDR 1:50k Lithology + GSI Landslide Inventory + IITD ILSM"`.

---

## 4. Sentinel-1 SAR & Geostationary 11 µm IR (INSAT-3D / GridSat-B1)

### Shared Cloud-Optimized GeoTIFF Reader & SAR Filters (`src/disaster_intel/adapters/cog_reader.py`)
- **`HttpRangeFile`:** Seekable `io.RawIOBase` stream over `httpx` HTTP `Range` requests with `64 KB` block caching; avoids multi-gigabyte downloads and works reliably with TLS (`certifi`) on Windows where GDAL SChannel `vsicurl` failed.
- **`read_cog_window(url, bbox_wgs84, overview_level)`:** Parses GeoTIFF tags (`ProjectedCSTypeGeoKey`, `ModelPixelScale`, `ModelTiepoint`), transforms WGS84 ROI corners via `rasterio.warp.transform`, decodes strictly overlapping `512x512` COG tiles via `tifffile`, and stitches the cropped window in memory (**Zero Disk Retention**).
- **`lee_speckle_filter`:** $O(H \cdot W)$ integral-image box filter estimating multiplicative speckle noise variance $\sigma_v^2 = \text{median}(\text{var}/\mu^2) \in [0.01, 0.50]$ without SciPy runtime bloat.
- **`otsu_threshold`:** Histogram maximization of between-class variance over `[-40, 10] dB` with unimodal guardrail (`std < 1.0 dB -> default -18.0 dB`).

### Sentinel-1 Completion & Real Ingestion (`src/disaster_intel/adapters/sentinel1.py`)
- Added `power_to_db(power)` ($10\log_{10}(\gamma^0)$ for Planetary Computer RTC products vs $20\log_{10}(A)$ amplitude), `aggregate_pixels(..., is_power=..., water_threshold_db=..., filter_to_grid=...)`, UTM-to-WGS84 reprojection in `process_geotiff`, `query_mpc_stac`, and `fetch_and_ingest_mpc_scene`.
- **Real Ingested Scene:** `S1A_IW_GRDH_1SDV_20240823T005617_20240823T005642_055333_06BF4D_rtc` (`EPSG:32643`, overview level 1 `20 m`):
  - **Streamed:** `13,423,951` bytes (`16` tiles across `vh`+`vv`) out of `1,824,964,008` bytes (`0.7%` of full COG; `zero_disk_retention: true`).
  - **Metrics:** Adaptive Otsu threshold **`-17.321 dB`**, `450,216` valid Lee-filtered pixels aggregated into **`130` H3 cells** (`260` `RawReading`s saved to `data/historical/sentinel1_shirur_2024.json`).
  - **Shirur (`8760ad372ffffff`):** `sar_water_fraction = 0.10664`, `sar_vh_backscatter_db = -13.6194 dB`.

### INSAT-3D / Geostationary IR Completion & Real Ingestion (`src/disaster_intel/adapters/insat.py`)
- *Access disclosure:* Direct `mosdac.gov.in/opendata/` INSAT-3D downloads are gated behind Keycloak login, while `satmet.imd.gov.in` returned `401`. No auth bypass was attempted.
- **HDF5 / NetCDF4 Schema Discovery:** GDAL's `NETCDF:` driver misapplied CF attribute `valid_range = {140, 375}` against raw unscaled `int16` pixels in GridSat-B1 NetCDF4 files (masking `99.94%` of values). `process_hdf5_or_netcdf` reads raw arrays cleanly via GDAL **`HDF5:`** (`//irwin_cdr` or INSAT-3D `//IMG_TIR1_TEMP`) while inspecting `NETCDF:` metadata tags only for scale/offset/fill defaults (`0.01`, `200.0`, `-31999`).
- **Coarse-Grid Resampling:** When grid spacing exceeds `0.025°` (GridSat-B1 `0.07°` / INSAT `0.04°`), `_sample_grid_bilinear` interpolates cleanly at every active H3 cell center inside the target bbox. Configured `max_cooling_gap_min` (`60.0` default rapid-scan; `240.0` for 3-hourly scans).
- **Real Ingested Sequence:** Streamed 6 sequential scans (`2024-07-15 12:00` to `2024-07-16 03:00 UTC`, unlinked in `finally` per Zero Disk Retention) -> **`9,936` observations across `828` cells** saved in `data/historical/gridsat_ir_shirur_2024.json`:
  - `2024-07-15 15:00 UTC` (20:30 IST evening prior): Shirur `Tb = 212.81 K`, cooling `-2.585 K/15min` (region min `207.94 K`, `-5.264 K/15min`).
  - `2024-07-16 03:00 UTC` (08:30 IST collapse window): Shirur `Tb = 236.05 K`, cooling `-0.655 K/15min`.

---

## 5. Pretrained Foundation Weights & Regional 32-D PCA (`src/disaster_intel/imagery/`)

### Pretrained Checkpoints & Compact Extracted Kernels (`scripts/download_models.py`)
- Added optional PyTorch CPU + ML dependencies (`torch==2.15.0+cpu`, `timm==1.0.31`, `einops==0.8.2`, `scikit-learn==1.9.1`, `pyyaml`, `pyarrow`, `tifffile`, `imagecodecs`).
- Cached full upstream models in gitignored `.cache/models/`:
  - `ibm-nasa-geospatial/Prithvi-EO-1.0-100M`: `Prithvi_EO_V1_100M.pt` (`453,671,052 B`, loads cleanly with `missing=[], unexpected=[]`).
  - `made-with-clay/Clay-legacy`: `v1/compiled/clay-v1-encoder-cpu.pt2` (`370,177,966 B`); extracted internal `serialized_state_dict.pt` (all `145` float32 Clay v1 tensors loaded `strict=True` into official `claymodel.Encoder`).
- Extracted genuine compact projection kernels for fast offline NumPy inference:
  - **`prithvi_patch_embed.npz` (`4,386,381 B`):** Exact `encoder.patch_embed.proj.weight[:, :, 0, :, :]` (`(768, 6, 16, 16)`) + bias.
  - **`clay_v1_patch_embed.npz` (`6,635,936 B`):** Generated by Clay v1's pretrained **DOFA `WavesTransformer`** evaluated at `[3.5, 4.0, 0.493, 0.560, 0.665, 0.865, 1.610, 2.190, 10.0]` (`8x8` -> bilinear `16x16`), preserving optical-cloud invariance (`cosine_sim = 0.7552` full ViT / `0.8845` DOFA projection under NaN optical inputs) while `PrithviEmbedder` retains NaN blindness propagation when optical bands are missing.

### Full 12-Layer ViT Inference & Regional PCA Fit (`calibrate_pca.py`)
- Added `use_full_encoder=True` and `is_pretrained` flag to `PrithviEmbedder` and `ClayEmbedder` in [embedder.py](src/disaster_intel/imagery/embedder.py).
- Streamed **10 real 9-band chips** (`8 km x 8 km`, `224x224`) combining **Planetary Computer Sentinel-1 RTC** (`VV, VH`), **Element84 Sentinel-2 L2A** (`B02, B03, B04, B8A, B11, B12`, dry season `<15%` cloud), and **Copernicus DEM GLO-30** (`S3 COG`) normalized with Clay v1 statistics across coastal, ghat, and highland anchors (`Shirur_NH66`, `Madikeri_Highland`, `Kudremukh_Ridge`, `Agumbe_Ghat`, `Mangaluru_Coast`, `Karwar_Kali`, `Kumta_Plain`, `Udupi_Delta`, `JogFalls_Gorge`, `Yellapur_Plateau`).
- Extracted **`1,960` real `768-D` spatial tokens** via full 12-layer Clay v1 ViT (aux cross-check with Prithvi-EO-1.0-100M mean token norm `8.8321`), fitted `pca_clay_32d.npz` (**`93.19%` cumulative variance explained**, top 5: `68.41%, 10.78%, 4.02%, 1.50%, 1.15%`), and exported **190** pooled H3 Res-7 32-D vectors to `regional_cell_embeddings.json` (used by `DefaultImageryLookup` in `evaluation.py`).

---

## 6. Final Verification Results (Post-Final Edit)

- **`uv run mypy src`:** `Success: no issues found in 47 source files`
- **`uv run ruff check src tests scripts/download_models.py`:** `All checks passed!`
- **`uv run pytest -m unit -rs --tb=no`:** **`409 passed, 1 skipped`**, `66 deselected`, `11.26s` (single skip: pre-existing POSIX-only `time.tzset()` guard in `tests/test_cold_store_unit.py:324` on Windows)
- **`uv run pytest -m slow -v`:** **`2 passed, 474 deselected in 6.99s`** (full 12-layer Clay v1 and Prithvi-EO-1.0-100M CPU ViTs)
- **`uv run python -m disaster_intel.dashboard.replay_generator` & `disaster_intel.evaluation`:** Regenerated replays (`shirur_2024`: `7/7` positive overlap, `gsi_idx=0.671`, `elev=71.0 m`, `slope=1.0°`) and verified 86-dim Spec v3 benchmark targets & bit-exact rollback (`True`).

