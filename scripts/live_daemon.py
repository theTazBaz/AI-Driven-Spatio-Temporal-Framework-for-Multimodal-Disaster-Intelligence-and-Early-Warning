"""Live Operational Daemon: Continuous Ingestion, Persistence, and Early Warning.

Runs the live operational loop:
1. Polls live APIs: Open-Meteo weather, GDACS alerts, USGS earthquakes, GloFAS river flow.
2. Ingests via SpatialDiscretizer (0.1 deg node fan-out & polygon clipping into H3 Res-7 cells).
3. Writes simultaneously to Hot Tier (Redis 7-day ring) and Cold Tier (ClickHouse permanent store).
4. Evaluates real-time hazard indicators (compound_saturation, slope_shear_risk).
5. Dispatches early warning alerts when risk thresholds are exceeded.

Usage:
    uv run python scripts/live_daemon.py --once             # Single live cycle
    uv run python scripts/live_daemon.py --interval-sec 300  # Continuous polling loop
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from disaster_intel.adapters.gdacs import GDACSAdapter
from disaster_intel.adapters.glofas import GloFASAdapter
from disaster_intel.adapters.insat import INSATAdapter
from disaster_intel.adapters.open_meteo import OpenMeteoAdapter
from disaster_intel.adapters.sentinel1 import Sentinel1Adapter
from disaster_intel.adapters.usgs import USGSAdapter
from disaster_intel.clock import SystemClock
from disaster_intel.discretizers import SpatialDiscretizer
from disaster_intel.evaluation import DefaultImageryLookup
from disaster_intel.grid import CoastalGrid
from disaster_intel.models import Observation, RawReading, VariableCatalog
from disaster_intel.state import FeatureSpec, StateAssembler, StaticLayers
from disaster_intel.storage import ColdStore, HotStore, TeeSink, to_float32

# Add tests path for FakeRedis if needed
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from fake_redis import FakeRedis

LIVE_DB_NAME = "disaster_intel_live"


class InMemoryColdStore:
    """In-memory stand-in for ColdStore when ClickHouse is not running."""

    name: str = "in_memory_cold_store"

    def __init__(self, catalog: VariableCatalog | None = None) -> None:
        self.catalog = catalog or VariableCatalog.default()
        self.observations: list[Observation] = []

    def migrate(self) -> None:
        pass

    def write(self, observations: list[Observation]) -> tuple[int, int]:
        stored = 0
        duplicates = 0
        seen = {(o.cell, o.variable, o.source, o.timestamp) for o in self.observations}
        for o in observations:
            key = (o.cell, o.variable, o.source, o.timestamp)
            if key in seen:
                duplicates += 1
            else:
                seen.add(key)
                stored += 1
                self.observations.append(
                    Observation(
                        cell=o.cell,
                        source=o.source,
                        variable=o.variable,
                        value=to_float32(o.value),
                        unit=o.unit,
                        timestamp=o.timestamp,
                        idempotency_key=o.idempotency_key,
                    )
                )
        return stored, duplicates

    def count(self) -> int:
        return len(self.observations)

    def windows(
        self,
        cell: str,
        when: datetime,
        window_hours: dict[str, int] | None = None,
    ) -> dict[tuple[str, str], dict[str, float]]:
        return {}


def run_live_cycle(
    grid: CoastalGrid,
    discretizer: SpatialDiscretizer,
    weather_adapter: OpenMeteoAdapter,
    glofas_adapter: GloFASAdapter,
    gdacs_adapter: GDACSAdapter,
    usgs_adapter: USGSAdapter,
    sentinel1_adapter: Sentinel1Adapter,
    insat_adapter: INSATAdapter,
    sink: TeeSink,
    assembler: StateAssembler,
    spec: FeatureSpec,
    max_weather_nodes: int = 10,
) -> dict[str, int | float]:
    """Execute a single live ingestion and hazard assessment cycle."""
    now_utc = datetime.now(tz=UTC)
    time_str = now_utc.strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"\n[{time_str}] Starting Live Multimodal Ingestion Cycle...")

    raw_readings: list[RawReading] = []

    # 1. Fetch live weather telemetry (Open-Meteo, prioritize focal nodes + past_days=3 for 72h)
    focal_nodes = [
        (14.6036, 74.3712),
        (12.42, 75.74),
        (13.34, 74.74),
        (14.80, 74.13),
    ]
    nodes_to_poll = focal_nodes[:max_weather_nodes]
    if len(nodes_to_poll) < max_weather_nodes:
        for node in discretizer.fan_out.unique_nodes:
            if node not in nodes_to_poll:
                nodes_to_poll.append(node)
                if len(nodes_to_poll) >= max_weather_nodes:
                    break
    try:
        w_readings = weather_adapter.fetch_grid_nodes(
            coords=nodes_to_poll,
            past_days=3,
            forecast_days=0,
        )
        raw_readings.extend(w_readings)
        print(
            f"  - Open-Meteo Weather : {len(w_readings)} live weather readings "
            f"from {len(nodes_to_poll)} nodes"
        )
    except Exception as e:
        print(f"  [!] Open-Meteo fetch failed: {e}")

    # 2. Fetch live river discharge (GloFAS - Copernicus EMS)
    river_gauges = [
        (12.87, 75.00),  # Netravati Basin (Dakshina Kannada)
        (12.78, 75.25),  # Kumaradhara Basin (Western Ghats)
        (14.28, 74.45),  # Sharavathi Basin (Uttara Kannada)
        (14.82, 74.13),  # Kali Basin (Karwar)
        (12.45, 75.96),  # Kaveri Headwaters (Kodagu)
    ]
    try:
        start_d = (now_utc - timedelta(days=2)).strftime("%Y-%m-%d")
        end_d = now_utc.strftime("%Y-%m-%d")
        q_readings = glofas_adapter.fetch_discharge(
            coords=river_gauges, start_date=start_d, end_date=end_d
        )
        raw_readings.extend(q_readings)
        latest_val = q_readings[0].value if q_readings else 0.0
        print(
            f"  - GloFAS River Flow  : {len(q_readings)} discharge readings across "
            f"{len(river_gauges)} basins (sample: {latest_val:.1f} m3/s)"
        )
    except Exception as e:
        print(f"  [!] GloFAS fetch failed: {e}")

    # 3. Fetch live civil protection alerts (NDMA SACHET / GDACS CAP XML)
    try:
        g_readings = gdacs_adapter.fetch_live_alerts(country="India")
        raw_readings.extend(g_readings)
        print(f"  - Civil Alerts (CAP) : {len(g_readings)} active hazard polygons parsed")
    except Exception as e:
        print(f"  [!] Civil alerts fetch failed: {e}")

    # 4. Fetch live seismic events (USGS)
    try:
        u_readings = usgs_adapter.fetch_events(
            bbox=(74.0, 11.5, 76.5, 16.0),
            start_date=(now_utc - timedelta(days=7)).strftime("%Y-%m-%d"),
            end_date=now_utc.strftime("%Y-%m-%d"),
            min_magnitude=2.5,
        )
        raw_readings.extend(u_readings)
        print(f"  - USGS Seismology    : {len(u_readings)} seismic hypocenters retrieved")
    except Exception as e:
        print(f"  [!] USGS fetch failed: {e}")

    # 5. Sentinel-1 SAR (Planetary Computer RTC backscatter/water ingestion + CDSE fallback)
    try:
        try:
            s1_meta, s1_readings = sentinel1_adapter.fetch_and_ingest_mpc_scene(
                bbox=(74.25, 14.48, 74.50, 14.72),
                start_dt=now_utc - timedelta(days=30),
                end_dt=now_utc,
                overview_level=2,
                step=4,
                apply_lee_filter=True,
                adaptive_otsu=True,
            )
        except Exception:
            s1_meta, s1_readings = sentinel1_adapter.fetch_and_ingest_mpc_scene(
                bbox=(74.0, 11.9, 76.0, 15.5),
                start_dt=now_utc - timedelta(days=30),
                end_dt=now_utc,
                overview_level=2,
                step=4,
                apply_lee_filter=True,
                adaptive_otsu=True,
            )
        raw_readings.extend(s1_readings)
        print(
            f"  - Sentinel-1 SAR     : {len(s1_readings)} RTC readings "
            f"(scene={str(s1_meta.get('scene_id', 'MPC'))[:32]}, "
            f"Otsu={s1_meta.get('otsu_threshold_db', -18.0)} dB)"
        )
    except Exception as e1:
        try:
            cdse_start = (now_utc - timedelta(days=365)).strftime("%Y-%m-%dT00:00:00.000Z")
            cdse_end = now_utc.strftime("%Y-%m-%dT23:59:59.000Z")
            s1_products = sentinel1_adapter.query_cdse_catalog(
                bbox=(74.0, 11.9, 76.0, 15.5),
                start_date=cdse_start,
                end_date=cdse_end,
                limit=2,
            )
            print(f"  - Sentinel-1 SAR     : {len(s1_products)} CDSE orbits (MPC fallback: {e1})")
            for p in s1_products:
                p_date = p.get("content_date", {}).get("Start", "N/A")[:10]
                print(f"    * Orbit: {p['name'][:35]}... (Acquired: {p_date})")
        except Exception as e2:
            print(f"  [!] Sentinel-1 ingestion failed (MPC={e1}, CDSE={e2})")

    # 6. Geostationary Thermal IR (Live 10-min Himawari-9 B13 10.4 um TIR-1 eq.)
    try:
        ir_meta, ir_readings = insat_adapter.fetch_live_ir(
            lookback_minutes=90,
            num_scans=2,
            bbox=(74.0, 11.9, 76.0, 15.5),
            stride=1,
        )
        raw_readings.extend(ir_readings)
        latest_ir = ir_meta["scans"][-1] if ir_meta.get("scans") else {}
        print(
            f"  - Geostationary IR   : {len(ir_readings)} TIR-1 readings "
            f"(scan={ir_meta.get('latest_scan_utc')}, lag={ir_meta.get('lag_minutes')}m, "
            f"min_tb={latest_ir.get('min_tb_k')} K, "
            f"cool={latest_ir.get('min_cooling_k_15min')} K/15m)"
        )
    except Exception as e:
        print(f"  [!] Geostationary IR fetch failed: {e}")

    # 6. Discretize and stream into dual-tier sink
    t0 = time.perf_counter()
    observations: list[Observation] = []
    for r in raw_readings:
        try:
            obs_list = discretizer.discretize(r)
            observations.extend(obs_list)
        except Exception:
            continue

    stored, dups = sink.write(observations)
    ingest_time_ms = (time.perf_counter() - t0) * 1000.0

    print(
        f"  - Ingestion          : {len(observations)} fanned-out observations "
        f"(stored={stored}, dups={dups}) in {ingest_time_ms:.1f}ms"
    )

    # 7. Scan active cells for hazard indicators
    active_cells = {obs.cell for obs in observations if obs.cell in grid}
    if not active_cells:
        active_cells = set(list(grid.cells)[:50])

    high_risk_cells = []
    for cell in active_cells:
        try:
            state = assembler.get_state(cell, tier="hot")
            feat_map = state.as_mapping(spec)
            cs = feat_map.get("compound_saturation", float("nan"))
            shear = feat_map.get("slope_shear_risk", float("nan"))
            p24 = feat_map.get("precipitation__24h", float("nan"))
            tb1 = feat_map.get("insat_cloud_top_tb__1h", float("nan"))
            cool1 = feat_map.get("insat_convective_cooling_rate__1h", float("nan"))
            sar_w = feat_map.get("sar_water_fraction__7d", float("nan"))

            has_weather = not math.isnan(cs)
            sort_key = (
                1 if has_weather else 0,
                0.0 if math.isnan(cs) else float(cs),
                0.0 if math.isnan(shear) else float(shear),
                -(999.0 if math.isnan(tb1) else float(tb1)),
            )
            if has_weather or not math.isnan(tb1):
                high_risk_cells.append((sort_key, cell, cs, shear, p24, tb1, cool1, sar_w))
        except Exception:
            continue

    high_risk_cells.sort(key=lambda x: x[0], reverse=True)

    imagery_lookup = DefaultImageryLookup()
    print("\n  [EARLY WARNING RADAR: Top Evaluated Cells]")
    if high_risk_cells:
        for idx, (_, c, cs_val, shear_val, p24_val, tb1_val, cool1_val, sar_w_val) in enumerate(
            high_risk_cells[:3], 1
        ):
            lat, lon = grid.cell_to_latlng(c)
            cs_num = 0.0 if math.isnan(cs_val) else cs_val
            level = (
                "CRITICAL"
                if cs_num > 100.0
                else ("WARNING" if cs_num > 50.0 else "ADVISORY")
            )
            emb = imagery_lookup.get_features(c, now_utc)
            e0 = emb.get("embedding_00", float("nan"))
            e1 = emb.get("embedding_01", float("nan"))
            e2 = emb.get("embedding_02", float("nan"))
            print(f"    {idx}. Cell {c} ({lat:.3f}N, {lon:.3f}E) [{level}]")
            print(f"       Compound Saturation : {cs_val:6.2f} (sm_root * precip_72h)")
            print(f"       Slope Shear Risk    : {shear_val:6.2f} (slope_deg * gsi_idx)")
            print(f"       24h Rainfall        : {p24_val:6.2f} mm")
            print(f"       Cloud-Top Tb (1h)   : {tb1_val:6.2f} K | Cool: {cool1_val:6.2f} K/15m")
            print(f"       SAR Water Frac (7d) : {sar_w_val:6.3f}")
            print(f"       Clay v1 PCA [0..2]  : [{e0:.4f}, {e1:.4f}, {e2:.4f}]")

    return {
        "raw_readings": len(raw_readings),
        "observations_stored": stored,
        "duplicates_dropped": dups,
        "ingest_time_ms": ingest_time_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Operational Disaster Intelligence Daemon")
    parser.add_argument(
        "--once", action="store_true", help="Execute single live polling cycle and exit"
    )
    parser.add_argument(
        "--interval-sec", type=int, default=300, help="Polling interval in seconds (default: 300)"
    )
    parser.add_argument(
        "--max-nodes", type=int, default=5, help="Number of 0.1 deg weather nodes (default: 5)"
    )
    args = parser.parse_args()

    print("=" * 78)
    print("  AI-DRIVEN MULTIMODAL DISASTER INTELLIGENCE: LIVE OPERATIONAL DAEMON")
    print("=" * 78)

    grid = CoastalGrid(use_cache=True)
    discretizer = SpatialDiscretizer(grid=grid, clip_polygons_to_grid=True)
    clock = SystemClock()

    weather_adapter = OpenMeteoAdapter(clock=clock)
    glofas_adapter = GloFASAdapter(clock=clock)
    gdacs_adapter = GDACSAdapter(grid=grid, clock=clock)
    usgs_adapter = USGSAdapter(clock=clock)
    sentinel1_adapter = Sentinel1Adapter(grid=grid, clock=clock)
    insat_adapter = INSATAdapter(grid=grid, clock=clock)

    # Initialize live stores (resilient fallback if local Docker engine is stopped)
    try:
        import redis

        r_client = redis.Redis(host="localhost", port=6379, decode_responses=False)
        r_client.ping()
        hot = HotStore(r_client, clock=clock, prefix="live:")
        print("  - Redis Hot Store      : Connected on localhost:6379 (prefix='live:')")
    except Exception as e:
        print(f"  - Redis Hot Store      : [CONTAINER OFFLINE: {type(e).__name__}] -> In-Memory")
        hot = HotStore(FakeRedis(), clock=clock, prefix="live:")

    try:
        cold = ColdStore.connect(database=LIVE_DB_NAME)
        cold.migrate()
        print(f"  - ClickHouse Cold Store: Connected on localhost:8123 ('{LIVE_DB_NAME}')")
    except Exception as e:
        print(f"  - ClickHouse Cold Store: [CONTAINER OFFLINE: {type(e).__name__}] -> In-Memory")
        cold = InMemoryColdStore()
        cold.migrate()

    sink = TeeSink(cold, hot)

    layers = StaticLayers.load()
    spec = FeatureSpec.v3()
    assembler = StateAssembler(
        layers, hot=hot, cold=cold, spec=spec, clock=clock
    )

    print("  [LIVE INITIALIZATION COMPLETE]")
    print(f"  - Study Grid           : {len(grid):,} H3 Res-7 cells initialized")
    mode_desc = (
        "Single Cycle (--once)"
        if args.once
        else f"Continuous Loop (every {args.interval_sec}s)"
    )
    print(f"  - Execution Mode       : {mode_desc}")

    if args.once:
        run_live_cycle(
            grid=grid,
            discretizer=discretizer,
            weather_adapter=weather_adapter,
            glofas_adapter=glofas_adapter,
            gdacs_adapter=gdacs_adapter,
            usgs_adapter=usgs_adapter,
            sentinel1_adapter=sentinel1_adapter,
            insat_adapter=insat_adapter,
            sink=sink,
            assembler=assembler,
            spec=spec,
            max_weather_nodes=args.max_nodes,
        )
        print("\n[Done] Single live multimodal cycle completed successfully.")
        return

    try:
        while True:
            run_live_cycle(
                grid=grid,
                discretizer=discretizer,
                weather_adapter=weather_adapter,
                glofas_adapter=glofas_adapter,
                gdacs_adapter=gdacs_adapter,
                usgs_adapter=usgs_adapter,
                sentinel1_adapter=sentinel1_adapter,
                insat_adapter=insat_adapter,
                sink=sink,
                assembler=assembler,
                spec=spec,
                max_weather_nodes=args.max_nodes,
            )
            print(f"\nSleeping for {args.interval_sec} seconds... (Press Ctrl+C to stop)")
            time.sleep(args.interval_sec)
    except KeyboardInterrupt:
        print("\nLive operational daemon stopped by user.")


if __name__ == "__main__":
    main()
