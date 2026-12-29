"""Carbon Emission Flow (CEF) live CO2 calculator + solar/ToD curve.

Uses the AC power-flow results in ``pandapower`` to trace carbon emitted at the
coal slack bus (820 gCO2/kWh) and the two solar parks (45 gCO2/kWh) through the
radial IEEE 33-bus feeder to each EV charging station. This yields a
time-varying Nodal Carbon Intensity (NCI, gCO2/kWh) per station.

For real-time India grid carbon intensity, the module tries (in order):
1. Electricity Maps ``IN-SO`` if ``ELECTRICITY_MAPS_API_KEY`` is configured.
2. The free public CSEP Electricity & Carbon Tracker (carbontracker.in / MERIT
   India NLDC/RLDC SCADA data, 5-minute resolution) with CEA v22 emission
   factors for the live generation mix.
3. The simulated IEEE 33-bus CEF model as an offline fallback.

Successful live readings are cached in memory for 10 minutes.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import requests

from grid_env import (
    COAL_EMISSION_FACTOR,
    SOLAR_EMISSION_FACTOR,
    STATIONS,
    GridEnv,
    get_indian_tariff_and_solar,
)

ELECTRICITY_MAPS_URL = "https://api.electricitymap.org/v3/carbon-intensity/latest"
LIVE_GRID_ZONE = "IN-SO"       # Electricity Maps zone: India Southern Grid (Tamil Nadu)
FREE_GRID_ZONE = "IN-GRID"     # CSEP national India grid (MERIT India / NLDC)
LIVE_CACHE_TTL_SECONDS = 600.0 # 10-minute cache for live API readings
GREEN_NCI_LIMIT = 250.0       # gCO2/kWh
YELLOW_NCI_LIMIT = 550.0      # gCO2/kWh
API_TIMEOUT_SECONDS = 3.0
CSEP_TIMEOUT_SECONDS = 5.0
CSEP_TRACKER_URL = "https://carbontracker.in/"
CSEP_API_URL = "https://32u36xakx6.execute-api.us-east-2.amazonaws.com/v4/get-merit-data"
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
    "Referer": CSEP_TRACKER_URL,
}
IST = timezone(timedelta(hours=5, minutes=30))
# CEA v22 weighted-average specific emission factors (gCO2/kWh).
CEA_V22_FACTORS = {
    "thermal_generation": 963.0,  # coal / thermal
    "coal_generation": 963.0,
    "gas_generation": 440.0,
    "hydro_generation": 20.0,
    "nuclear_generation": 20.0,
    "renewable_generation": 0.0,  # solar + wind
    "solar_generation": 0.0,
    "wind_generation": 0.0,
}
FLOW_EPSILON_MW = 1e-7
RUPEE = "\u20b9"

_LIVE_CACHE_LOCK = threading.Lock()
_LIVE_CACHE: Dict[str, Dict[str, Any]] = {}


def classify_status(nci_gco2_per_kwh: float) -> str:
    """Classify a station's carbon intensity as GREEN, YELLOW or RED."""
    if nci_gco2_per_kwh < GREEN_NCI_LIMIT:
        return "GREEN"
    if nci_gco2_per_kwh < YELLOW_NCI_LIMIT:
        return "YELLOW"
    return "RED"


def _collect_source_injections(net) -> tuple:
    """Return ``(gen_power, gen_carbon)`` per bus from ext_grid and sgen results."""
    gen_power: Dict[int, float] = defaultdict(float)
    gen_carbon: Dict[int, float] = defaultdict(float)

    for bus, p_mw in net.res_ext_grid["p_mw"].items():
        if p_mw > 0:
            gen_power[int(bus)] += float(p_mw)
            gen_carbon[int(bus)] += float(p_mw) * COAL_EMISSION_FACTOR

    for bus, p_mw in net.res_sgen["p_mw"].items():
        if p_mw > 0:
            gen_power[int(bus)] += float(p_mw)
            gen_carbon[int(bus)] += float(p_mw) * SOLAR_EMISSION_FACTOR

    return gen_power, gen_carbon


def _build_directed_flow_graph(net) -> nx.DiGraph:
    """Orient lines/transformers along average active power flow from AC results."""
    flow_graph = nx.DiGraph()
    for bus in net.bus.index:
        flow_graph.add_node(int(bus))

    for line_id, row in net.res_line.iterrows():
        line = net.line.loc[line_id]
        from_bus, to_bus = int(line["from_bus"]), int(line["to_bus"])
        # Average of sending- and receiving-end power keeps NCI bounded by the
        # source factors while accounting for small resistive losses.
        p_ab = 0.5 * (float(row["p_from_mw"]) - float(row["p_to_mw"]))
        if abs(p_ab) > FLOW_EPSILON_MW:
            u, v, p_mw = (from_bus, to_bus, p_ab) if p_ab > 0 else (to_bus, from_bus, -p_ab)
            flow_graph.add_edge(u, v, weight=p_mw)

    for trafo_id, row in net.res_trafo.iterrows():
        trafo = net.trafo.loc[trafo_id]
        hv_bus, lv_bus = int(trafo["hv_bus"]), int(trafo["lv_bus"])
        p_ab = 0.5 * (float(row["p_hv_mw"]) - float(row["p_lv_mw"]))
        if abs(p_ab) > FLOW_EPSILON_MW:
            u, v, p_mw = (hv_bus, lv_bus, p_ab) if p_ab > 0 else (lv_bus, hv_bus, -p_ab)
            flow_graph.add_edge(u, v, weight=p_mw)

    return flow_graph


def calculate_all_bus_carbon_intensity(net, hour: Optional[int] = None) -> Dict[int, float]:
    """Compute Nodal Carbon Intensity (gCO2/kWh) for every bus via CEF tracing.

    For each bus, carbon intensity is the carbon carried by incoming branch
    flows plus locally injected generation, divided by total incoming power
    plus local generation (perfect-mixing assumption). On the radial feeder
    the directed flow graph is acyclic, so a single topological pass is exact;
    a damped fixed-point iteration handles any meshed fallback.
    """
    if not hasattr(net, "res_bus") or net.res_bus.empty or not net.converged:
        raise ValueError("Converged pandapower AC power-flow results are required.")

    gen_power, gen_carbon = _collect_source_injections(net)
    flow_graph = _build_directed_flow_graph(net)
    source_factor = _fallback_carbon_intensity(hour)
    nci: Dict[int, float] = {}

    if nx.is_directed_acyclic_graph(flow_graph):
        for bus in nx.topological_sort(flow_graph):
            inflow = sum(data["weight"] for _, _, data in flow_graph.in_edges(bus, data=True))
            total_power = inflow + gen_power.get(bus, 0.0)
            if total_power > FLOW_EPSILON_MW:
                carbon_in = sum(
                    nci.get(src, source_factor) * data["weight"]
                    for src, _, data in flow_graph.in_edges(bus, data=True)
                ) + gen_carbon.get(bus, 0.0)
                nci[bus] = carbon_in / total_power
            else:
                nci[bus] = source_factor
    else:
        for bus in flow_graph.nodes:
            nci[bus] = source_factor
        for _ in range(100):
            updated: Dict[int, float] = {}
            max_delta = 0.0
            for bus in flow_graph.nodes:
                inflow = sum(data["weight"] for _, _, data in flow_graph.in_edges(bus, data=True))
                total_power = inflow + gen_power.get(bus, 0.0)
                if total_power > FLOW_EPSILON_MW:
                    carbon_in = sum(
                        nci[src] * data["weight"]
                        for src, _, data in flow_graph.in_edges(bus, data=True)
                    ) + gen_carbon.get(bus, 0.0)
                    target = carbon_in / total_power
                else:
                    target = source_factor
                blended = 0.5 * nci[bus] + 0.5 * target
                updated[bus] = blended
                max_delta = max(max_delta, abs(blended - nci[bus]))
            nci = updated
            if max_delta < 1e-4:
                break

    return nci


def _fallback_carbon_intensity(hour: Optional[int]) -> float:
    """Estimate grid carbon intensity from the ToD solar curve if needed."""
    solar_factor = get_indian_tariff_and_solar(12 if hour is None else hour).solar_factor
    solar_share = min(0.8, 0.6 * solar_factor)
    return SOLAR_EMISSION_FACTOR * solar_share + COAL_EMISSION_FACTOR * (1.0 - solar_share)


def calculate_nodal_carbon_intensity(
    net,
    hour: Optional[int] = None,
    live_intensity: Optional[float] = None,
) -> Dict[str, float]:
    """Return NCI (gCO2/kWh) for each of the 5 EV charging stations.

    When ``live_intensity`` is supplied (gCO2/kWh from Electricity Maps or the
    free CSEP India tracker), the IEEE 33-bus CEF nodal intensities are scaled
    proportionally around the live national/zone intensity so every station
    reflects real-time grid conditions while preserving feeder-level variation.
    """
    bus_intensities = calculate_all_bus_carbon_intensity(net, hour)
    values = {
        station.name: float(bus_intensities.get(station.grid_bus, _fallback_carbon_intensity(hour)))
        for station in STATIONS
    }
    if live_intensity is not None and live_intensity > 0 and values:
        baseline_mean = sum(values.values()) / len(values)
        if baseline_mean > FLOW_EPSILON_MW:
            ratio = float(live_intensity) / baseline_mean
            values = {
                name: max(25.0, min(1000.0, value * ratio))
                for name, value in values.items()
            }
    return {name: round(value, 2) for name, value in values.items()}


def _parse_positive_float(value: Any) -> Optional[float]:
    """Return a finite positive measurement, or None for missing/invalid data."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if 0 < number < 3000 else None


def _csep_timestamp_to_iso(timestamp: Any) -> str:
    """Normalise a CSEP IST timestamp (e.g. '2026-12-29 07:10:00') to ISO-8601."""
    try:
        parsed = datetime.strptime(str(timestamp).strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST)
        return parsed.isoformat()
    except ValueError:
        return datetime.now(timezone.utc).isoformat()


def _csep_intensity_from_mix(tv: Dict[str, Any], idx: int) -> Optional[float]:
    """Compute gCO2/kWh from the live MW generation mix using CEA v22 factors."""
    weighted = 0.0
    total_mw = 0.0
    for source, factor in CEA_V22_FACTORS.items():
        series = tv.get(source)
        if isinstance(series, (list, tuple)) and idx < len(series):
            mw = _parse_positive_float(series[idx]) or 0.0
            weighted += mw * factor
            total_mw += mw
    return (weighted / total_mw) if total_mw > 0 else None


def _fetch_csep_live() -> Optional[Tuple[float, str]]:
    """Fetch free near-real-time India grid carbon intensity from CSEP.

    Uses the public JSON endpoint backing https://carbontracker.in/ (MERIT India
    / NLDC SCADA 5-minute generation data). Prefers the tracker's published
    ``g_co2_per_kwh`` series and falls back to computing it from the live
    Coal/Thermal, Gas, Hydro, Nuclear and Renewable MW mix with CEA v22 factors.
    """
    now_ist = datetime.now(IST)
    start_ist = (now_ist - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    params = {
        "start_time": start_ist.strftime("%Y-%m-%d %H:%M:%S"),
        "end_time": now_ist.strftime("%Y-%m-%d %H:%M:%S"),
    }

    for corrected in ("true", "false"):
        try:
            response = requests.get(
                CSEP_API_URL,
                params={**params, "corrected_values": corrected},
                headers=BROWSER_HEADERS,
                timeout=CSEP_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, str):
                payload = json.loads(payload)
            tv = (payload or {}).get("timeseries_values") or {}
            timestamps = tv.get("timestamps") or []
            g_series = tv.get("g_co2_per_kwh") or []
            if not timestamps:
                continue
            for idx in range(len(timestamps) - 1, -1, -1):
                value = _parse_positive_float(g_series[idx]) if idx < len(g_series) else None
                if value is None:
                    value = _csep_intensity_from_mix(tv, idx)
                if value is not None:
                    return round(value, 2), _csep_timestamp_to_iso(timestamps[idx])
        except (requests.RequestException, ValueError, KeyError, TypeError, IndexError):
            continue
    return None


def get_live_grid_status(
    zone: str = LIVE_GRID_ZONE,
    net=None,
    hour: Optional[int] = None,
) -> Dict[str, Any]:
    """Return live grid carbon intensity metadata for the dashboard.

    Checks ``ELECTRICITY_MAPS_API_KEY`` (or ``EMAPS_API_KEY``) first for the
    paid ``IN-SO`` feed; otherwise fetches free real-time India grid intensity
    from the CSEP Electricity & Carbon Tracker. Successful live readings are
    cached in memory for 10 minutes. If both live sources fail, cleanly falls
    back to the IEEE 33-bus + CEF simulation.

    Returns ``carbon_intensity``, ``carbon_source`` (``"LIVE_API"``,
    ``"LIVE_CSEP_INDIA"`` or ``"SIMULATED_CEF"``), ``live_grid_zone``, and
    ``live_carbon_updated_at``.
    """
    now = time.time()
    api_key = os.environ.get("ELECTRICITY_MAPS_API_KEY") or os.environ.get("EMAPS_API_KEY")
    cache_key = "IN-SO" if api_key else "CSEP_INDIA"
    with _LIVE_CACHE_LOCK:
        cached = _LIVE_CACHE.get(cache_key)
    if cached and (now - cached["fetched_at"]) < LIVE_CACHE_TTL_SECONDS:
        return {
            "carbon_intensity": cached["carbon_intensity"],
            "carbon_source": cached["source"],
            "live_grid_zone": cached["display_zone"],
            "live_carbon_updated_at": cached["updated_at"],
        }

    if api_key:
        try:
            response = requests.get(
                ELECTRICITY_MAPS_URL,
                params={"zone": zone},
                headers={"auth-token": api_key},
                timeout=API_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            data = response.json()
            intensity = _parse_positive_float(data.get("carbonIntensity"))
            if intensity is not None:
                live_intensity = round(intensity, 2)
                updated_at = str(data.get("datetime") or datetime.now(timezone.utc).isoformat())
                with _LIVE_CACHE_LOCK:
                    _LIVE_CACHE[cache_key] = {
                        "fetched_at": now,
                        "carbon_intensity": live_intensity,
                        "source": "LIVE_API",
                        "display_zone": zone,
                        "updated_at": updated_at,
                    }
                return {
                    "carbon_intensity": live_intensity,
                    "carbon_source": "LIVE_API",
                    "live_grid_zone": zone,
                    "live_carbon_updated_at": updated_at,
                }
        except (requests.RequestException, ValueError, KeyError, TypeError):
            # Paid feed unavailable -> try free CSEP India feed, then simulation.
            pass

    csep_reading = _fetch_csep_live()
    if csep_reading is not None:
        live_intensity, updated_at = csep_reading
        with _LIVE_CACHE_LOCK:
            _LIVE_CACHE[cache_key] = {
                "fetched_at": now,
                "carbon_intensity": live_intensity,
                "source": "LIVE_CSEP_INDIA",
                "display_zone": FREE_GRID_ZONE,
                "updated_at": updated_at,
            }
        return {
            "carbon_intensity": live_intensity,
            "carbon_source": "LIVE_CSEP_INDIA",
            "live_grid_zone": FREE_GRID_ZONE,
            "live_carbon_updated_at": updated_at,
        }

    if net is None or not hasattr(net, "res_bus") or net.res_bus.empty:
        env = GridEnv()
        env.step_simulation(12 if hour is None else hour)
        net = env.net
    station_nci = calculate_nodal_carbon_intensity(net, hour)
    simulated = round(sum(station_nci.values()) / len(station_nci), 2)
    return {
        "carbon_intensity": simulated,
        "carbon_source": "SIMULATED_CEF",
        "live_grid_zone": FREE_GRID_ZONE,
        "live_carbon_updated_at": None,
    }


def fetch_live_grid_intensity(
    zone: str = LIVE_GRID_ZONE,
    net=None,
    hour: Optional[int] = None,
) -> float:
    """Compatibility wrapper returning just the zone carbon intensity."""
    return get_live_grid_status(zone=zone, net=net, hour=hour)["carbon_intensity"]


def build_station_report(net, hour: int) -> List[Dict[str, object]]:
    """Assemble one report row per charging station for the dashboard / PDF."""
    tariff, _ = get_indian_tariff_and_solar(hour)
    station_nci = calculate_nodal_carbon_intensity(net, hour)
    rows: List[Dict[str, object]] = []

    for station in STATIONS:
        nci = station_nci[station.name]
        voltage = float(net.res_bus.at[station.grid_bus, "vm_pu"])
        rows.append({
            "Name": station.name,
            "Grid Bus": station.grid_bus,
            "Live NCI (gCO2/kWh)": nci,
            f"Tariff ({RUPEE}/kWh)": tariff,
            "Voltage (p.u.)": round(voltage, 3),
            "Status": classify_status(nci),
        })
    return rows


if __name__ == "__main__":
    # Ensure the rupee symbol prints cleanly on Windows consoles.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    for sample_hour in (8, 12, 20):
        env = GridEnv()
        env.step_simulation(sample_hour)
        zone_nci = fetch_live_grid_intensity(zone="IN-SO", net=env.net, hour=sample_hour)
        rows = build_station_report(env.net, sample_hour)

        print(f"\n=== {sample_hour:02d}:00 | ToD tariff: "
              f"{RUPEE}{get_indian_tariff_and_solar(sample_hour).tariff_inr_per_kwh:.0f}/kWh "
              f"| Zone IN-SO intensity: {zone_nci:.1f} gCO2/kWh ===")
        tariff_col = f"Tariff ({RUPEE}/kWh)"
        header = (f"{'Name':<28} {'Grid Bus':>8} {'Live NCI (gCO2/kWh)':>20} "
                  f"{tariff_col:>16} {'Voltage (p.u.)':>15} {'Status':>8}")
        print(header)
        print("-" * len(header))
        for row in rows:
            print(f"{row['Name']:<28} {row['Grid Bus']:>8} "
                  f"{row['Live NCI (gCO2/kWh)']:>20.2f} "
                  f"{row[f'Tariff ({RUPEE}/kWh)']:>16.2f} "
                  f"{row['Voltage (p.u.)']:>15.3f} "
                  f"{row['Status']:>8}")
