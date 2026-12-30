"""Flask backend & REST APIs for CarbonRoute-AI.

Serves the dual-view dashboard and exposes live grid/CEF state, AI vs. baseline
routing, and one-click PDF report export.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import requests
from flask import Flask, jsonify, render_template, request, send_file

import agent_ppo
import cef_carbon
import database
import grid_env
import pdf_report
from agent_ppo import build_node_features_from_signals, predict_best_action
from cef_carbon import calculate_nodal_carbon_intensity, classify_status
from grid_env import (
    ROAD_NODES,
    STATIONS,
    GridEnv,
    get_indian_tariff_and_solar,
    get_tod_period,
)

PROJECT_DIR = Path(__file__).resolve().parent
RUPEE = "\u20b9"
MINUTES_PER_QUEUED_EV = 6.0
BATTERY_KWH = 60.0
VEHICLE_RANGE_KM_PER_PERCENT = {"car": 3.0, "bike": 1.0, "auto": 1.2}
MINUTES_PER_KM = agent_ppo.MINUTES_PER_KM
TN_BBOX = (8.0, 76.2, 13.6, 80.4)  # south, west, north, east (Tamil Nadu)
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
TN_STATIONS_CACHE_TTL = 24 * 60 * 60  # 24 hours
TN_STATIONS_FALLBACK = PROJECT_DIR / "data" / "tn_ev_stations.json"

app = Flask(__name__, template_folder="templates", static_folder="static")
_LOCK = threading.Lock()
_TN_STATIONS_CACHE: Dict[str, Any] = {"fetched_at": 0.0, "source": "CACHED_TN_DATASET", "stations": []}

# ---------------------------------------------------------------------------
# In-memory simulation state
# ---------------------------------------------------------------------------

_state: Dict[str, Any] = {
    "hour": 12,
    "mode": "ai",
    "grid": None,
    "station_loads_kw": {station.name: 0.0 for station in STATIONS},
    "station_queues": {station.name: int(station.queue_count) for station in STATIONS},
    "nci": {},
    "tariff": 9.0,
    "solar_factor": 0.0,
    "bus_voltages": {},
    "overload_alerts": [],
    "transformer_loading_percent": 0.0,
    "grid_result": {},
    "curve_24h": [],
    "live_grid": {
        "carbon_intensity": 0.0,
        "carbon_source": "SIMULATED_CEF",
        "live_grid_zone": cef_carbon.FREE_GRID_ZONE,
        "live_carbon_updated_at": None,
    },
}


def _build_curve_24h() -> List[Dict[str, Any]]:
    """Hourly tariff and solar profile for Chart.js."""
    curve = []
    for h in range(24):
        tariff, solar = get_indian_tariff_and_solar(h)
        curve.append({
            "hour": h,
            "tariff_inr": tariff,
            "solar_factor": solar,
            "period": get_tod_period(h),
        })
    return curve


def _get_grid() -> GridEnv:
    if _state["grid"] is None:
        _state["grid"] = GridEnv()
    return _state["grid"]


def _sync_grid(hour: int) -> Dict[str, Any]:
    """Run AC power flow + CEF for ``hour`` with current loads and log a snapshot."""
    hour = int(hour) % 24
    with _LOCK:
        grid = _get_grid()
        result = grid.step_simulation(hour, _state["station_loads_kw"])
        live_grid = cef_carbon.get_live_grid_status(
            zone=cef_carbon.LIVE_GRID_ZONE, net=grid.net, hour=hour
        )
        live_intensity = (
            live_grid["carbon_intensity"]
            if live_grid["carbon_source"] in ("LIVE_API", "LIVE_CSEP_INDIA")
            else None
        )
        nci = calculate_nodal_carbon_intensity(
            grid.net, hour, live_intensity=live_intensity
        )

        _state["hour"] = hour
        _state["live_grid"] = live_grid
        _state["nci"] = nci
        _state["tariff"] = float(result["tariff_inr_per_kwh"])
        _state["solar_factor"] = float(result["solar_factor"])
        _state["bus_voltages"] = result["bus_voltages"]
        _state["overload_alerts"] = list(result["overload_alerts"])
        _state["transformer_loading_percent"] = float(result["transformer_loading_percent"])
        _state["grid_result"] = result
        if not _state["curve_24h"]:
            _state["curve_24h"] = _build_curve_24h()

        v2g_active_kw = sum(
            -kw for kw in _state["station_loads_kw"].values() if kw < 0
        )
        database.log_snapshot(
            hour=hour,
            mode=_state["mode"],
            avg_nci=sum(nci.values()) / max(1, len(nci)),
            tariff_inr=_state["tariff"],
            solar_factor=_state["solar_factor"],
            transformer_load_pct=_state["transformer_loading_percent"],
            overload_count=len(_state["overload_alerts"]),
            v2g_active_kw=v2g_active_kw,
        )
        return result


def _stations_payload() -> List[Dict[str, Any]]:
    """Return live station telemetry for Leaflet.js and Chart.js."""
    stations = []
    for idx, station in enumerate(STATIONS):
        nci = float(_state["nci"].get(station.name, 820.0))
        queue = int(_state["station_queues"].get(station.name, station.queue_count))
        vm = float(_state["bus_voltages"].get(station.grid_bus, 1.0))
        stations.append({
            "id": idx,
            "name": station.name,
            "road_node": station.road_node,
            "grid_bus": station.grid_bus,
            "lat": station.latitude,
            "lon": station.longitude,
            "nci": round(nci, 2),
            "status": classify_status(nci),
            "queue": queue,
            "wait_min": round(queue * MINUTES_PER_QUEUED_EV, 1),
            "voltage_pu": round(vm, 3),
            "capacity_kw": station.capacity_kw,
            "charge_kw": round(float(_state["station_loads_kw"].get(station.name, 0.0)), 2),
            "tariff_inr": _state["tariff"],
        })
    return stations


def _road_payload() -> Dict[str, List[Dict[str, Any]]]:
    """Return road nodes and weighted edges for the Leaflet map."""
    graph = _get_grid().road_graph
    nodes = [
        {"id": node, "name": info["name"], "lat": float(info["lat"]), "lon": float(info["lon"])}
        for node, info in ROAD_NODES.items()
    ]
    edges = [
        {
            "source": u,
            "target": v,
            "distance_km": float(data["distance_km"]),
            "traffic_factor": float(data["traffic_factor"]),
            "weight": float(data["weight"]),
        }
        for u, v, data in graph.edges(data=True)
    ]
    return {"road_nodes": nodes, "road_edges": edges}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _nearest_hub(lat: float, lon: float) -> Dict[str, Any]:
    best = min(
        STATIONS,
        key=lambda s: _haversine_km(lat, lon, float(s.latitude), float(s.longitude)),
    )
    return {
        "nearest_hub_id": best.name,
        "nearest_hub_name": best.name,
        "nearest_hub_bus": best.grid_bus,
        "nearest_hub_distance_km": round(_haversine_km(lat, lon, float(best.latitude), float(best.longitude)), 2),
    }


def _normalize_tn_station(raw: Dict[str, Any], idx: int) -> Optional[Dict[str, Any]]:
    try:
        lat = float(raw["lat"])
        lon = float(raw["lon"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (TN_BBOX[0] <= lat <= TN_BBOX[2] and TN_BBOX[1] <= lon <= TN_BBOX[3]):
        return None
    name = str(raw.get("name") or "Public EV Charger").strip() or "Public EV Charger"
    city = str(raw.get("city") or "Tamil Nadu").strip() or "Tamil Nadu"
    operator = str(raw.get("operator") or "Unknown Operator").strip() or "Unknown Operator"
    ctype = str(raw.get("type") or "EV Charging").strip() or "EV Charging"
    power = raw.get("power_kw")
    try:
        power = float(power) if power not in (None, "") else None
    except (TypeError, ValueError):
        power = None
    sid = str(raw.get("id") or f"tn-{idx}")
    row = {
        "id": sid,
        "name": name,
        "city": city,
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "operator": operator,
        "type": ctype,
        "power_kw": power,
    }
    row.update(_nearest_hub(lat, lon))
    return row


def _load_tn_fallback() -> List[Dict[str, Any]]:
    try:
        rows = json.loads(TN_STATIONS_FALLBACK.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rows = []
    out: List[Dict[str, Any]] = []
    seen = set()
    for i, raw in enumerate(rows, start=1):
        if not isinstance(raw, dict):
            continue
        row = _normalize_tn_station(raw, i)
        if not row:
            continue
        key = (round(row["lat"], 5), round(row["lon"], 5), row["name"].lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def _fetch_overpass_tn_stations() -> List[Dict[str, Any]]:
    south, west, north, east = TN_BBOX
    query = f"""
[out:json][timeout:10];
(
  node["amenity"="charging_station"]({south},{west},{north},{east});
  way["amenity"="charging_station"]({south},{west},{north},{east});
  relation["amenity"="charging_station"]({south},{west},{north},{east});
);
out center tags;
"""
    response = requests.post(
        OVERPASS_URL,
        data={"data": query},
        headers={"User-Agent": "CarbonRoute-AI/1.0 (educational EV routing demo)"},
        timeout=10,
    )
    response.raise_for_status()
    payload = response.json()
    elements = payload.get("elements") or []
    out: List[Dict[str, Any]] = []
    seen = set()
    for i, el in enumerate(elements, start=1):
        tags = el.get("tags") or {}
        lat = el.get("lat")
        lon = el.get("lon")
        center = el.get("center") or {}
        if lat is None or lon is None:
            lat, lon = center.get("lat"), center.get("lon")
        name = tags.get("name") or tags.get("name:en") or "Public EV Charger"
        city = tags.get("addr:city") or tags.get("addr:town") or tags.get("addr:district") or tags.get("addr:suburb") or "Tamil Nadu"
        operator = tags.get("operator") or tags.get("brand") or "Unknown Operator"
        ctype = tags.get("socket:type") or tags.get("socket:type2") or tags.get("amenity") or "EV Charging"
        power = tags.get("power") or tags.get("maxpower") or tags.get("socket:output")
        row = _normalize_tn_station(
            {
                "id": f"osm-{el.get('type', 'n')}-{el.get('id', i)}",
                "name": name,
                "city": city,
                "lat": lat,
                "lon": lon,
                "operator": operator,
                "type": ctype,
                "power_kw": power,
            },
            i,
        )
        if not row:
            continue
        key = (round(row["lat"], 5), round(row["lon"], 5), row["name"].lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def _get_tn_stations_payload() -> Dict[str, Any]:
    now = time.time()
    with _LOCK:
        cached = dict(_TN_STATIONS_CACHE)
    if cached["stations"] and (now - float(cached["fetched_at"])) < TN_STATIONS_CACHE_TTL:
        return {
            "count": len(cached["stations"]),
            "source": cached["source"],
            "cached": True,
            "stations": cached["stations"],
        }

    stations: List[Dict[str, Any]] = []
    source = "CACHED_TN_DATASET"
    try:
        live = _fetch_overpass_tn_stations()
        if live:
            stations = live
            source = "LIVE_OSM"
    except Exception:
        stations = []

    if not stations:
        stations = _load_tn_fallback()
        source = "CACHED_TN_DATASET"

    with _LOCK:
        _TN_STATIONS_CACHE["fetched_at"] = now
        _TN_STATIONS_CACHE["source"] = source
        _TN_STATIONS_CACHE["stations"] = stations

    return {"count": len(stations), "source": source, "cached": False, "stations": stations}


def _state_payload() -> Dict[str, Any]:
    """Assemble the full JSON state response."""
    payload: Dict[str, Any] = {
        "hour": _state["hour"],
        "period": get_tod_period(_state["hour"]),
        "mode": _state["mode"],
        "tariff_inr": _state["tariff"],
        "solar_factor": _state["solar_factor"],
        "transformer_loading_percent": round(_state["transformer_loading_percent"], 2),
        "overload_alerts": list(_state["overload_alerts"]),
        "avg_nci": round(sum(_state["nci"].values()) / max(1, len(_state["nci"])), 2),
        "carbon_source": _state["live_grid"]["carbon_source"],
        "live_grid_zone": _state["live_grid"]["live_grid_zone"],
        "live_carbon_updated_at": _state["live_grid"]["live_carbon_updated_at"],
        "live_carbon_intensity": _state["live_grid"]["carbon_intensity"],
        "stations": _stations_payload(),
        "curve_24h": _state["curve_24h"],
    }
    payload.update(_road_payload())
    return payload


def _comparison_metrics() -> Dict[str, Any]:
    """AI vs. baseline comparison from logged trips."""
    stats = database.get_summary_stats()
    return {
        "ai": {
            "trips": stats["ai_trips"],
            "total_co2_kg": stats["ai_co2_kg"],
            "total_cost_inr": stats["ai_cost_inr"],
            "avg_wait_min": stats["ai_avg_wait_min"],
        },
        "baseline": {
            "trips": stats["baseline_trips"],
            "total_co2_kg": stats["baseline_co2_kg"],
            "total_cost_inr": stats["baseline_cost_inr"],
            "avg_wait_min": stats["baseline_avg_wait_min"],
        },
        "savings": {
            "co2_saved_kg": stats["co2_saved_kg"],
            "co2_saved_pct": stats["co2_saved_pct"],
            "cost_saved_inr": stats["cost_saved_inr"],
            "cost_saved_pct": stats["cost_saved_pct"],
        },
        "overload_events": stats["overload_events"],
        "v2g_sessions": stats["v2g_sessions"],
    }


# ---------------------------------------------------------------------------
# Routing helpers
# ---------------------------------------------------------------------------

def _resolve_node(node: Any) -> Optional[str]:
    """Accept either a 0-based index into ROAD_NODES or a node id like 'R1'."""
    node_ids = list(ROAD_NODES)
    if isinstance(node, int):
        if 0 <= node < len(node_ids):
            return node_ids[node]
        return None
    text = str(node)
    return text if text in ROAD_NODES else None


_resolve_start_node = _resolve_node


def _nearest_station_idx(start_node: str) -> int:
    """Nearest station by current NetworkX weighted shortest-path distance."""
    graph = _get_grid().road_graph
    return min(
        range(len(STATIONS)),
        key=lambda j: nx.shortest_path_length(
            graph, start_node, STATIONS[j].road_node, weight="weight"
        ),
    )


def _route_metrics(
    start_node: str,
    station_idx: int,
    charge_mode: int,
    soc: float,
    driver_mode: str,
    is_emergency: bool,
) -> Dict[str, Any]:
    """Compute route coordinates, cost, CO2, wait time and charge rate for one option."""
    station = STATIONS[station_idx]
    graph = _get_grid().road_graph
    path_nodes = nx.shortest_path(graph, start_node, station.road_node, weight="weight")
    distance_km = sum(
        float(graph[u][v]["distance_km"]) for u, v in zip(path_nodes, path_nodes[1:])
    )
    weighted_km = nx.path_weight(graph, path_nodes, weight="weight")
    travel_min = weighted_km * MINUTES_PER_KM
    route_coords = [
        [float(ROAD_NODES[node]["lat"]), float(ROAD_NODES[node]["lon"])]
        for node in path_nodes
    ]

    queue = int(_state["station_queues"].get(station.name, station.queue_count))
    wait_min = 0.0 if is_emergency else queue * MINUTES_PER_QUEUED_EV

    charge_kw = {0: 0.0, 1: 7.0, 2: 22.0, 3: -7.0}[charge_mode]
    max_charge_kwh = (0.90 - soc) * BATTERY_KWH
    max_discharge_kwh = (soc - 0.10) * BATTERY_KWH
    energy_kwh = min(charge_kw, max(0.0, max_charge_kwh)) if charge_kw > 0 else (
        max(charge_kw, -max(0.0, max_discharge_kwh)) if charge_kw < 0 else 0.0
    )
    tariff = _state["tariff"]
    nci = float(_state["nci"].get(station.name, 820.0))
    cost_inr = max(0.0, energy_kwh) * tariff - max(0.0, -energy_kwh) * tariff * 0.80
    co2_kg = (
        max(0.0, energy_kwh) * nci - max(0.0, -energy_kwh) * 820.0 * 0.50
    ) / 1000.0
    rate_label = {
        0: "0 kW (Wait)",
        1: "+7 kW (Slow)",
        2: "+22 kW (Fast)",
        3: "-7 kW (V2G Discharge)",
    }[charge_mode]

    return {
        "station_idx": station_idx,
        "station_name": station.name,
        "grid_bus": station.grid_bus,
        "road_node": station.road_node,
        "lat": station.latitude,
        "lon": station.longitude,
        "nci": round(nci, 2),
        "status": classify_status(nci),
        "voltage_pu": round(float(_state["bus_voltages"].get(station.grid_bus, 1.0)), 3),
        "charge_mode": charge_mode,
        "charge_kw": charge_kw,
        "charge_rate_kw": rate_label,
        "energy_kwh": round(energy_kwh, 2),
        "route": route_coords,
        "path_nodes": path_nodes,
        "distance_km": round(distance_km, 3),
        "travel_min": round(travel_min, 2),
        "wait_min": round(wait_min, 2),
        "cost_inr": round(cost_inr, 2),
        "co2_kg": round(co2_kg, 3),
        "driver_mode": driver_mode,
        "is_emergency": bool(is_emergency),
    }


# ---------------------------------------------------------------------------
# REST API endpoints
# ---------------------------------------------------------------------------

@app.after_request
def add_cors_headers(response):
    """Allow Vercel frontends to call a hosted Hugging Face Spaces backend."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return response


@app.route("/")
def index():
    """Render the dual-view dashboard (Control Room | Driver View)."""
    return render_template("index.html")


@app.route("/api/state", methods=["GET"])
def api_state():
    """Return live grid, CEF, road and ToD curve state for the requested hour."""
    hour_param = request.args.get("hour")
    try:
        hour = int(hour_param) if hour_param is not None else _state["hour"]
    except ValueError:
        return jsonify({"error": "hour must be an integer between 0 and 23"}), 400
    if not 0 <= hour <= 23:
        return jsonify({"error": "hour must be between 0 and 23"}), 400

    _sync_grid(hour)
    return jsonify(_state_payload())


@app.route("/api/toggle", methods=["POST", "OPTIONS"])
def api_toggle():
    """Switch (or set) 'ai' / 'baseline' mode and return state + comparison."""
    if request.method == "OPTIONS":
        return jsonify({"ok": True})
    data = request.get_json(silent=True) or {}
    requested = data.get("mode")
    if requested is not None:
        requested = str(requested).lower()
        if requested not in ("ai", "baseline"):
            return jsonify({"error": "mode must be 'ai' or 'baseline'"}), 400
        with _LOCK:
            _state["mode"] = requested
    else:
        with _LOCK:
            _state["mode"] = "baseline" if _state["mode"] == "ai" else "ai"

    _sync_grid(_state["hour"])
    return jsonify({
        "mode": _state["mode"],
        "state": _state_payload(),
        "comparison": _comparison_metrics(),
    })


@app.route("/api/route", methods=["POST", "OPTIONS"])
def api_route():
    """Compute an AI or shortest-path baseline EV route, log it, and return metrics."""
    if request.method == "OPTIONS":
        return jsonify({"ok": True})
    data = request.get_json(silent=True) or {}

    start_node = _resolve_node(data.get("start_node", 0))
    if start_node is None:
        return jsonify({"error": "start_node must be an integer 0..13 or a road node id"}), 400
    dest_node = None
    if data.get("dest_node") not in (None, ""):
        dest_node = _resolve_node(data["dest_node"])
        if dest_node is None:
            return jsonify({"error": "dest_node must be an integer 0..13 or a road node id"}), 400
    try:
        soc = float(data.get("soc", 0.5))
    except (TypeError, ValueError):
        return jsonify({"error": "soc must be numeric"}), 400
    soc = min(1.0, max(0.1, soc))
    driver_mode = str(data.get("driver_mode", "eco")).lower()
    if driver_mode not in ("urgent", "budget", "eco"):
        return jsonify({"error": "driver_mode must be 'urgent', 'budget', or 'eco'"}), 400
    is_emergency = bool(data.get("is_emergency", False))
    vehicle_type = str(data.get("vehicle_type", "car")).lower()
    if vehicle_type not in VEHICLE_RANGE_KM_PER_PERCENT:
        vehicle_type = "car"
    km_per_percent = VEHICLE_RANGE_KM_PER_PERCENT[vehicle_type]
    estimated_range_km = round(soc * 100.0 * km_per_percent, 2)
    try:
        hour = int(data.get("hour", _state["hour"])) % 24
    except (TypeError, ValueError):
        return jsonify({"error": "hour must be an integer"}), 400

    if hour != _state["hour"]:
        _sync_grid(hour)

    mode = _state["mode"]
    graph = _get_grid().road_graph
    baseline_idx = _nearest_station_idx(start_node)
    baseline = _route_metrics(start_node, baseline_idx, 2, soc, driver_mode, is_emergency)

    selected_idx, charge_mode, warning = baseline_idx, 2, None
    if mode == "ai":
        try:
            env_state = {
                "node_features": build_node_features_from_signals(
                    graph,
                    _state["nci"],
                    _state["tariff"],
                    [_state["station_queues"].get(s.name, s.queue_count) for s in STATIONS],
                    _state["bus_voltages"],
                ),
                "hour": hour,
                "nci": _state["nci"],
                "tariff": _state["tariff"],
                "queue_lengths": [
                    _state["station_queues"].get(s.name, s.queue_count) for s in STATIONS
                ],
                "bus_voltages": _state["bus_voltages"],
                "road_graph": graph,
            }
            ev_info = {
                "id": 0,
                "current_node": start_node,
                "soc": soc,
                "driver_mode": driver_mode,
                "is_emergency": is_emergency,
            }
            prediction = predict_best_action(env_state, ev_info)
            selected_idx = int(prediction["station_idx"])
            charge_mode = int(prediction["charge_mode"])
        except Exception as exc:  # resilient fallback if weights are unavailable
            warning = f"AI model unavailable ({exc}); fell back to shortest path."
            mode = "baseline"
    else:
        charge_mode = 2

    selected = _route_metrics(start_node, selected_idx, charge_mode, soc, driver_mode, is_emergency)
    if dest_node and dest_node != selected["road_node"]:
        dest_path = nx.shortest_path(graph, selected["road_node"], dest_node, weight="weight")
        selected["route"] = list(selected["route"]) + [
            [float(ROAD_NODES[n]["lat"]), float(ROAD_NODES[n]["lon"])]
            for n in dest_path[1:]
        ]
        selected["destination_node"] = dest_node
        selected["destination_name"] = ROAD_NODES[dest_node]["name"]
        selected["destination_lat"] = float(ROAD_NODES[dest_node]["lat"])
        selected["destination_lon"] = float(ROAD_NODES[dest_node]["lon"])

    def _pct(saved: float, reference: float) -> float:
        return round(100.0 * saved / reference, 2) if abs(reference) > 1e-9 else 0.0

    savings = {
        "co2_saved_kg": round(baseline["co2_kg"] - selected["co2_kg"], 3),
        "co2_saved_pct": _pct(baseline["co2_kg"] - selected["co2_kg"], baseline["co2_kg"]),
        "cost_saved_inr": round(baseline["cost_inr"] - selected["cost_inr"], 2),
        "cost_saved_pct": _pct(baseline["cost_inr"] - selected["cost_inr"], baseline["cost_inr"]),
        "wait_saved_min": round(baseline["wait_min"] - selected["wait_min"], 2),
    }

    # Update station queues/loads, re-solve AC power flow + CEF, and log the trip.
    station = STATIONS[selected_idx]
    with _LOCK:
        if not is_emergency:
            _state["station_queues"][station.name] += 1
        _state["station_loads_kw"][station.name] += selected["energy_kwh"]
    _sync_grid(hour)
    trip_id = database.log_trip(
        hour=hour,
        mode=mode,
        ev_start_node=start_node,
        station_name=station.name,
        charge_mode=charge_mode,
        distance_km=selected["distance_km"],
        cost_inr=selected["cost_inr"],
        co2_kg=selected["co2_kg"],
        wait_min=selected["wait_min"],
        driver_mode=driver_mode,
        is_emergency=is_emergency,
    )

    trip_distance_km = (
        nx.shortest_path_length(graph, start_node, dest_node, weight="distance_km")
        if dest_node is not None
        else float(selected["distance_km"])
    )
    battery_too_low = trip_distance_km > estimated_range_km
    battery_warning = None
    must_charge_station = None
    if battery_too_low:
        # Nearest reachable charging hub from the start node (shortest road distance).
        reachable = sorted(
            (
                (
                    nx.shortest_path_length(graph, start_node, station.road_node, weight="distance_km"),
                    idx,
                    station,
                )
                for idx, station in enumerate(STATIONS)
            ),
            key=lambda item: item[0],
        )
        _, charge_idx, charge_station = reachable[0]
        charge_route = _route_metrics(start_node, charge_idx, 2, soc, driver_mode, is_emergency)
        must_charge_station = {
            **charge_route,
            "stop_label": "Stop 1 (Must Charge First)",
            "reachable_km": round(float(charge_route["distance_km"]), 2),
        }
        battery_warning = (
            f"Battery too low for direct trip (Need ~{trip_distance_km:.0f} km, "
            f"You have ~{estimated_range_km:.0f} km)"
        )

    response: Dict[str, Any] = {
        "trip_id": trip_id,
        "mode": mode,
        "start_node": start_node,
        "vehicle_type": vehicle_type,
        "soc_percent": round(soc * 100.0, 1),
        "estimated_range_km": estimated_range_km,
        "battery_too_low": battery_too_low,
        "battery_warning": battery_warning,
        "must_charge_station": must_charge_station,
        "route_result": selected,
        "baseline_nearest": baseline,
        "savings_vs_baseline": savings,
        "grid_snapshot": {
            "hour": hour,
            "tariff_inr": _state["tariff"],
            "solar_factor": _state["solar_factor"],
            "transformer_loading_percent": round(_state["transformer_loading_percent"], 2),
            "overload_alerts": list(_state["overload_alerts"]),
            "nci": round(_state["nci"].get(station.name, 820.0), 2),
            "voltage_pu": round(float(_state["bus_voltages"].get(station.grid_bus, 1.0)), 3),
        },
    }
    if warning:
        response["warning"] = warning
    return jsonify(response)


@app.route("/api/tn-stations", methods=["GET"])
def api_tn_stations():
    """Return Tamil Nadu public EV charging stations with live carbon context.

    Source priority: live OpenStreetMap Overpass (Tamil Nadu) with 24-hour
    in-memory cache, falling back to a bundled verified TN station dataset.
    Every station is mapped to the nearest of the 5 IEEE 33-bus V2G hubs so it
    inherits the hub's live NCI (gCO2/kWh) and current ToD tariff.
    """
    _sync_grid(_state["hour"])
    payload = _get_tn_stations_payload()
    stations = []
    for row in payload["stations"]:
        hub_name = row.get("nearest_hub_name")
        nci = round(float(_state["nci"].get(hub_name, 820.0)), 2)
        stations.append({
            **row,
            "nci": nci,
            "status": classify_status(nci),
            "tariff_inr": round(float(_state["tariff"]), 2),
            "source": payload["source"],
        })
    return jsonify({
        "count": len(stations),
        "source": payload["source"],
        "cached": payload["cached"],
        "hour": _state["hour"],
        "tariff_inr": round(float(_state["tariff"]), 2),
        "stations": stations,
    })


@app.route("/api/export-pdf", methods=["GET"])
def api_export_pdf():
    """Generate and stream the daily optimization report as a PDF attachment."""
    stats = database.get_summary_stats()
    stations_report = [
        {
            "Name": s["name"],
            "Grid Bus": s["grid_bus"],
            "Live NCI (gCO2/kWh)": s["nci"],
            f"Tariff ({RUPEE}/kWh)": s["tariff_inr"],
            "Voltage (p.u.)": s["voltage_pu"],
            "Queue": s["queue"],
            "Status": s["status"],
        }
        for s in _stations_payload()
    ]
    output_path = PROJECT_DIR / "carbonroute_ai_report.pdf"
    generated = pdf_report.generate_pdf_report(
        stats, stations_report, _comparison_metrics(), output_path=output_path
    )
    return send_file(
        generated,
        as_attachment=True,
        download_name="carbonroute_ai_report.pdf",
        mimetype="application/pdf",
    )


# Initialize DB and simulation state on startup.
database.init_db()
_sync_grid(12)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
