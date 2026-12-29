"""pandapower IEEE 33-bus distribution network + NetworkX road map environment.

The power side loads ``pandapower.networks.case33bw()`` (33 buses, indices 0..32,
12.66 kV) and augments it with:

* a 33/12.66 kV substation transformer feeding Bus 0 (the coal slack bus),
* two daytime solar parks (static generators) at IEEE Bus 18 and IEEE Bus 33,
  i.e. pandapower indices 17 and 32,
* five EV charging-station loads mapped to road nodes and grid buses.

The road side is a weighted NetworkX graph around Bengaluru (India) whose edge
weights (``distance_km * traffic_factor``) vary with the Time-of-Day hour.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, NamedTuple, Optional, Sequence, Union

import networkx as nx
import pandapower as pp
import pandapower.networks as pn

SLACK_BUS = 0                       # Coal substation (LV side of substation trafo)
SOLAR_BUS_IEEE_18 = 17              # IEEE Bus 18 -> 0-based pandapower index 17
SOLAR_BUS_IEEE_33 = 32              # IEEE Bus 33 -> 0-based pandapower index 32
SOLAR_PARK_CAPACITY_MW = 1.5        # Each solar park (total 3.0 MW peak)

COAL_EMISSION_FACTOR = 820.0        # gCO2/kWh at the coal slack bus
SOLAR_EMISSION_FACTOR = 45.0        # gCO2/kWh lifecycle factor for solar parks

VOLTAGE_LOW_LIMIT_PU = 0.90
VOLTAGE_HIGH_LIMIT_PU = 1.10
OVERLOAD_WARNING_PERCENT = 90.0


class TariffSolar(NamedTuple):
    """Result of ``get_indian_tariff_and_solar`` (supports tuple unpacking)."""

    tariff_inr_per_kwh: float
    solar_factor: float


def get_tod_period(hour: int) -> str:
    """Return the Indian Time-of-Day tariff period for ``hour`` (0..23)."""
    hour = int(hour) % 24
    if 10 <= hour < 15:
        return "SOLAR_PEAK"
    if 18 <= hour < 22:
        return "COAL_PEAK"
    return "NORMAL"


def get_indian_tariff_and_solar(hour: int) -> TariffSolar:
    """Indian ToD tariff (INR/kWh) and solar generation factor (0..1) by hour.

    * 10:00-15:00 Solar Peak: solar factor 0.8-1.0, tariff Rs 6/kWh
    * 18:00-22:00 Coal Peak:  solar factor 0.0,     tariff Rs 14/kWh
    * Other hours:            moderate daylight solar, tariff Rs 9/kWh
    """
    hour = int(hour) % 24
    period = get_tod_period(hour)

    if period == "SOLAR_PEAK":
        # Smooth bell curve: 0.8 at 10:00 and 15:00, 1.0 at 12:30.
        solar_factor = 0.8 + 0.2 * math.sin(math.pi * (hour - 10) / 5.0)
        return TariffSolar(6.0, round(solar_factor, 4))

    if period == "COAL_PEAK":
        return TariffSolar(14.0, 0.0)

    # Normal hours: modest daylight generation (06:00-18:00), zero at night.
    if 6 <= hour < 18:
        solar_factor = 0.5 * math.sin(math.pi * (hour - 6) / 12.0)
    else:
        solar_factor = 0.0
    return TariffSolar(9.0, round(max(0.0, solar_factor), 4))


@dataclass
class ChargingStation:
    """EV charging station mapped to a road node and an IEEE 33-bus grid bus."""

    name: str
    road_node: str
    grid_bus: int
    latitude: float
    longitude: float
    capacity_kw: float
    queue_count: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


# 14 road nodes around Bengaluru (lat, lon) for the Leaflet.js dashboard.
ROAD_NODES: Dict[str, Dict[str, object]] = {
    "R0":  {"name": "Vidhana Soudha",       "lat": 12.9796, "lon": 77.5910},
    "R1":  {"name": "MG Road",              "lat": 12.9750, "lon": 77.6065},
    "R2":  {"name": "Trinity Circle",       "lat": 12.9726, "lon": 77.6188},
    "R3":  {"name": "Old Airport Road",     "lat": 12.9719, "lon": 77.6325},
    "R4":  {"name": "Indiranagar",          "lat": 12.9718, "lon": 77.6412},
    "R5":  {"name": "Domlur Flyover",       "lat": 12.9610, "lon": 77.6380},
    "R6":  {"name": "Koramangala 5th Block","lat": 12.9352, "lon": 77.6245},
    "R7":  {"name": "HSR Layout",           "lat": 12.9116, "lon": 77.6389},
    "R8":  {"name": "Jayanagar 4th Block",  "lat": 12.9250, "lon": 77.5838},
    "R9":  {"name": "Lalbagh Botanical Garden", "lat": 12.9516, "lon": 77.5847},
    "R10": {"name": "Silk Board Junction",  "lat": 12.9177, "lon": 77.6228},
    "R11": {"name": "ORR Electronic City",  "lat": 12.8990, "lon": 77.6700},
    "R12": {"name": "Marathahalli",         "lat": 12.9569, "lon": 77.7011},
    "R13": {"name": "Whitefield ITPL",      "lat": 12.9698, "lon": 77.7499},
}

# (road node A, road node B, baseline congestion multiplier)
ROAD_EDGES: List[tuple] = [
    ("R0",  "R1",  1.25),
    ("R1",  "R2",  1.35),
    ("R2",  "R3",  1.20),
    ("R3",  "R4",  1.15),
    ("R3",  "R5",  1.10),
    ("R5",  "R4",  1.10),
    ("R5",  "R6",  1.20),
    ("R6",  "R10", 1.30),
    ("R10", "R7",  1.10),
    ("R7",  "R11", 1.15),
    ("R10", "R11", 1.20),
    ("R0",  "R9",  1.10),
    ("R9",  "R8",  1.15),
    ("R8",  "R10", 1.25),
    ("R9",  "R6",  1.20),
    ("R4",  "R12", 1.25),
    ("R12", "R13", 1.20),
    ("R11", "R12", 1.05),
]

# Five charging stations: road node + grid bus + geo coordinates + charger specs.
STATIONS: List[ChargingStation] = [
    ChargingStation("MG Road Ultra-Fast Hub",  "R1",  2,  12.9750, 77.6065, 150.0, 3),
    ChargingStation("Indiranagar Solar Hub",   "R4",  18, 12.9718, 77.6412, 120.0, 1),
    ChargingStation("Koramangala V2G Plaza",   "R6",  15, 12.9352, 77.6245, 180.0, 5),
    ChargingStation("Jayanagar Community Depot", "R8", 32, 12.9250, 77.5838, 100.0, 0),
    ChargingStation("Whitefield Tech Park",    "R13", 25, 12.9698, 77.7499, 200.0, 7),
]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres between two WGS84 coordinates."""
    radius_km = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius_km * math.asin(math.sqrt(a))


def build_road_graph() -> nx.Graph:
    """Build the weighted Bengaluru road graph (distance km + traffic factor)."""
    graph = nx.Graph()
    for node_id, info in ROAD_NODES.items():
        graph.add_node(node_id, **info)

    for u, v, base_traffic in ROAD_EDGES:
        u_info, v_info = ROAD_NODES[u], ROAD_NODES[v]
        distance_km = _haversine_km(
            float(u_info["lat"]), float(u_info["lon"]),
            float(v_info["lat"]), float(v_info["lon"]),
        )
        graph.add_edge(
            u, v,
            distance_km=round(distance_km, 3),
            traffic_factor=base_traffic,
            weight=round(distance_km * base_traffic, 3),
        )
    return graph


class GridEnv:
    """Combined IEEE 33-bus power distribution and Bengaluru road environment."""

    def __init__(self) -> None:
        self.net = pn.case33bw()
        self.road_graph = build_road_graph()
        self.stations: Dict[str, ChargingStation] = {
            station.name: station for station in STATIONS
        }
        self.station_load_ids: Dict[str, int] = {}
        self.solar_park_ids: List[int] = []

        self._configure_substation()
        self._add_solar_parks()
        self._add_station_loads()
        self.update_traffic(12)
        pp.runpp(self.net, numba=False)

    @staticmethod
    def get_indian_tariff_and_solar(hour: int) -> TariffSolar:
        """Convenience static accessor for the module-level ToD function."""
        return get_indian_tariff_and_solar(hour)

    # ------------------------------------------------------------------ setup

    def _configure_substation(self) -> None:
        """Add a 33/12.66 kV coal substation transformer feeding Bus 0."""
        hv_bus = pp.create_bus(
            self.net,
            vn_kv=33.0,
            name="Coal Substation HV (33 kV)",
            geodata=(12.9796, 77.5910),
        )
        self.hv_bus = hv_bus

        # Move the default slack from Bus 0 to the HV side of the transformer.
        self.net.ext_grid.drop(self.net.ext_grid.index, inplace=True)
        pp.create_ext_grid(
            self.net,
            bus=hv_bus,
            vm_pu=1.03,
            name="Coal Substation (Slack)",
        )
        pp.create_transformer_from_parameters(
            self.net,
            hv_bus=hv_bus,
            lv_bus=SLACK_BUS,
            sn_mva=8.0,
            vn_hv_kv=33.0,
            vn_lv_kv=12.66,
            vk_percent=9.0,
            vkr_percent=0.9,
            pfe_kw=25.0,
            i0_percent=0.2,
            shift_degree=0.0,
            tap_side="hv",
            tap_pos=0,
            tap_neutral=0,
            tap_min=-5,
            tap_max=5,
            tap_step_percent=1.25,
            name="Substation Transformer 33/12.66 kV",
        )

    def _add_solar_parks(self) -> None:
        """Add two solar static generators at IEEE Bus 18 and IEEE Bus 33."""
        for bus, name in (
            (SOLAR_BUS_IEEE_18, "Solar Park 1 (IEEE Bus 18)"),
            (SOLAR_BUS_IEEE_33, "Solar Park 2 (IEEE Bus 33)"),
        ):
            sgen_id = pp.create_sgen(
                self.net,
                bus=bus,
                p_mw=0.0,
                q_mvar=0.0,
                scaling=1.0,
                name=name,
                type="solar",
            )
            self.solar_park_ids.append(sgen_id)

    def _add_station_loads(self) -> None:
        """Register one pandapower load per EV charging station."""
        for station in STATIONS:
            load_id = pp.create_load(
                self.net,
                bus=station.grid_bus,
                p_mw=0.0,
                q_mvar=0.0,
                name=station.name,
            )
            self.station_load_ids[station.name] = load_id

    # -------------------------------------------------------------- road side

    def update_traffic(self, hour: int) -> None:
        """Update dynamic traffic factors and shortest-path weights for ``hour``."""
        hour = int(hour) % 24
        if 8 <= hour < 10 or 17 <= hour < 20:
            peak_multiplier = 1.45
        elif 10 <= hour < 17:
            peak_multiplier = 1.15
        else:
            peak_multiplier = 0.85

        for _, _, data in self.road_graph.edges(data=True):
            factor = round(float(data["traffic_factor"]) * peak_multiplier, 3)
            data["traffic_factor"] = factor
            data["weight"] = round(float(data["distance_km"]) * factor, 3)

    def reset_traffic_baseline(self) -> None:
        """Restore baseline congestion multipliers on every road edge."""
        for u, v, base_traffic in ROAD_EDGES:
            distance_km = float(self.road_graph[u][v]["distance_km"])
            self.road_graph[u][v]["traffic_factor"] = base_traffic
            self.road_graph[u][v]["weight"] = round(distance_km * base_traffic, 3)

    def update_queue(self, station_name: str, queue_count: int) -> None:
        """Set the current vehicle queue count for a charging station."""
        if station_name not in self.stations:
            raise KeyError(f"Unknown charging station: {station_name}")
        self.stations[station_name].queue_count = max(0, int(queue_count))

    # -------------------------------------------------------------- grid side

    def _set_solar_output(self, solar_factor: float) -> None:
        """Scale the two solar parks to the current solar generation factor."""
        self.net.sgen.loc[self.solar_park_ids, "p_mw"] = (
            SOLAR_PARK_CAPACITY_MW * float(solar_factor)
        )

    def _set_station_loads(
        self,
        station_loads_kw: Optional[Union[Dict[str, float], Sequence[float]]],
    ) -> None:
        """Apply EV charger demand (kW) to the corresponding grid load rows.

        Accepts a ``{station_name: kw}`` mapping or a sequence aligned with
        ``STATIONS``. ``None`` clears all EV loads.
        """
        loads_kw: Dict[str, float] = {}
        if station_loads_kw is None:
            pass
        elif isinstance(station_loads_kw, dict):
            unknown = set(station_loads_kw) - set(self.station_load_ids)
            if unknown:
                raise KeyError(f"Unknown charging station(s): {sorted(unknown)}")
            loads_kw = {str(k): float(v) for k, v in station_loads_kw.items()}
        else:
            if len(station_loads_kw) != len(STATIONS):
                raise ValueError(
                    f"Expected {len(STATIONS)} station load values, "
                    f"got {len(station_loads_kw)}"
                )
            loads_kw = {
                station.name: float(kw)
                for station, kw in zip(STATIONS, station_loads_kw)
            }

        for name, load_id in self.station_load_ids.items():
            p_mw = max(0.0, loads_kw.get(name, 0.0)) / 1000.0
            # Assume 0.95 lagging power factor for EV chargers.
            self.net.load.at[load_id, "p_mw"] = p_mw
            self.net.load.at[load_id, "q_mvar"] = p_mw * math.tan(math.acos(0.95))

    def step_simulation(
        self,
        hour: int,
        station_loads_kw: Optional[Union[Dict[str, float], Sequence[float]]] = None,
    ) -> Dict[str, object]:
        """Update solar output and EV loads, run AC power flow, return grid state.

        Returns a dictionary with ``bus_voltages`` (p.u. by bus index),
        ``transformer_loading_percent``, ``overload_alerts`` and ToD metadata.
        """
        hour = int(hour) % 24
        tariff, solar_factor = get_indian_tariff_and_solar(hour)

        self.reset_traffic_baseline()
        self.update_traffic(hour)
        self._set_solar_output(solar_factor)
        self._set_station_loads(station_loads_kw)
        pp.runpp(self.net, numba=False)

        bus_voltages: Dict[int, float] = {
            int(bus): float(vm)
            for bus, vm in self.net.res_bus["vm_pu"].items()
        }
        trafo_loading = (
            float(self.net.res_trafo["loading_percent"].iloc[0])
            if len(self.net.res_trafo) else 0.0
        )
        alerts: List[str] = []

        if trafo_loading > 100.0:
            alerts.append(
                f"TRANSFORMER OVERLOAD: {trafo_loading:.1f}% loading (> 100%)"
            )
        elif trafo_loading > OVERLOAD_WARNING_PERCENT:
            alerts.append(
                f"TRANSFORMER WARNING: {trafo_loading:.1f}% loading "
                f"(> {OVERLOAD_WARNING_PERCENT:.0f}%)"
            )

        for line_id, loading in self.net.res_line["loading_percent"].items():
            if loading > 100.0:
                alerts.append(f"LINE OVERLOAD: line {line_id} at {loading:.1f}%")

        for bus, vm in bus_voltages.items():
            if vm < VOLTAGE_LOW_LIMIT_PU:
                alerts.append(
                    f"UNDERVOLTAGE: bus {bus} at {vm:.3f} p.u. "
                    f"(< {VOLTAGE_LOW_LIMIT_PU:.2f})"
                )
            elif vm > VOLTAGE_HIGH_LIMIT_PU:
                alerts.append(
                    f"OVERVOLTAGE: bus {bus} at {vm:.3f} p.u. "
                    f"(> {VOLTAGE_HIGH_LIMIT_PU:.2f})"
                )

        return {
            "hour": hour,
            "period": get_tod_period(hour),
            "tariff_inr_per_kwh": tariff,
            "solar_factor": solar_factor,
            "bus_voltages": bus_voltages,
            "transformer_loading_percent": round(trafo_loading, 2),
            "line_loadings_percent": {
                int(line_id): round(float(loading), 2)
                for line_id, loading in self.net.res_line["loading_percent"].items()
            },
            "overload_alerts": alerts,
            "converged": bool(self.net.converged),
        }
