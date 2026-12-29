"""GCN + Parameter-Sharing PPO agent for carbon-aware EV routing and V2G scheduling.

Connects to ``grid_env.py`` (IEEE 33-bus pandapower network, 14-node Tamil Nadu
road graph, 5 EV charging stations, Indian ToD tariffs) and ``cef_carbon.py``
(live Nodal Carbon Intensity from Carbon Emission Flow).

Uses ``torch_geometric.nn.GCNConv`` when PyTorch Geometric is installed and
falls back to a mathematically equivalent pure-PyTorch normalized-adjacency
graph convolution otherwise, so the module runs on Windows CPU and Colab GPU.

Quick start:
    python agent_ppo.py --episodes 5 --num-evs 60
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from cef_carbon import calculate_nodal_carbon_intensity, classify_status
from grid_env import (
    ROAD_NODES,
    STATIONS,
    GridEnv,
    build_road_graph,
    get_indian_tariff_and_solar,
    get_tod_period,
)

try:
    from torch_geometric.nn import GCNConv

    PYG_AVAILABLE = True
except Exception:  # pragma: no cover - depends on optional dependency
    GCNConv = None
    PYG_AVAILABLE = False

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_DIR / "model" / "gcn_ppo.pt"

NODE_FEATURE_DIM = 5       # NCI, tariff, queue, capacity, bus voltage
EV_CONTEXT_DIM = 6         # SoC, 3 mode flags, emergency, coal-peak flag
NUM_STATIONS = len(STATIONS)
NUM_CHARGE_MODES = 4       # 0=wait, 1=+7 kW, 2=+22 kW, 3=-7 kW V2G
BATTERY_KWH = 60.0
MINUTES_PER_KM = 2.0       # ~30 km/h urban travel speed
MINUTES_PER_QUEUED_EV = 6.0
V2G_BONUS = 400.0
SERVICE_PENALTY_PER_KWH = 250.0
EMERGENCY_PRIORITY_BONUS = 12.0
EMERGENCY_BYPASS_PENALTY = 6.0
RUPEE = "\u20b9"

DRIVER_WEIGHTS: Dict[str, Dict[str, float]] = {
    "urgent": {"time": 3.0, "cost": 0.3, "carbon": 0.3},
    "budget": {"time": 0.5, "cost": 3.0, "carbon": 0.5},
    "eco":    {"time": 0.5, "cost": 0.5, "carbon": 3.0},
}

NODE_TO_INDEX = {node: idx for idx, node in enumerate(ROAD_NODES)}
STATION_NODE_INDICES = [NODE_TO_INDEX[station.road_node] for station in STATIONS]


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

@dataclass
class EV:
    """A single EV requesting a charging/V2G decision during a 24-hour day."""

    id: int
    current_node: str
    soc: float
    driver_mode: str
    is_emergency: bool
    arrival_hour: int
    served: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "current_node": self.current_node,
            "soc": self.soc,
            "driver_mode": self.driver_mode,
            "is_emergency": self.is_emergency,
            "arrival_hour": self.arrival_hour,
        }


def valid_charge_modes(hour: int, soc: float) -> List[int]:
    """Return the charge-mode indices permitted for ``hour`` and ``soc``."""
    modes = [0]  # wait is always available
    if soc < 0.9:
        modes.extend([1, 2])  # +7 kW slow, +22 kW fast
    if 18 <= int(hour) < 22 and soc > 0.5:
        modes.append(3)       # -7 kW V2G discharge during coal peak
    return modes


def build_normalized_adjacency(graph: nx.Graph) -> torch.Tensor:
    """Dense symmetric normalized adjacency D^-1/2 (A + I) D^-1/2 for GCN."""
    nodes = list(graph.nodes)
    idx = {node: i for i, node in enumerate(nodes)}
    n = len(nodes)
    adj = torch.eye(n, dtype=torch.float32)
    for u, v in graph.edges:
        i, j = idx[u], idx[v]
        adj[i, j] = 1.0
        adj[j, i] = 1.0
    deg = adj.sum(dim=1)
    inv_sqrt = torch.where(deg > 0, torch.pow(deg, -0.5), torch.zeros_like(deg))
    return inv_sqrt.unsqueeze(1) * adj * inv_sqrt.unsqueeze(0)


def build_edge_index(graph: nx.Graph) -> torch.Tensor:
    """Directed both-way edge index [2, E] expected by ``GCNConv``."""
    idx = {node: i for i, node in enumerate(graph.nodes)}
    edges: List[Tuple[int, int]] = []
    for u, v in graph.edges:
        i, j = idx[u], idx[v]
        edges.extend([(i, j), (j, i)])
    for i in range(len(idx)):
        edges.append((i, i))  # self-loops
    return torch.tensor(list(zip(*edges)), dtype=torch.long)


def build_node_features_from_signals(
    graph: nx.Graph,
    nci_by_station: Dict[str, float],
    tariff_inr_per_kwh: float,
    queue_lengths: Sequence[int],
    bus_voltages: Dict[int, float],
) -> torch.Tensor:
    """Build the [14, 5] road-node feature matrix from live grid/CEF signals."""
    station_rows: Dict[int, List[float]] = {}
    for i, station in enumerate(STATIONS):
        nci = float(nci_by_station.get(station.name, 820.0))
        vm = float(bus_voltages.get(station.grid_bus, 1.0))
        station_rows[STATION_NODE_INDICES[i]] = [
            min(1.0, max(0.0, nci / 1000.0)),
            min(1.0, max(0.0, tariff_inr_per_kwh / 14.0)),
            min(1.0, max(0.0, float(queue_lengths[i]) / 10.0)),
            min(1.0, float(station.capacity_kw) / 200.0),
            min(1.0, max(0.0, (vm - 0.85) / 0.30)),
        ]

    # Non-station road nodes receive a distance-weighted blend of station signals.
    features = torch.zeros((len(graph.nodes), NODE_FEATURE_DIM), dtype=torch.float32)
    for node in graph.nodes:
        node_idx = NODE_TO_INDEX[node]
        if node_idx in station_rows:
            features[node_idx] = torch.tensor(station_rows[node_idx])
            continue
        weights, acc = 0.0, np.zeros(NODE_FEATURE_DIM, dtype=np.float32)
        for station, station_idx in zip(STATIONS, STATION_NODE_INDICES):
            dist = nx.shortest_path_length(graph, node, station.road_node, weight="weight")
            w = 1.0 / (1.0 + float(dist))
            acc += w * np.array(station_rows[station_idx], dtype=np.float32)
            weights += w
        features[node_idx] = torch.tensor(acc / max(weights, 1e-6))
    return features


class CarbonRouteGraphEnv:
    """24-hour, multi-EV routing and V2G scheduling environment.

    Each ``step(action)`` serves one EV at its arrival hour with
    ``action = (station_idx, charge_mode)``. Grid AC power flow and CEF NCI are
    recomputed whenever the hour advances (at most 24 times per day).
    """

    def __init__(self, num_evs: int = 60, seed: int = 42) -> None:
        self.num_evs = max(1, int(num_evs))
        self.seed = int(seed)
        self.grid = GridEnv()
        self.road_graph = build_road_graph()
        self.reset()

    def reset(self) -> Dict[str, Any]:
        """Generate a fresh 24-hour EV population and synchronize the grid."""
        rng = random.Random(self.seed)
        modes = ("urgent", "budget", "eco")
        # Slightly favour daytime arrivals while retaining 24-hour coverage.
        hour_pool = list(range(24)) + list(range(7, 22)) * 2
        nodes = list(ROAD_NODES)

        self.evs: List[EV] = []
        for ev_id in range(self.num_evs):
            arrival_hour = rng.choice(hour_pool)
            self.evs.append(EV(
                id=ev_id,
                current_node=rng.choice(nodes),
                soc=round(rng.uniform(0.10, 0.90), 3),
                driver_mode=rng.choice(modes),
                is_emergency=rng.random() < 0.10,
                arrival_hour=arrival_hour,
            ))
        self.evs.sort(key=lambda ev: (ev.arrival_hour, ev.id))

        self.station_queues = [int(s.queue_count) for s in STATIONS]
        self.hourly_loads_kw = [0.0] * NUM_STATIONS
        self.step_idx = 0
        self.hour = -1
        self.metrics: Dict[str, float] = defaultdict(float)
        self.metrics["num_evs"] = float(self.num_evs)
        self._sync_grid(self.evs[0].arrival_hour)
        return self.state()

    # ------------------------------------------------------------- grid state

    def _sync_grid(self, hour: int) -> Dict[str, Any]:
        """Run IEEE 33-bus power flow + CEF for ``hour`` and refresh features."""
        self.hour = int(hour) % 24
        loads_by_name = {
            STATIONS[i].name: self.hourly_loads_kw[i] for i in range(NUM_STATIONS)
        }
        self.grid_result = self.grid.step_simulation(self.hour, loads_by_name)
        self.nci = calculate_nodal_carbon_intensity(self.grid.net, self.hour)
        self.tariff = float(self.grid_result["tariff_inr_per_kwh"])
        self.bus_voltages = self.grid_result["bus_voltages"]
        self.alerts = list(self.grid_result["overload_alerts"])
        self.node_features = build_node_features_from_signals(
            self.road_graph,
            self.nci,
            self.tariff,
            self.station_queues,
            self.bus_voltages,
        )
        self.metrics["overload_events"] += len(self.alerts)
        return self.grid_result

    def state(self) -> Dict[str, Any]:
        """Return an inference-friendly snapshot of the current environment."""
        return {
            "node_features": self.node_features,
            "hour": self.hour,
            "nci": self.nci,
            "tariff": self.tariff,
            "queue_lengths": list(self.station_queues),
            "bus_voltages": self.bus_voltages,
            "alerts": list(self.alerts),
            "road_graph": self.road_graph,
        }

    @property
    def current_ev(self) -> EV:
        return self.evs[self.step_idx]

    def station_travel_minutes(self, ev: EV) -> torch.Tensor:
        """Weighted shortest-path travel time (min) from EV node to each station."""
        travel = []
        for station in STATIONS:
            dist_km = nx.shortest_path_length(
                self.road_graph, ev.current_node, station.road_node, weight="weight"
            )
            travel.append(float(dist_km) * MINUTES_PER_KM)
        return torch.tensor(travel, dtype=torch.float32)

    def ev_context(self, ev: EV) -> torch.Tensor:
        """EV feature vector: normalized SoC, driver one-hot, emergency, peak."""
        return torch.tensor([
            (float(ev.soc) - 0.10) / 0.80,
            1.0 if ev.driver_mode == "urgent" else 0.0,
            1.0 if ev.driver_mode == "budget" else 0.0,
            1.0 if ev.driver_mode == "eco" else 0.0,
            1.0 if ev.is_emergency else 0.0,
            1.0 if 18 <= self.hour < 22 else 0.0,
        ], dtype=torch.float32)

    # ------------------------------------------------------------- transition

    def step(self, action: Tuple[int, int]) -> Tuple[Dict[str, Any], EV, float, bool, Dict[str, Any]]:
        """Apply ``(station_idx, charge_mode)`` for the current EV and return reward."""
        if self.step_idx >= len(self.evs):
            raise RuntimeError("Episode has finished; call reset() first.")

        station_idx, charge_mode = int(action[0]), int(action[1])
        if not 0 <= station_idx < NUM_STATIONS:
            raise ValueError(f"station_idx must be in 0..{NUM_STATIONS - 1}")
        allowed_modes = valid_charge_modes(self.hour, self.current_ev.soc)
        if charge_mode not in allowed_modes:
            charge_mode = 0  # clamp invalid actions to wait

        ev = self.current_ev
        station = STATIONS[station_idx]
        travel_min = float(self.station_travel_minutes(ev)[station_idx])
        weights = DRIVER_WEIGHTS.get(ev.driver_mode, DRIVER_WEIGHTS["eco"])
        nci = float(self.nci[station.name])
        bus_vm = float(self.bus_voltages.get(station.grid_bus, 1.0))

        # Queue wait and emergency priority handling.
        if ev.is_emergency:
            wait_min = 0.0
            priority_bias = EMERGENCY_PRIORITY_BONUS - EMERGENCY_BYPASS_PENALTY
            self.station_queues[station_idx] = max(0, self.station_queues[station_idx] - 1)
        else:
            wait_min = self.station_queues[station_idx] * MINUTES_PER_QUEUED_EV
            priority_bias = 0.0
            self.station_queues[station_idx] += 1

        # Energy transfer for a 1-hour charging slot clipped to SoC limits.
        charge_kw = {0: 0.0, 1: 7.0, 2: 22.0, 3: -7.0}[charge_mode]
        max_charge_kwh = (0.90 - ev.soc) * BATTERY_KWH
        max_discharge_kwh = (ev.soc - 0.10) * BATTERY_KWH
        energy_kwh = charge_kw
        if energy_kwh > 0:
            energy_kwh = min(energy_kwh, max_charge_kwh)
        elif energy_kwh < 0:
            energy_kwh = max(energy_kwh, -max_discharge_kwh)
        ev.soc = min(0.90, max(0.10, ev.soc + energy_kwh / BATTERY_KWH))
        ev.served = True

        cost_inr = max(0.0, energy_kwh) * self.tariff
        v2g_credit_inr = max(0.0, -energy_kwh) * self.tariff * 0.80
        # V2G discharge displaces marginal coal generation; charging emits CEF NCI.
        co2_kg = (max(0.0, energy_kwh) * nci - max(0.0, -energy_kwh) * 820.0) / 1000.0

        # Charging EVs must meet a minimum energy delivery so "do nothing" is
        # never optimal; V2G participants have surplus SoC (> 50%) by design.
        target_kwh = min(22.0, max(7.0, (0.80 - ev.soc) * BATTERY_KWH))
        service_penalty = (
            0.0 if charge_mode == 3
            else SERVICE_PENALTY_PER_KWH * max(0.0, target_kwh - max(0.0, energy_kwh))
        )
        charge_dwell_min = 30.0 if charge_mode == 2 and energy_kwh > 0 else (60.0 if energy_kwh != 0 else 0.0)

        time_penalty = weights["time"] * (travel_min + wait_min + charge_dwell_min)
        cost_penalty = weights["cost"] * (cost_inr - v2g_credit_inr)
        carbon_penalty = weights["carbon"] * (co2_kg * 100.0)
        voltage_penalty = 25.0 * max(0.0, 0.95 - bus_vm) + 5.0 * abs(bus_vm - 1.0)
        grid_penalty = 3.0 * len(self.alerts) + voltage_penalty

        v2g_bonus = (
            V2G_BONUS
            if charge_mode == 3 and 18 <= self.hour < 22 and ev.soc > 0.50
            else 0.0
        )
        reward = -(
            time_penalty + cost_penalty + carbon_penalty + grid_penalty + service_penalty
        ) + priority_bias + v2g_bonus

        # Keep the hourly station load profile for the next power-flow solve.
        self.hourly_loads_kw[station_idx] += energy_kwh
        self.metrics["total_energy_kwh"] += energy_kwh
        self.metrics["total_co2_kg"] += co2_kg
        self.metrics["total_cost_inr"] += cost_inr - v2g_credit_inr
        self.metrics["total_wait_min"] += wait_min
        self.metrics["total_travel_min"] += travel_min
        if charge_mode == 3 and energy_kwh < 0:
            self.metrics["v2g_sessions"] += 1

        self.step_idx += 1
        done = self.step_idx >= len(self.evs)
        if not done:
            next_hour = self.evs[self.step_idx].arrival_hour
            if next_hour != self.hour:
                self.hourly_loads_kw = [0.5 * load for load in self.hourly_loads_kw]
                # Queues drain as chargers serve the previous hour's vehicles.
                self.station_queues = [max(0, q - 2) for q in self.station_queues]
                self._sync_grid(next_hour)

        info = {
            "station_name": station.name,
            "station_idx": station_idx,
            "charge_mode": charge_mode,
            "travel_min": round(travel_min, 2),
            "wait_min": round(wait_min, 2),
            "cost_inr": round(cost_inr - v2g_credit_inr, 2),
            "co2_kg": round(co2_kg, 3),
            "v2g_bonus": v2g_bonus,
            "alerts": list(self.alerts),
        }
        return self.state(), ev, float(reward / 200.0), done, info

    def metrics_summary(self) -> Dict[str, float]:
        """Return aggregate day metrics for the comparison table."""
        num_evs = max(1, self.metrics["num_evs"])
        return {
            "total_co2_kg": max(0.0, round(self.metrics["total_co2_kg"], 2)),
            "total_cost_inr": max(0.0, round(self.metrics["total_cost_inr"], 2)),
            "avg_wait_min": round(self.metrics["total_wait_min"] / num_evs, 2),
            "overload_events": int(self.metrics["overload_events"]),
            "total_travel_min": round(self.metrics["total_travel_min"], 2),
            "v2g_sessions": int(self.metrics["v2g_sessions"]),
            "num_evs": int(num_evs),
        }


# ---------------------------------------------------------------------------
# GCN encoder (PyG or pure PyTorch fallback) + Parameter-Sharing PPO
# ---------------------------------------------------------------------------

class GCNEncoder(nn.Module):
    """Two-layer GCN encoder; shared across every EV in the fleet."""

    def __init__(self, in_dim: int, hidden_dim: int, use_pyg: bool) -> None:
        super().__init__()
        self.use_pyg = use_pyg
        if use_pyg:
            self.conv1 = GCNConv(in_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, hidden_dim)
        else:
            self.w1 = nn.Linear(in_dim, hidden_dim)
            self.w2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: torch.Tensor, graph_data: torch.Tensor) -> torch.Tensor:
        if self.use_pyg:
            h = F.relu(self.conv1(x, graph_data.long()))
            return F.relu(self.conv2(h, graph_data.long()))
        h = F.relu(torch.matmul(graph_data, self.w1(x)))
        return F.relu(torch.matmul(graph_data, self.w2(h)))


class GCNPPOAgent(nn.Module):
    """Parameter-sharing PPO actor-critic with a shared 2-layer GCN encoder."""

    def __init__(
        self,
        graph: nx.Graph,
        hidden_dim: int = 32,
        lr: float = 6e-4,
        gamma: float = 0.0,  # EV decisions are contextual bandits, not sequential trajectories
        gae_lambda: float = 0.0,
        clip_eps: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        use_pyg: Optional[bool] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.use_pyg = PYG_AVAILABLE if use_pyg is None else bool(use_pyg)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef

        if self.use_pyg:
            self.register_buffer("graph_data", build_edge_index(graph))
        else:
            self.register_buffer("graph_data", build_normalized_adjacency(graph))

        self.encoder = GCNEncoder(NODE_FEATURE_DIM, hidden_dim, self.use_pyg)
        self.station_head = nn.Sequential(
            nn.Linear(hidden_dim + EV_CONTEXT_DIM + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.charge_head = nn.Sequential(
            nn.Linear(hidden_dim + EV_CONTEXT_DIM, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, NUM_CHARGE_MODES),
        )
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim + EV_CONTEXT_DIM, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.optimizer = optim.Adam(self.parameters(), lr=lr)
        self.to(self.device)

    def forward(
        self,
        node_features: torch.Tensor,
        ev_context: torch.Tensor,
        travel_min: torch.Tensor,
        hour: Optional[int] = None,
        soc: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return station logits [5], charge-mode logits [4], and state value."""
        h = self.encoder(node_features, self.graph_data)
        station_emb = h[STATION_NODE_INDICES]
        ev_rep = ev_context.unsqueeze(0).expand(NUM_STATIONS, -1)
        travel_norm = (travel_min / 60.0).unsqueeze(-1)
        station_logits = self.station_head(
            torch.cat([station_emb, ev_rep, travel_norm], dim=-1)
        ).squeeze(-1)

        pooled = station_emb.mean(dim=0)
        joint = torch.cat([pooled, ev_context], dim=-1)
        charge_logits = self.charge_head(joint)
        if hour is not None and soc is not None:
            mask = torch.full((NUM_CHARGE_MODES,), -1e9, device=charge_logits.device)
            mask[valid_charge_modes(hour, soc)] = 0.0
            charge_logits = charge_logits + mask
        value = self.critic(joint).squeeze(-1)
        return station_logits, charge_logits, value

    def act(
        self,
        node_features: torch.Tensor,
        ev_context: torch.Tensor,
        travel_min: torch.Tensor,
        hour: int,
        soc: float,
        deterministic: bool = False,
    ) -> Tuple[int, int, float, float, float]:
        """Sample (or greedily pick) an action; return action, logprob, value, entropy."""
        with torch.no_grad():
            s_logits, c_logits, value = self.forward(
                node_features, ev_context, travel_min, hour, soc
            )
            station_dist = torch.distributions.Categorical(logits=s_logits)
            charge_dist = torch.distributions.Categorical(logits=c_logits)
            s_idx = int(station_dist.probs.argmax() if deterministic else station_dist.sample())
            c_idx = int(charge_dist.probs.argmax() if deterministic else charge_dist.sample())
            logprob = float(station_dist.log_prob(torch.tensor(s_idx, device=self.device))
                            + charge_dist.log_prob(torch.tensor(c_idx, device=self.device)))
            entropy = float(station_dist.entropy() + charge_dist.entropy())
            return s_idx, c_idx, logprob, float(value), entropy

    def evaluate_actions(
        self,
        node_features: torch.Tensor,
        ev_context: torch.Tensor,
        travel_min: torch.Tensor,
        hour: int,
        soc: float,
        station_idx: int,
        charge_mode: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Recompute log-probability, value, and entropy for PPO updates."""
        s_logits, c_logits, value = self.forward(
            node_features, ev_context, travel_min, hour, soc
        )
        station_dist = torch.distributions.Categorical(logits=s_logits)
        charge_dist = torch.distributions.Categorical(logits=c_logits)
        s_tensor = torch.tensor(station_idx, dtype=torch.long, device=self.device)
        c_tensor = torch.tensor(charge_mode, dtype=torch.long, device=self.device)
        logprob = station_dist.log_prob(s_tensor) + charge_dist.log_prob(c_tensor)
        entropy = station_dist.entropy() + charge_dist.entropy()
        return logprob, value, entropy

    def update(
        self,
        transitions: List[Dict[str, Any]],
        epochs: int = 3,
        minibatch_size: int = 32,
    ) -> float:
        """Perform a clipped PPO update over one episode of transitions."""
        if not transitions:
            return 0.0

        gae = 0.0
        for t in reversed(range(len(transitions))):
            item = transitions[t]
            next_val = 0.0 if item["done"] else transitions[t + 1]["value"]
            delta = item["reward"] + self.gamma * next_val - item["value"]
            gae = delta + self.gamma * self.gae_lambda * (1.0 - item["done"]) * gae
            item["advantage"] = gae
            item["target_value"] = gae + item["value"]

        advantages = torch.tensor(
            [item["advantage"] for item in transitions], dtype=torch.float32, device=self.device
        )
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        returns = torch.tensor(
            [item["target_value"] for item in transitions], dtype=torch.float32, device=self.device
        )
        old_logprobs = torch.tensor(
            [item["logprob"] for item in transitions], dtype=torch.float32, device=self.device
        )
        n = len(transitions)
        total_loss = 0.0

        for _ in range(epochs):
            for indices in torch.randperm(n, device=self.device).split(minibatch_size):
                batch = [transitions[int(i)] for i in indices]
                idx = indices
                node_feat = torch.stack([b["node_features"] for b in batch]).to(self.device)
                ev_ctx = torch.stack([b["ev_context"] for b in batch]).to(self.device)
                travel = torch.stack([b["travel_min"] for b in batch]).to(self.device)
                s_idx = [b["station_idx"] for b in batch]
                c_idx = [b["charge_mode"] for b in batch]
                hours = [b["hour"] for b in batch]
                socs = [b["soc"] for b in batch]

                new_logprobs, values, entropies = [], [], []
                for k in range(len(batch)):
                    lp, val, ent = self.evaluate_actions(
                        node_feat[k], ev_ctx[k], travel[k], hours[k], socs[k], s_idx[k], c_idx[k]
                    )
                    new_logprobs.append(lp)
                    values.append(val)
                    entropies.append(ent)
                new_logprobs = torch.stack(new_logprobs)
                values = torch.stack(values)
                entropy = torch.stack(entropies).mean()

                ratio = torch.exp(new_logprobs - old_logprobs[idx])
                adv = advantages[idx]
                surr = torch.min(ratio * adv, torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv)
                policy_loss = -surr.mean()
                value_loss = F.smooth_l1_loss(values, returns[idx])
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 0.5)
                self.optimizer.step()
                total_loss += float(loss.detach())

        return total_loss / max(1, epochs * math.ceil(n / minibatch_size))


# ---------------------------------------------------------------------------
# Baselines, training, evaluation, inference
# ---------------------------------------------------------------------------

def ShortestPathBaseline(
    env: Optional[CarbonRouteGraphEnv] = None,
    num_evs: int = 60,
    seed: int = 42,
) -> Dict[str, float]:
    """Route every EV to the nearest station by weighted road distance, +22 kW.

    Ignores NCI, ToD tariff, queues and grid overload alerts.
    """
    if env is None:
        env = CarbonRouteGraphEnv(num_evs=num_evs, seed=seed)
    else:
        env.reset()

    done = False
    while not done:
        ev = env.current_ev
        station_idx = min(
            range(NUM_STATIONS),
            key=lambda j: nx.shortest_path_length(
                env.road_graph, ev.current_node, STATIONS[j].road_node, weight="weight"
            ),
        )
        _, _, _, done, _ = env.step((station_idx, 2))
    return env.metrics_summary()


def evaluate_agent(
    agent: GCNPPOAgent,
    env: CarbonRouteGraphEnv,
    deterministic: bool = True,
) -> Dict[str, float]:
    """Run one full 24-hour evaluation day with the trained GCN-PPO agent."""
    env.reset()
    agent.eval()
    done = False
    with torch.no_grad():
        while not done:
            ev = env.current_ev
            node_features = env.node_features.to(agent.device)
            ev_context = env.ev_context(ev).to(agent.device)
            travel_min = env.station_travel_minutes(ev).to(agent.device)
            s_idx, c_idx, _, _, _ = agent.act(
                node_features, ev_context, travel_min, env.hour, ev.soc,
                deterministic=deterministic,
            )
            _, _, _, done, _ = env.step((s_idx, c_idx))
    return env.metrics_summary()


def train_agent(agent: GCNPPOAgent, env: CarbonRouteGraphEnv, episodes: int) -> List[float]:
    """Train the shared parameter-sharing PPO agent for ``episodes`` 24-hour days."""
    episode_rewards: List[float] = []
    for ep in range(episodes):
        env.reset()
        agent.train()
        transitions: List[Dict[str, Any]] = []
        cumulative_reward = 0.0
        done = False
        while not done:
            ev = env.current_ev
            hour, soc = env.hour, ev.soc
            node_features = env.node_features.to(agent.device)
            ev_context = env.ev_context(ev).to(agent.device)
            travel_min = env.station_travel_minutes(ev).to(agent.device)
            s_idx, c_idx, logprob, value, _ = agent.act(
                node_features, ev_context, travel_min, hour, soc
            )
            next_state, _, reward, done, _ = env.step((s_idx, c_idx))
            cumulative_reward += reward
            transitions.append({
                "node_features": node_features,
                "ev_context": ev_context,
                "travel_min": travel_min,
                "hour": hour,
                "soc": soc,
                "station_idx": s_idx,
                "charge_mode": c_idx,
                "logprob": logprob,
                "value": value,
                "reward": reward,
                "done": done,
            })
        agent.update(transitions)
        episode_rewards.append(cumulative_reward)
        if (ep + 1) % max(1, episodes // 5) == 0 or ep == 0 or ep == episodes - 1:
            print(f"  Episode {ep + 1:>3}/{episodes} | cumulative reward: {cumulative_reward:8.2f}")
    return episode_rewards


def save_agent(agent: GCNPPOAgent, model_path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Save trained weights and graph configuration to ``model/gcn_ppo.pt``."""
    path = _resolve_model_path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": agent.state_dict(),
        "hidden_dim": agent.encoder.w1.out_features if not agent.use_pyg else agent.encoder.conv1.out_channels,
        "use_pyg": agent.use_pyg,
        "node_feature_dim": NODE_FEATURE_DIM,
        "ev_context_dim": EV_CONTEXT_DIM,
    }, path)
    return path


def _resolve_model_path(model_path: str | Path) -> Path:
    path = Path(model_path)
    if not path.is_absolute() and not path.exists():
        candidate = PROJECT_DIR / path
        if candidate.exists() or candidate.parent.name == "model":
            return candidate
    return path


_AGENT_CACHE: Dict[str, GCNPPOAgent] = {}


def _load_agent(model_path: str | Path) -> GCNPPOAgent:
    path = _resolve_model_path(model_path)
    key = str(path.resolve())
    if key in _AGENT_CACHE:
        return _AGENT_CACHE[key]
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    saved_pyg = bool(checkpoint.get("use_pyg", PYG_AVAILABLE))
    use_pyg = saved_pyg and PYG_AVAILABLE
    agent = GCNPPOAgent(
        build_road_graph(),
        hidden_dim=int(checkpoint.get("hidden_dim", 32)),
        use_pyg=use_pyg,
        device=torch.device("cpu"),
    )
    state_dict = dict(checkpoint.get("state_dict", checkpoint))
    if saved_pyg and not PYG_AVAILABLE:
        # Map PyG GCNConv weights onto the equivalent pure-PyTorch GCN layers.
        for layer in ("conv1", "conv2"):
            target = "w" + layer[-1]
            if f"encoder.{layer}.weight" in state_dict:
                state_dict[f"encoder.{target}.weight"] = state_dict.pop(f"encoder.{layer}.weight")
            if f"encoder.{layer}.bias" in state_dict:
                state_dict[f"encoder.{target}.bias"] = state_dict.pop(f"encoder.{layer}.bias")
        state_dict.pop("graph_data", None)
    agent.load_state_dict(state_dict, strict=False)
    agent.eval()
    _AGENT_CACHE[key] = agent
    return agent


def predict_best_action(
    env_state: Dict[str, Any] | CarbonRouteGraphEnv,
    ev_info: Dict[str, Any] | EV,
    model_path: str | Path = "model/gcn_ppo.pt",
) -> Dict[str, Any]:
    """Infer the best ``(station_idx, charge_mode)`` for one EV using trained weights.

    ``env_state`` may be a ``CarbonRouteGraphEnv`` or a dict with live signals
    (``node_features`` or ``nci``, ``tariff``, ``queue_lengths``,
    ``bus_voltages``, ``hour``). ``ev_info`` needs ``current_node``, ``soc``,
    ``driver_mode`` and ``is_emergency``.
    """
    if isinstance(env_state, CarbonRouteGraphEnv):
        hour = int(env_state.hour)
        tariff = float(env_state.tariff)
        queues = list(env_state.station_queues)
        nci = env_state.nci
        bus_voltages = env_state.bus_voltages
        graph = env_state.road_graph
        node_features = env_state.node_features
    else:
        hour = int(env_state.get("hour", 12)) % 24
        tariff = float(env_state.get("tariff", get_indian_tariff_and_solar(hour).tariff_inr_per_kwh))
        queues = list(env_state.get("queue_lengths", [s.queue_count for s in STATIONS]))
        nci = env_state.get("nci", {s.name: 820.0 for s in STATIONS})
        bus_voltages = env_state.get("bus_voltages", {s.grid_bus: 1.0 for s in STATIONS})
        graph = env_state.get("road_graph") or build_road_graph()
        raw_features = env_state.get("node_features")
        node_features = (
            torch.as_tensor(raw_features, dtype=torch.float32)
            if raw_features is not None
            else build_node_features_from_signals(graph, nci, tariff, queues, bus_voltages)
        )

    if isinstance(ev_info, EV):
        ev = ev_info
    else:
        ev = EV(
            id=int(ev_info.get("id", -1)),
            current_node=str(ev_info.get("current_node", list(ROAD_NODES)[0])),
            soc=float(ev_info.get("soc", 0.5)),
            driver_mode=str(ev_info.get("driver_mode", "eco")),
            is_emergency=bool(ev_info.get("is_emergency", False)),
            arrival_hour=hour,
        )

    agent = _load_agent(model_path)
    device = agent.device
    travel_min = torch.tensor([
        float(nx.shortest_path_length(graph, ev.current_node, station.road_node, weight="weight"))
        * MINUTES_PER_KM
        for station in STATIONS
    ], dtype=torch.float32, device=device)
    ev_context = torch.tensor([
        (ev.soc - 0.10) / 0.80,
        1.0 if ev.driver_mode == "urgent" else 0.0,
        1.0 if ev.driver_mode == "budget" else 0.0,
        1.0 if ev.driver_mode == "eco" else 0.0,
        1.0 if ev.is_emergency else 0.0,
        1.0 if 18 <= hour < 22 else 0.0,
    ], dtype=torch.float32, device=device)

    station_idx, charge_mode, _, _, _ = agent.act(
        node_features.to(device), ev_context, travel_min, hour, ev.soc, deterministic=True
    )
    return {
        "station_idx": station_idx,
        "charge_mode": charge_mode,
        "station_name": STATIONS[station_idx].name,
        "grid_bus": STATIONS[station_idx].grid_bus,
        "road_node": STATIONS[station_idx].road_node,
        "estimated_travel_min": round(float(travel_min[station_idx]), 2),
        "allowed_charge_modes": valid_charge_modes(hour, ev.soc),
    }


def print_comparison(baseline: Dict[str, float], carbon_ai: Dict[str, float]) -> None:
    """Print the clean terminal comparison table."""
    co2_saved = min(100.0, 100.0 * (baseline["total_co2_kg"] - carbon_ai["total_co2_kg"]) / max(baseline["total_co2_kg"], 1e-6))
    cost_saved = min(100.0, 100.0 * (baseline["total_cost_inr"] - carbon_ai["total_cost_inr"]) / max(baseline["total_cost_inr"], 1e-6))

    header = f"{'Metric':<26} {'Shortest-Path Baseline':>24} {'CarbonRoute AI (GCN-PPO)':>26}"
    print("\n" + "=" * len(header))
    print("24-HOUR EVALUATION COMPARISON")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    rows = [
        ("Total CO2 (kg)", f"{baseline['total_co2_kg']:.2f}", f"{carbon_ai['total_co2_kg']:.2f}"),
        (f"Total Cost ({RUPEE})", f"{baseline['total_cost_inr']:.2f}", f"{carbon_ai['total_cost_inr']:.2f}"),
        ("Avg Wait Time (min)", f"{baseline['avg_wait_min']:.2f}", f"{carbon_ai['avg_wait_min']:.2f}"),
        ("Overload Events", f"{baseline['overload_events']}", f"{carbon_ai['overload_events']}"),
        ("% CO2 Saved", "-", f"{co2_saved:+.1f}%"),
        ("% Cost Saved", "-", f"{cost_saved:+.1f}%"),
    ]
    for metric, base_val, ai_val in rows:
        print(f"{metric:<26} {base_val:>24} {ai_val:>26}")
    print("=" * len(header))
    print(f"V2G discharge sessions (AI): {carbon_ai['v2g_sessions']} | "
          f"Backend: {'PyTorch Geometric GCNConv' if PYG_AVAILABLE else 'Pure-PyTorch GCN fallback'}")
    print(f"Model saved to: {DEFAULT_MODEL_PATH}")


def train_and_evaluate(episodes: int = 30, num_evs: int = 60, seed: int = 42) -> Dict[str, Any]:
    """Train GCN-PPO, save ``model/gcn_ppo.pt``, and compare to the baseline."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = CarbonRouteGraphEnv(num_evs=num_evs, seed=seed)
    agent = GCNPPOAgent(env.road_graph, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Training GCN-PPO ({'PyG' if agent.use_pyg else 'pure-PyTorch GCN'}, "
          f"{agent.device}, {episodes} episodes, {num_evs} EVs)...")
    train_agent(agent, env, episodes)
    saved_path = save_agent(agent)

    baseline = ShortestPathBaseline(num_evs=num_evs, seed=seed)
    carbon_ai = evaluate_agent(agent, CarbonRouteGraphEnv(num_evs=num_evs, seed=seed))
    print_comparison(baseline, carbon_ai)
    return {"baseline": baseline, "carbon_ai": carbon_ai, "model_path": str(saved_path)}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Train and evaluate CarbonRoute-AI GCN-PPO agent.")
    parser.add_argument("--episodes", type=int, default=30, help="Number of training episodes")
    parser.add_argument("--num-evs", type=int, default=60, help="EVs per 24-hour episode (50-100 recommended)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    train_and_evaluate(episodes=args.episodes, num_evs=args.num_evs, seed=args.seed)


if __name__ == "__main__":
    main()
