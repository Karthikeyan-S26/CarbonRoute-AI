"""SQLite logging for CarbonRoute-AI (trips and hourly grid snapshots)."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_DIR / "carbonroute.db"


def _resolve_db_path(db_path: Optional[Union[str, Path]] = None) -> Path:
    if db_path is None:
        env_path = os.environ.get("CARBONROUTE_DB")
        return Path(env_path) if env_path else DEFAULT_DB_PATH
    path = Path(db_path)
    if not path.is_absolute() and not path.exists():
        return PROJECT_DIR / path
    return path


def get_connection(db_path: Optional[Union[str, Path]] = None) -> sqlite3.Connection:
    """Return a SQLite connection with row access by column name."""
    conn = sqlite3.connect(_resolve_db_path(db_path))
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def _db_session(db_path: Optional[Union[str, Path]] = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def init_db(db_path: Optional[Union[str, Path]] = None) -> str:
    """Create ``carbonroute.db`` and the two logging tables if needed."""
    path = _resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _db_session(path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS trip_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                hour INTEGER NOT NULL,
                mode TEXT NOT NULL,
                ev_start_node TEXT NOT NULL,
                station_name TEXT NOT NULL,
                charge_mode INTEGER NOT NULL,
                distance_km REAL NOT NULL,
                cost_inr REAL NOT NULL,
                co2_kg REAL NOT NULL,
                wait_min REAL NOT NULL,
                driver_mode TEXT NOT NULL,
                is_emergency INTEGER NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sim_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                hour INTEGER NOT NULL,
                mode TEXT NOT NULL,
                avg_nci REAL NOT NULL,
                tariff_inr REAL NOT NULL,
                solar_factor REAL NOT NULL,
                transformer_load_pct REAL NOT NULL,
                overload_count INTEGER NOT NULL,
                v2g_active_kw REAL NOT NULL
            )
        """)
    return str(path)


def log_trip(
    hour: int,
    mode: str,
    ev_start_node: str,
    station_name: str,
    charge_mode: int,
    distance_km: float,
    cost_inr: float,
    co2_kg: float,
    wait_min: float,
    driver_mode: str,
    is_emergency: bool,
    timestamp: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> int:
    """Insert one routed EV trip and return its row id."""
    init_db(db_path)
    with _db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO trip_logs (
                timestamp, hour, mode, ev_start_node, station_name,
                charge_mode, distance_km, cost_inr, co2_kg, wait_min,
                driver_mode, is_emergency
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp or _timestamp(),
                int(hour),
                str(mode),
                str(ev_start_node),
                str(station_name),
                int(charge_mode),
                float(distance_km),
                float(cost_inr),
                float(co2_kg),
                float(wait_min),
                str(driver_mode),
                1 if is_emergency else 0,
            ),
        )
        return int(cursor.lastrowid)


def log_snapshot(
    hour: int,
    mode: str,
    avg_nci: float,
    tariff_inr: float,
    solar_factor: float,
    transformer_load_pct: float,
    overload_count: int,
    v2g_active_kw: float,
    timestamp: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> int:
    """Insert one hourly grid/CEF snapshot and return its row id."""
    init_db(db_path)
    with _db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO sim_snapshots (
                timestamp, hour, mode, avg_nci, tariff_inr, solar_factor,
                transformer_load_pct, overload_count, v2g_active_kw
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp or _timestamp(),
                int(hour),
                str(mode),
                float(avg_nci),
                float(tariff_inr),
                float(solar_factor),
                float(transformer_load_pct),
                int(overload_count),
                float(v2g_active_kw),
            ),
        )
        return int(cursor.lastrowid)


def get_recent_trips(
    limit: int = 20,
    db_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Return the most recent ``limit`` trips as dictionaries."""
    init_db(db_path)
    with _db_session(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM trip_logs ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
    return [dict(row) for row in rows]


def get_summary_stats(db_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Aggregate trip totals plus baseline vs. AI comparison metrics."""
    init_db(db_path)
    with _db_session(db_path) as conn:
        trip_rows = conn.execute("""
            SELECT
                mode,
                COUNT(*) AS trips,
                COALESCE(SUM(co2_kg), 0.0) AS co2_kg,
                COALESCE(SUM(cost_inr), 0.0) AS cost_inr,
                COALESCE(SUM(wait_min), 0.0) AS wait_min,
                SUM(CASE WHEN charge_mode = 3 THEN 1 ELSE 0 END) AS v2g_sessions
            FROM trip_logs
            GROUP BY mode
        """).fetchall()
        snapshot_row = conn.execute("""
            SELECT
                COALESCE(SUM(overload_count), 0) AS overload_events,
                COALESCE(SUM(v2g_active_kw), 0.0) AS v2g_total_kw
            FROM sim_snapshots
        """).fetchone()

    by_mode = {str(row["mode"]): dict(row) for row in trip_rows}
    ai = by_mode.get("ai", {"trips": 0, "co2_kg": 0.0, "cost_inr": 0.0, "wait_min": 0.0, "v2g_sessions": 0})
    baseline = by_mode.get("baseline", {"trips": 0, "co2_kg": 0.0, "cost_inr": 0.0, "wait_min": 0.0, "v2g_sessions": 0})

    total_trips = int(ai["trips"]) + int(baseline["trips"])
    total_co2 = float(ai["co2_kg"]) + float(baseline["co2_kg"])
    total_cost = float(ai["cost_inr"]) + float(baseline["cost_inr"])
    total_wait = float(ai["wait_min"]) + float(baseline["wait_min"])

    # Compare per-trip averages so uneven AI/baseline trip counts remain fair.
    ai_avg_co2 = float(ai["co2_kg"]) / max(1, int(ai["trips"]))
    base_avg_co2 = float(baseline["co2_kg"]) / max(1, int(baseline["trips"]))
    ai_avg_cost = float(ai["cost_inr"]) / max(1, int(ai["trips"]))
    base_avg_cost = float(baseline["cost_inr"]) / max(1, int(baseline["trips"]))

    co2_saved_pct = (
        100.0 * (base_avg_co2 - ai_avg_co2) / base_avg_co2
        if int(ai["trips"]) and int(baseline["trips"]) and base_avg_co2 > 0
        else 0.0
    )
    cost_saved_pct = (
        100.0 * (base_avg_cost - ai_avg_cost) / base_avg_cost
        if int(ai["trips"]) and int(baseline["trips"]) and base_avg_cost > 0
        else 0.0
    )
    compared_trips = min(int(ai["trips"]), int(baseline["trips"]))

    return {
        "total_trips": total_trips,
        "total_co2_kg": round(total_co2, 3),
        "total_cost_inr": round(total_cost, 2),
        "avg_wait_min": round(total_wait / total_trips, 2) if total_trips else 0.0,
        "ai_trips": int(ai["trips"]),
        "ai_co2_kg": round(float(ai["co2_kg"]), 3),
        "ai_cost_inr": round(float(ai["cost_inr"]), 2),
        "ai_avg_wait_min": round(float(ai["wait_min"]) / max(1, int(ai["trips"])), 2),
        "baseline_trips": int(baseline["trips"]),
        "baseline_co2_kg": round(float(baseline["co2_kg"]), 3),
        "baseline_cost_inr": round(float(baseline["cost_inr"]), 2),
        "baseline_avg_wait_min": round(float(baseline["wait_min"]) / max(1, int(baseline["trips"])), 2),
        "co2_saved_kg": round((base_avg_co2 - ai_avg_co2) * compared_trips, 3)
        if compared_trips else 0.0,
        "co2_saved_pct": round(co2_saved_pct, 2),
        "cost_saved_inr": round((base_avg_cost - ai_avg_cost) * compared_trips, 2)
        if compared_trips else 0.0,
        "cost_saved_pct": round(cost_saved_pct, 2),
        "overload_events": int(snapshot_row["overload_events"]),
        "v2g_sessions": int(ai["v2g_sessions"] or 0) + int(baseline["v2g_sessions"] or 0),
        "v2g_active_kw": round(float(snapshot_row["v2g_total_kw"]), 2),
    }


if __name__ == "__main__":
    path = init_db()
    print(f"Initialized SQLite database at {path}")
    print(get_summary_stats())
