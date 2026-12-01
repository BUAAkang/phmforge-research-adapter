"""Causal rolling z-score detector for the released battery observations."""

import argparse
import math
from pathlib import Path
from statistics import stdev

from mcp.server.fastmcp import FastMCP

from phmforge_battery_mcp20261119 import BatteryData, audited


CHANNELS = ("discharge_capacity", "max_temperature", "avg_temperature", "min_voltage", "duration_seconds")


class BatteryDiagnostics(BatteryData):
    def anomaly_detector(self, battery_id: str, start_cycle: int, end_cycle: int,
                         rolling_window: int = 20, z_score_threshold: float = 3.0,
                         min_persistence: int = 3) -> dict:
        """Flag excursions from the preceding rolling window; debounce consecutive flagged cycles into events."""
        if not (2 <= rolling_window <= 168 and 1 <= min_persistence <= 168):
            raise ValueError("Specify a rolling window of 2–168 and persistence of 1–168 cycles")
        if not math.isfinite(z_score_threshold) or z_score_threshold <= 0:
            raise ValueError("The z-score threshold must be positive and finite")
        rows = self.interval(battery_id, start_cycle, end_cycle)
        events = []
        group = []
        for index in range(rolling_window, len(rows)):
            preceding = rows[index - rolling_window:index]
            scores = {}
            for key in CHANNELS:
                reference = [row[key] for row in preceding]
                center = math.fsum(reference) / rolling_window
                scale = stdev(reference)
                if scale > 0:
                    z = (rows[index][key] - center) / scale
                    if abs(z) >= z_score_threshold:
                        scores[key] = z
            if scores:
                group.append({"cycle": rows[index]["discharge_cycle"], "z_scores": scores})
            elif group:
                if len(group) >= min_persistence:
                    events.append(group)
                group = []
        if len(group) >= min_persistence:
            events.append(group)
        return {
            "battery_id": battery_id, "start_cycle": start_cycle, "end_cycle": end_cycle,
            "rolling_window": rolling_window, "z_score_threshold": z_score_threshold,
            "min_persistence": min_persistence, "eligible_cycles": max(0, len(rows) - rolling_window),
            "has_anomalies": bool(events), "anomaly_count": len(events), "events": events,
            "scope": "Statistical excursions in the five measured features; physical causes are not identified by this test.",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    args = parser.parse_args()
    data = BatteryDiagnostics(args.data)
    server = FastMCP("phmforge_battery_diagnostics", log_level="WARNING")
    for tool in (data.fetch_cycle_summary, data.fetch_cycle_data, data.capacity_soh_calculator,
                 data.thermal_anomaly_checker, data.anomaly_detector):
        server.add_tool(audited(tool, args.trace))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
