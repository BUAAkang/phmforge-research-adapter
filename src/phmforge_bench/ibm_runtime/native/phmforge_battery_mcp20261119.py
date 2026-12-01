"""Computational MCP backend for the released PHMForge NASA battery data."""

import argparse
import csv
from functools import wraps
import json
import math
from pathlib import Path
import time

from mcp.server.fastmcp import FastMCP


RATED_CAPACITY = 1.86
EOL_CAPACITY = 1.4
MEASUREMENTS = (
    "discharge_capacity", "ambient_temperature", "max_temperature",
    "avg_temperature", "min_voltage", "duration_seconds",
)


def stage(soh_pct, capacity):
    if soh_pct > 91:
        return "HEALTHY"
    if soh_pct > 83:
        return "EARLY_DEGRADATION"
    if capacity > EOL_CAPACITY:
        return "ACCELERATED_DEGRADATION"
    return "EOL"


class BatteryData:
    def __init__(self, directory):
        self.cells = {}
        for path in sorted(directory.glob("B*.csv")):
            records = {}
            with path.open(newline="") as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames != ["discharge_cycle", *MEASUREMENTS]:
                    raise ValueError(f"Unexpected measurement columns in {path.name}")
                for raw in reader:
                    cycle = int(raw["discharge_cycle"])
                    if cycle != len(records):
                        raise ValueError(f"Noncontiguous discharge cycles in {path.name}")
                    values = {column: float(raw[column]) for column in MEASUREMENTS}
                    if any(not math.isfinite(value) for value in values.values()):
                        raise ValueError(f"Nonfinite measurements in {path.name}")
                    records[cycle] = {"discharge_cycle": cycle, **values}
            if not records:
                raise ValueError(f"Empty measurement prefix in {path.name}")
            self.cells[path.stem] = records
        if not self.cells:
            raise ValueError("No released cell data")

    def interval(self, battery_id, start_cycle, end_cycle):
        if battery_id not in self.cells:
            raise ValueError("Cell data is unavailable in this task")
        records = self.cells[battery_id]
        if not 0 <= start_cycle <= end_cycle < len(records):
            raise ValueError(f"Requested cycles are outside the released range 0–{len(records) - 1}")
        return [records[cycle] for cycle in range(start_cycle, end_cycle + 1)]

    def fetch_cycle_summary(self, battery_id: str, start_cycle: int, end_cycle: int) -> dict:
        """Summarize inclusive discharge cycles, returning measurements at both endpoints and means."""
        rows = self.interval(battery_id, start_cycle, end_cycle)
        return {
            "battery_id": battery_id, "start_cycle": start_cycle, "end_cycle": end_cycle,
            "cycle_count": len(rows), "first": rows[0], "last": rows[-1],
            "mean": {key: math.fsum(row[key] for row in rows) / len(rows) for key in MEASUREMENTS},
        }

    def fetch_cycle_data(self, battery_id: str, start_cycle: int, end_cycle: int) -> dict:
        """Read per-discharge measured capacity, temperature, voltage and duration for an inclusive interval."""
        if end_cycle - start_cycle >= 50:
            raise ValueError("Request at most 50 consecutive cycles per read")
        return {"battery_id": battery_id, "cycles": self.interval(battery_id, start_cycle, end_cycle)}

    def capacity_soh_calculator(self, battery_id: str, start_cycle: int, end_cycle: int) -> dict:
        """Calculate endpoint capacity, SOH, stage and average endpoint capacity loss per cycle for an inclusive interval."""
        rows = self.interval(battery_id, start_cycle, end_cycle)
        first_capacity = rows[0]["discharge_capacity"]
        last_capacity = rows[-1]["discharge_capacity"]
        soh_pct = 100 * last_capacity / RATED_CAPACITY
        rate = None if start_cycle == end_cycle else (first_capacity - last_capacity) / (end_cycle - start_cycle)
        return {
            "battery_id": battery_id, "start_cycle": start_cycle, "end_cycle": end_cycle,
            "initial_capacity_ah": first_capacity, "current_capacity_ah": last_capacity,
            "rated_capacity_ah": RATED_CAPACITY, "soh_pct": soh_pct,
            "stage": stage(soh_pct, last_capacity), "capacity_loss_ah_per_cycle": rate,
        }

    def thermal_anomaly_checker(self, battery_id: str, start_cycle: int, end_cycle: int) -> dict:
        """Measure max-temperature change end minus start, and peak max temperature in the interval, in Celsius."""
        rows = self.interval(battery_id, start_cycle, end_cycle)
        first, last = (rows[i]["max_temperature"] for i in (0, -1))
        peak = max(rows, key=lambda row: row["max_temperature"])
        return {
            "battery_id": battery_id, "start_cycle": start_cycle, "end_cycle": end_cycle,
            "start_max_temperature_c": first, "end_max_temperature_c": last,
            "thermal_drift_c": last - first, "peak_max_temperature_c": peak["max_temperature"],
            "peak_cycle": peak["discharge_cycle"],
        }


def audited(function, trace):
    @wraps(function)
    def invoke(**arguments):
        before = time.monotonic()
        receipt = {"tool": function.__name__, "arguments": arguments, "ok": False}
        try:
            result = function(**arguments)
            receipt.update(ok=True, result=result)
            return result
        except ValueError as error:
            receipt["error"] = str(error)
            raise
        finally:
            receipt["elapsed_s"] = round(time.monotonic() - before, 6)
            with trace.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(receipt, ensure_ascii=False, allow_nan=False) + "\n")

    return invoke


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    args = parser.parse_args()
    data = BatteryData(args.data)
    server = FastMCP("phmforge_battery", log_level="WARNING")
    for tool in (data.fetch_cycle_summary, data.fetch_cycle_data, data.capacity_soh_calculator,
                 data.thermal_anomaly_checker):
        server.add_tool(audited(tool, args.trace))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
