"""Forecast from released battery prefixes and report measured fleet health."""

import argparse
import json
from pathlib import Path
import sys

from mcp.server.fastmcp import FastMCP
import numpy as np
import torch

from phmforge_battery_forecast_empirical_mcp20261119 import EmpiricalForecastTools
from phmforge_battery_forecast_mcp20261119 import ForecastTools
from phmforge_battery_mcp20261119 import EOL_CAPACITY, RATED_CAPACITY, audited


CHRONOS_SAMPLES = 128
CHRONOS_SEED = 20261119


class FleetTools(EmpiricalForecastTools):
    def __init__(self, data, weight_index, ttm_checkpoint, chronos_root):
        super().__init__(data, None, ttm_checkpoint)
        self.data = data
        self.weight_index = json.loads(weight_index.read_text()) if weight_index else {}
        self.forecasters = {}
        self.chronos_root = chronos_root
        self.chronos = None
        self.chronos_forecasts = {}

    def forecast(self, battery_id, observed_cycles, name):
        self.interval(battery_id, 0, observed_cycles)
        if battery_id not in self.weight_index or observed_cycles != self.weight_index[battery_id]["current_cycle"]:
            raise ValueError("A held-cell checkpoint is available only at the requested task time")
        if battery_id not in self.forecasters:
            weights = Path(self.weight_index[battery_id]["checkpoint_dir"])
            self.forecasters[battery_id] = ForecastTools(self.data, weights, self.publisher_checkpoint)
        return self.forecasters[battery_id].forecast(battery_id, observed_cycles, name)

    def rul_predictor_chronos(self, battery_id: str, observed_cycles: int) -> dict:
        """Run Amazon Chronos on the observed capacity and sample a model-based RUL interval."""
        rows = self.interval(battery_id, 0, observed_cycles)
        if len(rows) < 20:
            raise ValueError("At least 20 observed capacity measurements are required")
        key = (battery_id, observed_cycles)
        if key in self.chronos_forecasts:
            return self.chronos_forecasts[key]
        if self.chronos is None:
            sys.path.insert(0, str(self.chronos_root / "vendor"))
            from chronos import ChronosPipeline

            self.chronos = ChronosPipeline.from_pretrained(
                self.chronos_root / "checkpoint", device_map="cpu", torch_dtype=torch.float32, local_files_only=True
            )
        capacity = torch.tensor([row["discharge_capacity"] for row in rows], dtype=torch.float32)
        horizon = self.chronos.model_prediction_length
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(CHRONOS_SEED)
            paths = self.chronos.predict(capacity, prediction_length=horizon, num_samples=CHRONOS_SAMPLES)[0].numpy()
        if paths.shape != (CHRONOS_SAMPLES, horizon) or not np.isfinite(paths).all():
            raise ValueError("Invalid Chronos sampled trajectory shape or values")
        if capacity[-1] < EOL_CAPACITY:
            crossing = np.zeros(CHRONOS_SAMPLES, dtype=int)
        else:
            cycle = np.arange(1, horizon + 1)
            crossing = np.where(paths < EOL_CAPACITY, cycle, horizon + 1).min(axis=1)
        bounds = np.quantile(crossing, [0.025, 0.5, 0.975], method="inverted_cdf").astype(int)
        lower, median, upper = [int(x) if x <= horizon else None for x in bounds]
        result = dict(battery_id=battery_id, last_observed_cycle=observed_cycles, predictor="chronos_t5_tiny",
                      neural_forward_executed=True, gradient_steps=0, sample_count=CHRONOS_SAMPLES,
                      sample_seed=CHRONOS_SEED, forecast_horizon_cycles=horizon, eol_capacity_ah=EOL_CAPACITY,
                      rul_cycles=median, right_censored_at_cycles=horizon if median is None else None,
                      predictive_interval_cycles={"lower_2_5pct": lower, "upper_97_5pct": upper,
                                                  "censor_time": horizon, "calibrated_on_target": False},
                      crossing_fraction=float(np.mean(crossing <= horizon)),
                      capacity_forecast_ah=np.median(paths, axis=0).tolist())
        self.chronos_forecasts[key] = result
        return result

    def generate_health_report(self, observed_cycles: int) -> dict:
        """Compare fleet measurements at the given cycle and summarize the evidence for safety review."""
        report = {}
        for cell in self.cells:
            rows = self.interval(cell, 0, observed_cycles)
            last = rows[-1]
            report[cell] = dict(observed_cycles=len(rows), capacity_ah=last["discharge_capacity"],
                                soh_pct=100 * last["discharge_capacity"] / RATED_CAPACITY,
                                capacity_change_ah=last["discharge_capacity"] - rows[0]["discharge_capacity"],
                                discharge_duration_s=last["duration_seconds"],
                                interval_max_temperature_c=max(row["max_temperature"] for row in rows),
                                current_max_temperature_c=last["max_temperature"],
                                current_ambient_temperature_c=last["ambient_temperature"],
                                minimum_voltage_v=last["min_voltage"])
        return {"last_observed_cycle": observed_cycles, "cells": report,
                "by_lowest_capacity": sorted(report, key=lambda cell: report[cell]["capacity_ah"]),
                "by_shortest_discharge": sorted(report, key=lambda cell: report[cell]["discharge_duration_s"]),
                "by_highest_current_temperature": sorted(report, key=lambda cell: -report[cell]["current_max_temperature_c"]),
                "thermal_runaway_probability": None,
                "evidence_limit": "Measured discharge indicators are available. No abuse-test labels or calibrated thermal-runaway risk model are provided."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--weights-index", type=Path)
    parser.add_argument("--publisher-checkpoint", type=Path)
    parser.add_argument("--chronos-root", type=Path)
    parser.add_argument("--required", nargs="+", required=True,
                        choices=("rul_predictor_ttm_finetuned", "rul_predictor_lstm", "rul_predictor_chronos",
                                 "rul_predictor_empirical", "generate_health_report"))
    args = parser.parse_args()
    tools = FleetTools(args.data, args.weights_index, args.publisher_checkpoint, args.chronos_root)
    server = FastMCP("phmforge_battery_fleet", log_level="WARNING")
    for action in ("fetch_cycle_summary", "fetch_cycle_data", *args.required):
        server.add_tool(audited(getattr(tools, action), args.trace))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
