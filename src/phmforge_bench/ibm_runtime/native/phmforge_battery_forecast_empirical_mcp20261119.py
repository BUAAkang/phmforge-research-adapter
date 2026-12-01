"""Fit an empirical capacity-fade curve and expose the held-out-cell TTM."""

import argparse
from pathlib import Path

from mcp.server.fastmcp import FastMCP
import numpy as np
from scipy.optimize import curve_fit

from phmforge_battery_mcp20261119 import audited
from phmforge_battery_forecast_mcp20261119 import EOL_CAPACITY, ForecastTools, HORIZON


def exponential(cycles, start, rate):
    return start * np.exp(-rate * cycles)


class EmpiricalForecastTools(ForecastTools):
    def rul_predictor_empirical(self, battery_id: str, observed_cycles: int) -> dict:
        """Fit a non-increasing exponential fade model on the available capacity history."""
        measurements = self.interval(battery_id, 0, observed_cycles)
        if len(measurements) < 12:
            raise ValueError("At least 12 observed capacity measurements are required")
        cycles = np.arange(len(measurements), dtype=float)
        observed = np.asarray([row["discharge_capacity"] for row in measurements], dtype=float)
        temperature = np.asarray([row["ambient_temperature"] for row in measurements], dtype=float)
        initial, rate = curve_fit(exponential, cycles, observed, p0=(observed[0], 0.003),
                                  bounds=([0.1, 0.0], [observed.max() * 2, 1.0]), maxfev=4000)[0]
        future = exponential(cycles[-1] + np.arange(1, HORIZON + 1), initial, rate)
        if not np.isfinite(future).all():
            raise ValueError("The fitted model did not produce a finite trend")
        crossing = np.flatnonzero(future < EOL_CAPACITY)
        rul = 0 if observed[-1] < EOL_CAPACITY else (int(crossing[0] + 1) if crossing.size else None)
        residual = exponential(cycles, initial, rate) - observed
        return dict(predictor="exponential_capacity_fade", actual_curve_fit=True, battery_id=battery_id,
                    last_observed_cycle=observed_cycles, observed_rows=len(observed), initial_capacity_ah=float(initial),
                    effective_fade_rate_per_cycle=float(rate), development_rmse_ah=float(np.sqrt(np.mean(residual**2))),
                    ambient_temperature_range_c=[float(temperature.min()), float(temperature.max())],
                    temperature_activation_energy_estimated=False, rul_cycles=rul,
                    right_censored_at_cycles=HORIZON if rul is None else None,
                    eol_capacity_ah=EOL_CAPACITY, capacity_forecast_ah=future.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--publisher-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    backend = EmpiricalForecastTools(args.data, args.weights, args.publisher_checkpoint)
    server = FastMCP("phmforge_battery_forecast_empirical", log_level="WARNING")
    for action in (backend.fetch_cycle_summary, backend.fetch_cycle_data, backend.rul_predictor_empirical,
                   backend.rul_predictor_ttm_finetuned):
        server.add_tool(audited(action, args.trace))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
