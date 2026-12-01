"""MCP for actual zero-shot and held-out-cell battery forecasting."""

import argparse
import hashlib
import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP
import numpy as np
import torch
from torch import nn
from tsfm_public import TinyTimeMixerForPrediction

from phmforge_battery_mcp20261119 import BatteryData, EOL_CAPACITY, audited
from real_rul_model import digest_state


CONTEXT = 512
HORIZON = 96
LSTM_WINDOW = 20
TRAINING_EPOCHS = 8
SEED = 20261119


def context(array):
    array = np.asarray(array[-CONTEXT:], dtype=np.float32)
    value = torch.zeros((CONTEXT, 1), dtype=torch.float32)
    mask = torch.zeros_like(value, dtype=torch.bool)
    value[-len(array):, 0] = torch.from_numpy(array)
    mask[-len(array):, 0] = True
    return value, mask


class CapacityLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.recurrent = nn.LSTM(1, 24, batch_first=True)
        self.forecast = nn.Linear(24, HORIZON)

    def forward(self, x):
        history = x[:, -LSTM_WINDOW:]
        anchor = history[:, -1:, :]
        _, (state, _) = self.recurrent(history - anchor)
        return self.forecast(state[0]).unsqueeze(-1) + anchor


def base_model(path):
    model = TinyTimeMixerForPrediction.from_pretrained(path, local_files_only=True)
    if model.config.context_length != CONTEXT or model.config.prediction_length != HORIZON:
        raise ValueError("The publisher checkpoint's context and horizon differ from the frozen contract")
    return model


def fit_forecasters(training_dir, excluded_cell, output, publisher_checkpoint):
    """Fit each network on deterministic NASA cell windows with the whole target cell excluded."""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    records = BatteryData(training_dir).cells
    if excluded_cell in records or len(records) < 2:
        raise ValueError("The entire target cell must be absent from training")
    inputs, masks, targets, target_masks = [], [], [], []
    windows = {}
    for cell, rows in records.items():
        capacities = [row["discharge_capacity"] for row in rows.values()]
        previous = len(inputs)
        for origin in range(LSTM_WINDOW - 1, len(capacities) - 8, 4):
            x, mask = context(capacities[:origin + 1])
            future = torch.tensor(capacities[origin + 1:origin + HORIZON + 1], dtype=torch.float32)
            padded = torch.zeros((HORIZON, 1), dtype=torch.float32)
            padded[:len(future), 0] = future
            present = torch.arange(HORIZON).unsqueeze(-1) < len(future)
            inputs.append(x)
            masks.append(mask)
            targets.append(padded)
            target_masks.append(present)
        windows[cell] = len(inputs) - previous
    x, m, y, target_mask = map(torch.stack, (inputs, masks, targets, target_masks))
    output.mkdir()
    report = {"algorithm": "masked future-capacity regression", "target_cell_excluded": excluded_cell,
              "training_cells": list(windows), "windows_per_training_cell": windows, "epochs": TRAINING_EPOCHS,
              "seed": SEED, "parameter_updates": {}, "future_target_cell_observations": 0}
    models = {"ttm_finetuned": base_model(publisher_checkpoint), "lstm": CapacityLSTM()}
    for name, model in models.items():
        initial = digest_state(model.state_dict())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4 if name == "ttm_finetuned" else 1e-3)
        updates, losses = 0, []
        model.train()
        for _ in range(TRAINING_EPOCHS):
            for idx in torch.randperm(len(x)).split(16):
                optimizer.zero_grad(set_to_none=True)
                values = model(x[idx], past_observed_mask=m[idx], return_dict=True).prediction_outputs if name == "ttm_finetuned" else model(x[idx])
                open_mask = target_mask[idx]
                loss = nn.functional.smooth_l1_loss(values[open_mask], y[idx][open_mask])
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                if not torch.isfinite(grad) or grad <= 0:
                    raise ValueError(f"No finite nonzero optimizer signal for {name}")
                optimizer.step()
                updates += 1
                losses.append(float(loss.detach()))
        state = model.state_dict()
        final = digest_state(state)
        if initial == final:
            raise ValueError(f"The {name} parameters did not update")
        checkpoint = output / f"{name}.pt"
        torch.save(state, checkpoint)
        report["parameter_updates"][name] = dict(nonzero_gradient_steps=updates, maximum_loss=max(losses),
                                                    last_batch_loss=losses[-1], before=initial, after=final,
                                                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    (output / "TRAINING_AUDIT.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


class ForecastTools(BatteryData):
    def __init__(self, data, weights, publisher_checkpoint):
        super().__init__(data)
        self.weights = weights
        self.publisher_checkpoint = publisher_checkpoint
        self.models = {}
        torch.set_num_threads(2)

    def forecast(self, battery_id, observed_cycles, name):
        rows = self.interval(battery_id, 0, observed_cycles)
        if len(rows) < LSTM_WINDOW:
            raise ValueError(f"At least {LSTM_WINDOW} observed cycles are required")
        if name not in self.models:
            model = base_model(self.publisher_checkpoint) if name.startswith("ttm") else CapacityLSTM()
            if name != "ttm_zero_shot":
                training = json.loads((self.weights / "TRAINING_AUDIT.json").read_text())
                if training["target_cell_excluded"] != battery_id or battery_id in training["training_cells"]:
                    raise ValueError("The checkpoint was not trained with this entire cell held out")
                checkpoint = self.weights / f"{name}.pt"
                digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                if digest != training["parameter_updates"][name]["checkpoint_sha256"]:
                    raise ValueError("Forecast checkpoint digest mismatch")
                model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
            self.models[name] = model.eval()
        model = self.models[name]
        x, m = context([row["discharge_capacity"] for row in rows])
        with torch.inference_mode():
            p = model(x[None], past_observed_mask=m[None], return_dict=True).prediction_outputs if name.startswith("ttm") else model(x[None])
        prediction = p[0, :, 0].tolist()
        if len(prediction) != HORIZON or not np.isfinite(prediction).all():
            raise ValueError("Invalid model output")
        rul = 0 if rows[-1]["discharge_capacity"] < EOL_CAPACITY else next((i for i, v in enumerate(prediction, 1)
                                                                            if v < EOL_CAPACITY), None)
        return {"battery_id": battery_id, "last_observed_cycle": observed_cycles, "predictor": name,
                "eol_capacity_ah": EOL_CAPACITY, "rul_cycles": rul, "right_censored_at_cycles": HORIZON if rul is None else None,
                "capacity_forecast_ah": prediction, "neural_forward_executed": True}

    def rul_predictor_ttm_zero_shot(self, battery_id: str, observed_cycles: int) -> dict:
        """Forecast using the pinned IBM pretrained TTM with no battery fine-tuning."""
        return self.forecast(battery_id, observed_cycles, "ttm_zero_shot")

    def rul_predictor_ttm_finetuned(self, battery_id: str, observed_cycles: int) -> dict:
        """Run TTM fine-tuned on the other cells; no target-cell future training values available."""
        return self.forecast(battery_id, observed_cycles, "ttm_finetuned")

    def rul_predictor_lstm(self, battery_id: str, observed_cycles: int) -> dict:
        """Run the CPU LSTM trained from scratch on the other cells."""
        return self.forecast(battery_id, observed_cycles, "lstm")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--publisher-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    tools = ForecastTools(args.data, args.weights, args.publisher_checkpoint)
    server = FastMCP("phmforge_battery_forecast", log_level="WARNING")
    for tool in (tools.fetch_cycle_summary, tools.fetch_cycle_data, tools.capacity_soh_calculator,
                 tools.thermal_anomaly_checker, tools.rul_predictor_ttm_zero_shot,
                 tools.rul_predictor_ttm_finetuned, tools.rul_predictor_lstm):
        server.add_tool(audited(tool, args.trace))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
