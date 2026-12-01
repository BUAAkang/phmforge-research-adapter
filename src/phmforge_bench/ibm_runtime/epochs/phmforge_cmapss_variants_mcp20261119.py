"""Real RUL and signal tools for the dataset packaged with a PHMForge scenario."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from mcp.server.fastmcp import FastMCP
import numpy as np

from phmforge_battery_mcp20261119 import audited
from real_rul_model import read_series
from verified_phmforge import VerifiedForge


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(source, root, dataset, config_path):
    """Stage the published observation files and an engine-disjoint fit/development split."""
    directory = root / dataset
    subset = dataset.removeprefix("CMAPSS_")
    samples = {}
    for split in ("train", "test"):
        original = source / f"{split}_{subset}.txt"
        samples[split] = {"released_path": str(original), "sha256": digest(original)}
    marker = root / "PROVENANCE.json"
    if marker.is_file():
        saved = json.loads(marker.read_text())
        assert saved["dataset"] == dataset
        for split, expected in samples.items():
            assert expected["sha256"] == saved["splits"][split]["sha256"] == digest(directory / f"{split}.txt")
            expected["units"] = saved["splits"][split]["units"]
        assert digest(directory / "training_config.json") == saved["training_config_sha256"]
        return {**saved, "splits": samples}

    directory.mkdir(parents=True, exist_ok=False)
    unit_ids = {}
    for split, details in samples.items():
        path = directory / f"{split}.txt"
        shutil.copyfile(details["released_path"], path)
        assert details["sha256"] == digest(path)
        unit_ids[split] = np.unique(read_series(path)[:, 0]).astype(int).tolist()
        details["units"] = len(unit_ids[split])
    config = json.loads(config_path.read_text())
    if subset == "FD001":
        assert sorted(config["train_engine_ids"] + config["validation_engine_ids"]) == unit_ids["train"]
    else:
        ranked = sorted(unit_ids["train"], key=lambda unit: hashlib.sha256(f"{dataset}:20261119:{unit}".encode()).digest())
        holdout = max(1, len(ranked) // 5)
        config.update(train_engine_ids=sorted(ranked[holdout:]), validation_engine_ids=sorted(ranked[:holdout]))
    assert not set(config["train_engine_ids"]) & set(config["validation_engine_ids"])
    (directory / "training_config.json").write_text(json.dumps(config, indent=2) + "\n")
    (root / "dataset_registry.json").write_text(json.dumps({dataset: {
        "task": "rul", "path": dataset, "architectures": ["mlp", "lstm", "transformer"],
        "available_splits": ["train", "val", "test"], "test_inputs_visible": True,
    }}) + "\n")
    metadata = dict(dataset=dataset, splits=samples, training_config_sha256=digest(directory / "training_config.json"),
                    fit_units=len(config["train_engine_ids"]), validation_units=len(config["validation_engine_ids"]),
                    test_label_files_staged=0)
    marker.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


class RulTools:
    def __init__(self, data, output):
        self.forge = VerifiedForge(data, output)
        self.output = output
        self.dataset, = self.forge.registry
        self.test_digest = digest(data / self.dataset / "test.txt")

    def load_dataset(self, dataset_name: str, split: str) -> dict:
        """Open the scenario's available train, val, or unlabeled test observation handle."""
        return self.forge.call("load_dataset", {"dataset_name": dataset_name, "split": split})

    def load_ground_truth(self, dataset_name: str, file: str) -> dict:
        """Open permitted train or val labels. Final test labels belong to the external scorer."""
        if file not in ("train", "val"):
            raise ValueError("Only train and val are available")
        return self.forge.call("load_ground_truth", {"dataset_name": dataset_name, "file": file})

    def train_rul_model(self, dataset: str, model_type: str = "mlp", epochs: int = 40) -> dict:
        """Fit a CPU MLP, LSTM, or transformer on released run-to-failure training trajectories. Use a positive integer epoch count per fit."""
        model_type = model_type.strip().lower()
        if (type(epochs) is not int or epochs < 1):
            raise ValueError("Use a positive integer epoch count for each training invocation")
        result = self.forge.call("train_rul_model", {"dataset": dataset, "model_type": model_type, "epochs": epochs})
        audit = result["training_audit"]
        if not audit["nonzero_gradient_steps"] or not audit["changed_parameter_tensors"]:
            raise ValueError("No real model update verified")
        keys = ("architecture", "epochs_executed", "optimizer_steps", "nonzero_gradient_steps",
                "changed_parameter_tensors", "selected_validation", "train_validation_engine_overlap")
        return {**result, "training_audit": {key: audit[key] for key in keys}}

    def predict_rul(self, model_path: str, test_data: str, unit_id: int = 0) -> dict:
        """Predict with a fitted model. Select unit_id=0 to produce an all-observation artifact."""
        result = self.forge.call("predict_rul", {"model_path": model_path, "test_data": test_data, "unit_id": unit_id})
        rows = result.pop("predictions")
        if result["input_sha256"] == self.test_digest and unit_id == 0:
            handle = Path(result["artifact"]).name
            with (self.output / "submission_handles.jsonl").open("a") as stream:
                stream.write(json.dumps({"name": handle, "input_sha256": self.test_digest}) + "\n")
            result["prediction_artifact"] = handle
        return {**result, "row_count": len(rows), "preview": sorted(rows, key=lambda row: row["predicted_rul"])[:5]}

    def verify_ground_truth(self, predictions: str, ground_truth: str) -> dict:
        """Validate identities and calculate errors using paired development artifacts."""
        return self.forge.call("verify_ground_truth", {"predictions": predictions, "ground_truth": ground_truth})

    def calculate_mae(self, predictions: str, ground_truth: str) -> dict:
        """Compute mean absolute error from explicitly supplied numeric arrays."""
        return self.forge.call("calculate_mae", {"predictions": predictions, "ground_truth": ground_truth})

    def calculate_rmse(self, predictions: str, ground_truth: str) -> dict:
        """Compute root mean square error from explicitly supplied numeric arrays."""
        return self.forge.call("calculate_rmse", {"predictions": predictions, "ground_truth": ground_truth})

    def analyze_engine_signals(self, dataset_name: str, split: str, unit_id: int, sensor: int) -> dict:
        """Summarize one of the 21 released sensor trajectories for a specified engine."""
        cycles, values = self.signal(dataset_name, split, unit_id, sensor)
        return {"unit_id": unit_id, "sensor": sensor, "cycles": len(cycles), "first": float(values[0]),
                "last": float(values[-1]), "mean": float(values.mean()), "std": float(values.std()),
                "minimum": float(values.min()), "maximum": float(values.max())}

    def detect_degradation_trend(self, dataset_name: str, split: str, unit_id: int, sensor: int) -> dict:
        """Measure the linear trend per cycle in a released sensor trajectory."""
        cycles, values = self.signal(dataset_name, split, unit_id, sensor)
        if len(cycles) < 2:
            raise ValueError("Two or more cycle observations are required")
        slope, offset = np.polyfit(cycles, values, 1)
        return {"unit_id": unit_id, "sensor": sensor, "cycles": len(cycles), "slope_per_cycle": float(slope),
                "intercept": float(offset), "scope": "Observed trend; no physical degradation cause inferred."}

    def signal(self, dataset_name, split, unit_id, sensor):
        if dataset_name != self.dataset or split not in ("train", "test") or not 1 <= sensor <= 21:
            raise ValueError("Choose the available dataset, train/test, and a sensor numbered 1–21")
        raw = read_series(self.forge.root / self.dataset / f"{split}.txt")
        rows = raw[raw[:, 0] == unit_id]
        if not len(rows):
            raise ValueError("Unit is absent from the selected observation split")
        return rows[:, 1], rows[:, 4 + sensor]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tools = RulTools(args.data, args.output)
    server = FastMCP("phmforge_cmapss_variants", log_level="WARNING")
    for action in (tools.load_dataset, tools.load_ground_truth, tools.train_rul_model, tools.predict_rul,
                   tools.verify_ground_truth, tools.calculate_mae, tools.calculate_rmse,
                   tools.analyze_engine_signals, tools.detect_degradation_trend):
        server.add_tool(audited(action, args.trace))
    server.run(transport="stdio")


from fit_frontend import loaded_training_module
loaded_training_module(__file__)

if __name__ == "__main__":
    main()
