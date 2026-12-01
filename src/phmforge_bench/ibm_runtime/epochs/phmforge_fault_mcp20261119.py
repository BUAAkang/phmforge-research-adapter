"""Bind real recorded-waveform fault classification to PHMForge MCP tools."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from mcp.server.fastmcp import FastMCP

from phmforge_battery_mcp20261119 import audited
from verified_phmforge import VerifiedForge


WAVEFORMS = {
    "RotorBrokenBar": ("Vib_acpe", "Vib_acpi", "Vib_axial", "Vib_base", "Vib_carc"),
    "ElectricMotorVibrations": ("AccX", "AccY", "AccZ"),
    "GearboxUoC": ("features",),
}
NAN_TOKEN = re.compile(r"\bnan\b")


def features(signal):
    if signal.ndim != 1 or len(signal) < 8 or not np.isfinite(signal).all():
        raise ValueError("A finite measured waveform of at least eight samples is required")
    center = float(signal.mean())
    residual = signal - center
    scale = float(residual.std())
    scaled = residual / max(scale, 1e-12)
    spectrum = np.square(np.abs(np.fft.rfft(residual * np.hanning(len(signal)))))
    total = max(float(spectrum.sum()), 1e-20)
    band_power = [float(band.sum()) / total for band in np.array_split(spectrum, 8)]
    return [center, scale, np.sqrt(np.mean(signal**2)), np.max(np.abs(signal)), np.mean(np.abs(residual)),
            np.mean(scaled**3), np.mean(scaled**4), float(np.argmax(spectrum)) / len(signal), *band_power]


def prepare(source, root, dataset):
    """Materialize observed signal features with labels only on train and val."""
    csv.field_size_limit(64 * 1024**2)
    columns = WAVEFORMS[dataset]
    name = dataset.upper()
    inputs = root / name
    inputs.mkdir(parents=True)
    metadata = {}
    sample_ids = {}
    fingerprints = {}
    values = {}
    for split in ("train", "val", "test"):
        path = source / f"{split}.csv"
        labeled = split != "test"
        matrix, labels, ids, hashes, retained_intervals = [], [], [], [], []
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            if not set(columns) <= set(reader.fieldnames or []) or ("label" in reader.fieldnames) != labeled:
                raise ValueError(f"Invalid column/label scope for the {split} split")
            for row in reader:
                waveforms = []
                for column in columns:
                    raw = np.asarray(json.loads(NAN_TOKEN.sub("NaN", row[column])), dtype=np.float64)
                    finite = np.isfinite(raw)
                    if not finite.all():
                        cuts = np.flatnonzero(np.diff(np.r_[False, finite, False]))
                        intervals = list(zip(cuts[::2], cuts[1::2]))
                        if not intervals:
                            raise ValueError(f"No measured samples for row {row['row_id']} channel {column}")
                        start, end = max(intervals, key=lambda interval: interval[1] - interval[0])
                        retained_intervals.append(dict(row_id=row["row_id"], channel=column, raw_samples=len(raw),
                                                       missing_samples=int((~finite).sum()), interval=[int(start), int(end)]))
                        raw = raw[start:end]
                    waveforms.append(raw)
                matrix.append([v for signal in waveforms for v in features(signal)])
                ids.append(str(row["row_id"]))
                digest = hashlib.sha256()
                for signal in waveforms:
                    digest.update(len(signal).to_bytes(8, "little"))
                    digest.update(signal.astype("<f8").tobytes())
                hashes.append(digest.hexdigest())
                if labeled:
                    labels.append(row["label"])
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"Missing or duplicate row identities in {split}")
        sample_ids[split], fingerprints[split] = set(ids), set(hashes)
        values[split] = set(labels)
        packed = {"sample_ids": np.asarray(ids), "features": np.asarray(matrix, dtype=np.float32), "dataset": np.asarray(name)}
        if labeled:
            packed.update(labels=np.asarray(labels), groups=np.asarray(hashes))
        target = inputs / f"{split}.npz"
        np.savez_compressed(target, **packed)
        with path.open("rb") as stream:
            metadata[split] = {"rows": len(ids), "source": str(path),
                               "source_sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                               "feature_file_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                               "finite_intervals_retained": retained_intervals}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if sample_ids[left] & sample_ids[right] or fingerprints[left] & fingerprints[right]:
            raise ValueError(f"Shared row identities or exact recordings across {left} and {right}")
    if not values["val"] <= values["train"] or len(values["train"]) < 2:
        raise ValueError("Training split does not support the observed development classes")
    dataset_info = dict(dataset=name, architectures=["mlp"], seed=20261119, class_names=sorted(values["train"]),
                        group_definition="Exact multichannel waveform fingerprints. Physical motor identity is unavailable.")
    (inputs / "dataset.json").write_text(json.dumps(dataset_info))
    registry = {name: dict(task="classification", path=name, architectures=["mlp"],
                           available_splits=["train", "val", "test"], test_inputs_visible=True)}
    (root / "dataset_registry.json").write_text(json.dumps(registry))
    return dict(dataset=name, channels=columns, released_splits=metadata, exact_cross_split_duplicates=0,
                physical_device_disjointness_verified=False)


class FaultTools:
    def __init__(self, data, output):
        self.forge = VerifiedForge(data, output)
        self.test = next(data.glob("*/test.npz"))
        self.output = output

    def load_dataset(self, dataset_name: str, split: str = "train") -> dict:
        """Get a train, val, or unlabeled test handle for the dataset in the task."""
        return self.forge.call("load_dataset", {"dataset_name": dataset_name, "split": split})

    def load_ground_truth(self, dataset_name: str, file: str = "val") -> dict:
        """Get the trusted class labels for the explicitly released train or val split."""
        if file not in ("train", "val"):
            raise ValueError("No test labels are exposed")
        return self.forge.call("load_ground_truth", {"dataset_name": dataset_name, "file": file})

    def train_fault_classifier(self, dataset: str, model_type: str = "mlp", epochs: int = 30) -> dict:
        """Actually train an MLP using measured training signals; Use model_type=mlp and a positive integer epoch count per fit."""
        model_type = model_type.strip().lower()
        if (type(epochs) is not int or epochs < 1):
            raise ValueError("Use a positive integer epoch count for each training invocation")
        response = self.forge.call("train_fault_classifier", {"dataset": dataset, "model_type": model_type, "epochs": epochs})
        training = response.pop("training_audit")
        if not training["nonzero_gradient_steps"] or not training["changed_parameter_tensors"]:
            raise ValueError("The fit did not update the model's parameters")
        counts = ("epochs_executed", "optimizer_steps", "nonzero_gradient_steps", "changed_parameter_tensors",
                  "selected_validation_accuracy", "selected_epoch", "train_rows", "validation_rows")
        return {**response, "training_audit": {key: training[key] for key in counts}}

    def classify_faults(self, model_path: str, test_data: str, unit_id: int = 0) -> dict:
        """Classify all rows in the supplied observation split. Pass unit_id=0 and submit the all-test prediction_artifact."""
        if unit_id != 0:
            raise ValueError("Use unit_id=0 to classify every observation row")
        result = self.forge.call("classify_faults", {"model_path": model_path, "test_data": test_data, "unit_id": unit_id})
        predictions = result.pop("predictions")
        with self.test.open("rb") as stream:
            test_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if result["input_sha256"] == test_digest:
            handle = Path(result["artifact"]).name
            result["prediction_artifact"] = handle
            with (self.output / "submission_handles.jsonl").open("a") as stream:
                stream.write(json.dumps({"name": handle, "input_sha256": test_digest}) + "\n")
        return {**result, "row_count": len(predictions)}

    def verify_classification(self, predictions: str, ground_truth: str) -> dict:
        """Match identities and evaluate the predicted versus known development classes."""
        return self.forge.call("verify_classification", {"predictions": predictions, "ground_truth": ground_truth})

    def calculate_accuracy(self, predictions: list[str], ground_truth: list[str]) -> dict:
        """Calculate the accuracy for aligned user-supplied class arrays."""
        return self.forge.call("calculate_accuracy", {"predictions": predictions, "ground_truth": ground_truth})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tools = FaultTools(args.data, args.output)
    server = FastMCP("phmforge_fault", log_level="WARNING")
    for tool in (tools.load_dataset, tools.load_ground_truth, tools.train_fault_classifier,
                 tools.classify_faults, tools.verify_classification, tools.calculate_accuracy):
        server.add_tool(audited(tool, args.trace))
    server.run(transport="stdio")


from fit_frontend import loaded_training_module
loaded_training_module(__file__)

if __name__ == "__main__":
    main()
