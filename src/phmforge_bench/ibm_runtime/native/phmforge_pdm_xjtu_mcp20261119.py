"""Predict published estimated-RUL labels from XJTU observations and expose decision tools."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import uuid

import joblib
from mcp.server.fastmcp import FastMCP
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from phmforge_battery_mcp20261119 import audited
from phmforge_fault_release_mcp20261119 import digest, write_json
from phmforge_pdm_decision_mcp20261119 import DecisionTools, METHODS


DATASET = "XJTU"
UNIT = "published_estimated_rul_units"


def prepare(source, fault_root, root):
    """Join the released training targets by row and hold out whole known bearings for development."""
    fault = json.loads((fault_root / "PROVENANCE.json").read_text())
    sources = {}
    for split, item in fault["released_splits"].items():
        raw = source / f"{split}.csv"
        inputs = fault_root / DATASET / f"{split}.npz"
        assert digest(raw) == item["source_sha256"] and digest(inputs) == item["feature_file_sha256"]
        sources[split] = dict(path=str(raw), source_sha256=item["source_sha256"],
                              fault_features_sha256=item["feature_file_sha256"])
    marker = root / "PROVENANCE.json"
    if marker.is_file():
        result = json.loads(marker.read_text())
        for split, source_record in sources.items():
            saved = result["released_splits"][split]
            assert all(saved[key] == source_record[key] for key in ("source_sha256", "fault_features_sha256"))
        assert result["fault_root"] == str(fault_root)
        assert all(digest(root / f"{split}.npz") == saved["sha256"] for split, saved in result["model_splits"].items())
        return {**result, "released_splits": sources}
    csv.field_size_limit(64 * 1024**2)
    prepared = {}
    for split in ("train", "val"):
        with Path(sources[split]["path"]).open(newline="") as stream:
            targets = {row["row_id"]: (row["bearing_num"], float(row["estimated_rul"]))
                       for row in csv.DictReader(stream)}
        with np.load(fault_root / DATASET / f"{split}.npz", allow_pickle=False) as archive:
            ids, features = archive["sample_ids"], archive["features"]
        lookup = [targets[row] for row in ids.tolist()]
        groups = np.asarray([group for group, _ in lookup])
        values = np.asarray([target for _, target in lookup], dtype=np.float64)
        assert np.isfinite(values).all() and values.min() >= 0 and np.ptp(values) > 0
        prepared[split] = dict(sample_ids=ids, features=features, groups=groups, target=values)
    common = set(prepared["train"]["groups"]) & set(prepared["val"]["groups"])
    ordered = sorted(common, key=lambda value: hashlib.sha256(f"xjtu-proxy-20261119:{value}".encode()).digest())
    development_bearings = ordered[:max(1, len(ordered) // 5)]
    root.mkdir(parents=True, exist_ok=False)
    model_splits = {}
    for split, array in prepared.items():
        in_development = np.isin(array["groups"], development_bearings)
        keep = ~in_development if split == "train" else in_development
        path = root / f"{split}.npz"
        groups = sorted(set(array["groups"][keep].tolist()))
        assert len(groups) and keep.any()
        np.savez_compressed(path, **{key: value[keep] for key, value in array.items()})
        model_splits[split] = dict(rows=int(keep.sum()), bearing_ids=groups, sha256=digest(path))
    assert not set(model_splits["train"]["bearing_ids"]) & set(model_splits["val"]["bearing_ids"])
    with np.load(fault_root / DATASET / "test.npz", allow_pickle=False) as archive:
        assert not {"labels", "target", "groups", "bearing_num"} & set(archive.files)
        path = root / "test.npz"
        np.savez_compressed(path, sample_ids=archive["sample_ids"], features=archive["features"])
        model_splits["test"] = dict(rows=len(archive["sample_ids"]), sha256=digest(path))
    result = dict(dataset=DATASET, prediction_target="released estimated_rul field", unit=UNIT,
                  released_splits=sources, model_splits=model_splits, fault_root=str(fault_root),
                  physical_test_bearing_membership_available=False, test_label_files_staged=0)
    write_json(marker, result)
    return result


class XjtuProxyRul:
    def __init__(self, data, output):
        self.data, self.output = data, output
        self.report = json.loads((data / "PROVENANCE.json").read_text())
        self.output.mkdir(parents=True, exist_ok=True)
        self.checkpoint = None

    def load_dataset(self, dataset_name, split):
        if dataset_name != DATASET or split not in self.report["model_splits"]:
            raise ValueError("Select XJTU and a released observation split")
        path = self.data / f"{split}.npz"
        stored = self.report["model_splits"][split]
        assert digest(path) == stored["sha256"]
        return dict(dataset=DATASET, split=split, data_path=str(path), observations=stored["rows"],
                    evaluation_labels_available=False, prediction_unit=UNIT)

    def train_rul_model(self, dataset, model_type, epochs):
        if dataset != DATASET or self.checkpoint is not None:
            raise ValueError("The scenario has one released-target fit")
        with np.load(self.data / "train.npz", allow_pickle=False) as train, np.load(self.data / "val.npz", allow_pickle=False) as val:
            model = HistGradientBoostingRegressor(max_iter=64, learning_rate=0.08, max_leaf_nodes=31,
                                                  min_samples_leaf=25, early_stopping=False, random_state=20261119)
            with threadpool_limits(limits=2):
                model.fit(train["features"], train["target"])
                development = model.predict(val["features"])
            audit = dict(learner="HistGradientBoostingRegressor", fitted_boosting_iterations=int(model.n_iter_),
                         train_rows=len(train["target"]), validation_rows=len(development),
                         validation_mae=float(np.abs(development - val["target"]).mean()),
                         target_column="estimated_rul", independent_physical_test_split_verified=False)
        assert audit["fitted_boosting_iterations"] == 64
        self.checkpoint = self.output / "xjtu_estimated_rul.joblib"
        joblib.dump(model, self.checkpoint)
        audit["model_sha256"] = digest(self.checkpoint)
        write_json(self.output / "xjtu_training_audit.json", audit)
        return dict(model_path=str(self.checkpoint), training_audit=audit)

    def predict_rul(self, model_path, test_data, unit_id):
        path = Path(test_data)
        handles = {self.data / f"{split}.npz" for split in self.report["model_splits"]}
        if self.checkpoint is None or Path(model_path) != self.checkpoint or path not in handles or unit_id != 0:
            raise ValueError("Use the fitted checkpoint and an all-observation split handle")
        model = joblib.load(self.checkpoint)
        with np.load(path, allow_pickle=False) as inputs, threadpool_limits(limits=2):
            ids = inputs["sample_ids"].tolist()
            values = np.maximum(0.0, model.predict(inputs["features"]))
        assert len(ids) == len(set(ids)) == len(values) and np.isfinite(values).all()
        output = self.output / f"predictions_{uuid.uuid4().hex[:12]}.json"
        observed = digest(path)
        rows = [dict(sample_id=i, predicted_rul=float(value)) for i, value in zip(ids, values)]
        write_json(output, dict(input_sha256=observed, model_sha256=digest(self.checkpoint), predictions=rows))
        return dict(artifact=str(output), input_sha256=observed, row_count=len(rows), unit=UNIT,
                    prediction_artifact=output.name, preview=rows[:5])


class XjtuDecisionTools(DecisionTools):
    def __init__(self, data, output):
        METHODS["xjtu_proxy"] = (XjtuProxyRul, "train_rul_model", "predict_rul", UNIT)
        super().__init__(data, output, DATASET, "xjtu_proxy")
        fault_root = data.parent / "released_fault" / "XJTU"
        self.fault = DecisionTools(fault_root, output / "fault_classifier", DATASET, "fault")

    def classify_faults(self, split: str = "test") -> dict:
        """Fit and run the separate XJTU publisher-fault classifier."""
        return self.fault.classify_faults(split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--required", nargs="+", required=True)
    args = parser.parse_args()
    tools = XjtuDecisionTools(args.data, args.output)
    server = FastMCP("phmforge_pdm_xjtu", log_level="WARNING")
    for name in args.required:
        server.add_tool(audited(getattr(tools, name), args.trace))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
