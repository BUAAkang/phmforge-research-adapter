"""FEMTO percentage-RUL tools with cross-fitted, held-out bearings."""

import argparse
import hashlib
import json
from pathlib import Path
import uuid

from mcp.server.fastmcp import FastMCP
import numpy as np
import torch

from phmforge_battery_mcp20261119 import audited
from phmforge_fault_release_mcp20261119 import digest, read_observations, split_audit, SPLITS, write_json
from real_bearing_rul_model import fit, predict
from real_rul_model import RULNetwork


SEED = 20261119


def prepare(source, root):
    marker = root / "PROVENANCE.json"
    if marker.is_file():
        result = json.loads(marker.read_text())
        for part, item in result["released_splits"].items():
            path = source / f"{part}.csv"
            assert digest(path) == item["source_sha256"] and digest(root / f"{part}.npz") == item["feature_file_sha256"]
            item["source"] = str(path)
        return result
    rows = {part: read_observations(source / f"{part}.csv", ("features",),
                                    targets=("rul_percentage",) if part != "test" else (),
                                    metadata=("bearing_num", "file_idx")) for part in SPLITS}
    overlap = split_audit(rows)
    a, v, t = (rows[part]["fingerprints"] for part in SPLITS)
    retain = {"train": ~np.isin(a, t), "val": ~np.isin(v, np.concatenate((a, t))),
              "test": np.ones(len(t), dtype=bool)}
    root.mkdir(parents=True, exist_ok=False)
    splits, identities = {}, {}
    for part in SPLITS:
        row, keep = rows[part], retain[part]
        values = {key: row[key][keep] for key in ("features", "sample_ids", "bearing_num")}
        values["file_idx"] = row["file_idx"][keep].astype(np.int64)
        if (values["file_idx"] < 0).any() or not keep.any():
            raise ValueError("Invalid file indexes or no distinct rows in the available split")
        identities[part] = set(values["bearing_num"].tolist())
        if part != "test":
            target = row["rul_percentage"][keep].astype(np.float32)
            if not np.isfinite(target).all() or (target < 0).any() or (target > 1).any():
                raise ValueError("Published development RUL must be a finite fraction between 0 and 1")
            values["rul_fraction"] = target
        path = root / f"{part}.npz"
        np.savez_compressed(path, **values)
        splits[part] = dict(rows=int(keep.sum()), published_rows=len(keep), known_bearings=sorted(identities[part]),
                            source=row["path"], source_sha256=row["source_sha256"], feature_file_sha256=digest(path),
                            same_vector_rows_removed=int((~keep).sum()))
    folds = {}
    for target in sorted(set.union(*identities.values())):
        candidates = (identities["train"] & identities["val"]) - {target}
        ranked = sorted(candidates, key=lambda name: hashlib.sha256(f"{SEED}:{target}:{name}".encode()).digest())
        development = set(ranked[:max(1, len(ranked) // 5)])
        train = identities["train"] - development - {target}
        if not train or not development:
            raise ValueError(f"Insufficient bearing-level support for the {target} held-out fold")
        folds[target] = {"fit_bearings": sorted(train), "development_bearings": sorted(development)}
    result = dict(dataset="FEMTO", train_target_unit="fraction_of_life", submission_unit="percent_of_life",
                  released_splits=splits, released_overlap=overlap, folds=folds, test_label_files_staged=0,
                  guaranteed_group_scope="published bearing_num", test_bearing_labels_used_in_corresponding_fit=False)
    write_json(marker, result)
    return result


class FemtoTools:
    def __init__(self, data, output):
        self.data, self.output = data, output
        self.info = json.loads((data / "PROVENANCE.json").read_text())
        self.output.mkdir(parents=True, exist_ok=True)
        self.checkpoints = set()
        self.predicted = set()
        self.truth = set()

    def load_dataset(self, dataset_name: str, split: str = "train") -> dict:
        """Get a handle for the released FEMTO training, development, or unlabeled evaluation observations."""
        self.check_dataset(dataset_name, split)
        info = self.info["released_splits"][split]
        return dict(dataset="FEMTO", split=split, data_path=str(self.data / f"{split}.npz"), rows=info["rows"],
                    bearing_count=len(info["known_bearings"]), prediction_unit="percent_of_life")

    def load_ground_truth(self, dataset_name: str, file: str = "val") -> dict:
        """Make a metric handle for the supplied train or validation labels only."""
        self.check_dataset(dataset_name, file)
        if file == "test":
            raise ValueError("The external evaluator holds the official test targets")
        with np.load(self.data / f"{file}.npz", allow_pickle=False) as data:
            rows = {str(i): float(y) * 100 for i, y in zip(data["sample_ids"], data["rul_fraction"])}
        path = self.output / f"development_labels_{uuid.uuid4().hex[:12]}.json"
        write_json(path, rows)
        self.truth.add(path)
        return dict(artifact=str(path), split=file, rows=len(rows), unit="percent_of_life")

    def train_rul_model(self, dataset: str, model_type: str = "mlp", epochs: int = 12) -> dict:
        """Fit neural regressors independently of each target bearing and pick epochs on other bearings. Use model_type=mlp and a positive integer epoch count per fit."""
        self.check_dataset(dataset, "train")
        model_type = model_type.strip().lower()
        if model_type != "mlp" or (type(epochs) is not int or epochs < 1):
            raise ValueError("Choose mlp and a positive integer epoch count per fit")
        folder = self.output / f"femto_fit_{uuid.uuid4().hex[:12]}"
        folder.mkdir()
        its = {}
        models = {}
        config = {"cpu_threads": 2, "learning_rate": 0.001, "batch_size": 256}
        with np.load(self.data / "train.npz", allow_pickle=False) as train, np.load(self.data / "val.npz", allow_pickle=False) as val:
            x, y, train_groups = (train[key] for key in ("features", "rul_fraction", "bearing_num"))
            dx, dy, val_groups = (val[key] for key in ("features", "rul_fraction", "bearing_num"))
            for ordinal, (target, fold) in enumerate(self.info["folds"].items()):
                a, d = set(fold["fit_bearings"]), set(fold["development_bearings"])
                assert target not in a | d and not a & d
                keep, review = np.isin(train_groups, list(a)), np.isin(val_groups, list(d))
                checkpoint, _, audit = fit(x[keep], y[keep], "mlp", epochs, config, SEED + ordinal, (dx[review], dy[review]))
                if not audit["nonzero_gradient_steps"] or not audit["changed_parameter_tensors"]:
                    raise ValueError(f"No genuine fitted update for held-out bearing {target}")
                audit.update(target_unit="fraction_of_life", fit_bearings=sorted(a), development_bearings=sorted(d),
                             held_out_bearing=target, test_labels_accessed=False)
                its[target] = audit
                models[target] = checkpoint
        path = folder / "model.pt"
        torch.save(models, path)
        self.checkpoints.add(path)
        write_json(folder / "TRAINING_AUDIT.json", its)
        numeric = {key: sum(a[key] for a in its.values()) for key in ("optimizer_steps", "nonzero_gradient_steps", "changed_parameter_tensors")}
        return dict(model_path=str(path), training_audit={**numeric, "held_out_bearing_models": len(models),
                    "fit_development_bearing_overlap": 0, "test_labels_accessed": False,
                    "model_sha256": digest(path), "audit_file": str(folder / "TRAINING_AUDIT.json")})

    def predict_rul(self, model_path: str, test_data: str, unit_id: int = 0) -> dict:
        """Run the bearing-disjoint model for each source row. Use unit_id=0 for an all-row submission handle."""
        model = Path(model_path)
        data = Path(test_data)
        valid = {self.data / f"{part}.npz" for part in SPLITS}
        if model not in self.checkpoints or data not in valid or unit_id != 0:
            raise ValueError("Supply an episode model, released split handle, and unit_id=0")
        weights = torch.load(model, map_location="cpu", weights_only=True)
        with np.load(data, allow_pickle=False) as observed:
            x, groups, ids = (observed[key] for key in ("features", "bearing_num", "sample_ids"))
        estimates = np.full(len(x), np.nan)
        for group in sorted(set(groups.tolist())):
            keep = groups == group
            checkpoint = weights[group]
            network = RULNetwork(checkpoint["architecture"], 1, checkpoint["features"])
            network.load_state_dict(checkpoint["state_dict"])
            features = (x[keep] - checkpoint["mean"].numpy()) / checkpoint["std"].numpy()
            values = predict(network, torch.from_numpy(features.astype(np.float32)[:, None, :]), checkpoint["target_scale"])
            estimates[keep] = np.clip(values * 100, 0, 100)
        assert np.isfinite(estimates).all()
        rows = [dict(sample_id=str(i), predicted_rul=float(y)) for i, y in zip(ids, estimates)]
        path = self.output / f"predictions_{uuid.uuid4().hex[:12]}.json"
        details = dict(input_sha256=digest(data), model_sha256=digest(model), predictions=rows)
        write_json(path, details)
        self.predicted.add(path)
        result = dict(artifact=str(path), input_sha256=details["input_sha256"], row_count=len(rows), unit="percent_of_life")
        if data.stem == "test":
            with (self.output / "submission_handles.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(name=path.name, input_sha256=details["input_sha256"])) + "\n")
            result["prediction_artifact"] = path.name
        return result

    def verify_ground_truth(self, predictions: str, ground_truth: str) -> dict:
        """Score predictions against released labels for the same development identities."""
        p, y = Path(predictions), Path(ground_truth)
        if p not in self.predicted or y not in self.truth:
            raise ValueError("The metric requires prediction and development-label handles from this episode")
        lookup = json.loads(y.read_text())
        estimates = {row["sample_id"]: row["predicted_rul"] for row in json.loads(p.read_text())["predictions"]}
        if estimates.keys() != lookup.keys():
            raise ValueError("Predictions and released labels refer to different observation identities")
        delta = np.asarray([prediction - lookup[identity] for identity, prediction in estimates.items()])
        return dict(rows=len(delta), mae=float(np.abs(delta).mean()), rmse=float(np.sqrt(np.mean(delta**2))),
                    unit="percentage_points")

    def calculate_mae(self, predictions: str, ground_truth: str) -> dict:
        """Compute the mean absolute error for paired numeric vectors."""
        return dict(mae=float(np.abs(self.errors(predictions, ground_truth)).mean()))

    def calculate_rmse(self, predictions: str, ground_truth: str) -> dict:
        """Compute the root mean square error for paired numeric vectors."""
        return dict(rmse=float(np.sqrt(np.mean(self.errors(predictions, ground_truth)**2))))

    def analyze_engine_signals(self, dataset_name: str, split: str = "test", bearing_num: str | None = None) -> dict:
        """Summarize supplied vibration features for a bearing or observation split."""
        x, indexes = self.observations(dataset_name, split, bearing_num)
        return dict(rows=len(indexes), feature_count=x.shape[1], mean_preview=x.mean(0)[:12].astype(float).tolist(),
                    unit="publisher vibration features")

    def detect_degradation_trend(self, dataset_name: str, bearing_num: str, split: str = "test",
                                 feature_index: int = 0) -> dict:
        """Fit a slope against the released file order for a selected bearing feature."""
        x, indexes = self.observations(dataset_name, split, bearing_num)
        if not 0 <= feature_index < x.shape[1] or len(set(indexes.tolist())) < 2:
            raise ValueError("Choose an available feature with observations from multiple file indexes")
        slope = np.polyfit(indexes, x[:, feature_index], 1)[0]
        return dict(bearing_num=bearing_num, rows=len(indexes), feature_index=feature_index, slope_per_file_index=float(slope),
                    scope="Observed feature trend")

    def observations(self, dataset, split, bearing):
        self.check_dataset(dataset, split)
        with np.load(self.data / f"{split}.npz", allow_pickle=False) as inputs:
            keep = (inputs["bearing_num"] == bearing) if bearing is not None else slice(None)
            values, indexes = inputs["features"][keep], inputs["file_idx"][keep]
        if not len(indexes):
            raise ValueError("The split does not contain the requested bearing")
        return values, indexes

    @staticmethod
    def check_dataset(name, split):
        if name.upper() != "FEMTO" or split not in SPLITS:
            raise ValueError("Choose FEMTO and one of the published train, val, or test splits")

    @staticmethod
    def errors(p, y):
        a, b = (np.asarray(json.loads(value), dtype=float) for value in (p, y))
        if a.ndim != 1 or a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Supply equally sized, finite, nonempty numeric vectors")
        return a - b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tools = FemtoTools(args.data, args.output)
    server = FastMCP("phmforge_femto_release", log_level="WARNING")
    for tool in (tools.load_dataset, tools.load_ground_truth, tools.train_rul_model, tools.predict_rul,
                 tools.verify_ground_truth, tools.calculate_mae, tools.calculate_rmse,
                 tools.analyze_engine_signals, tools.detect_degradation_trend):
        server.add_tool(audited(tool, args.trace))
    server.run(transport="stdio")


from fit_frontend import loaded_training_module
loaded_training_module(__file__)

if __name__ == "__main__":
    main()
