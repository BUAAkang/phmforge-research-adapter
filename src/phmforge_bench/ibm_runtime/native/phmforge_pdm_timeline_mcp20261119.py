"""Fit device-held-out predictors on the timelines released for two PHMForge scenarios."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import uuid

import joblib
from mcp.server.fastmcp import FastMCP
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from phmforge_battery_mcp20261119 import audited
from phmforge_fault_release_mcp20261119 import digest, read_observations, write_json
from phmforge_pdm_decision_mcp20261119 import METHODS, DecisionTools, required_values, valid_cost


HORIZON_HOURS = 168
MAX_FIT_ROWS = 50000
BOOSTING_ITERATIONS = 32
UNITS = {"Azure": "hours_to_next_release_failure_capped_168", "IMS": "file_indices_to_observed_recording_end"}


def azure_view(path, split):
    columns = ["row_id", "datetime", "machineID", "volt", "rotate", "pressure", "vibration", "age", "model"]
    if split == "train":
        columns.append("failure")
    data = pd.read_csv(path, usecols=columns, dtype={"row_id": str, "machineID": str})
    time = pd.to_datetime(data["datetime"], format="%Y-%m-%d %H:%M:%S")
    assert (time.dt.minute == 0).all() and (time.dt.second == 0).all()
    hours = (time.to_numpy(dtype="datetime64[h]")).astype(np.int64)
    model_numbers = data["model"].str.extract(r"^model(\d+)$", expand=False).astype(int)
    values = data[["volt", "rotate", "pressure", "vibration", "age"]].to_numpy(dtype=np.float32)
    view = dict(sample_ids=data["row_id"].to_numpy(dtype=str), groups=data["machineID"].to_numpy(dtype=str),
                order=hours, features=np.column_stack((values, model_numbers.to_numpy(dtype=np.float32))))
    if split == "train":
        assert set(data["failure"].unique()) <= {"regular", "comp1", "comp2", "comp3", "comp4"}
        view["observed_events"] = data["failure"].ne("regular").to_numpy()
    return view


def ims_view(path, split):
    observed = read_observations(path, ("features",), metadata=("dataset", "bearing_num", "file_idx"))
    groups = np.char.add(np.char.add(observed["dataset"], ":"), observed["bearing_num"])
    return dict(sample_ids=observed["sample_ids"], features=observed["features"], groups=groups,
                order=observed["file_idx"].astype(np.int64))


def fitted_view(dataset, view):
    groups, order = view["groups"], view["order"]
    targets = np.full(len(groups), np.nan)
    histories = {}
    for group in sorted(set(groups.tolist())):
        indices = np.flatnonzero(groups == group)
        stamps = order[indices]
        latest = int(stamps.max())
        if dataset == "Azure":
            failures = np.unique(stamps[view["observed_events"][indices]])
            next_event = np.searchsorted(failures, stamps, side="right")
            deadline = np.r_[failures, latest + HORIZON_HOURS + 1][next_event]
            enough_follow_up = stamps + HORIZON_HOURS <= latest
            targets[indices[enough_follow_up]] = np.minimum(deadline - stamps, HORIZON_HOURS)[enough_follow_up]
            histories[group] = dict(last_observation=latest, labeled_event_hours=len(failures))
        else:
            targets[indices] = latest - stamps
            histories[group] = dict(last_observed_file_index=latest, observed_file_indices=len(set(stamps.tolist())))
    keep = np.isfinite(targets)
    assert keep.any() and targets[keep].min() >= 0 and np.ptp(targets[keep]) > 0
    values = {key: array[keep] for key, array in view.items() if key != "observed_events"}
    values["target"] = targets[keep]
    return values, histories, int((~keep).sum())


def prepare(source, root, dataset):
    parts = ("train", "val", "test")
    sources = {part: {"path": str(source / f"{part}.csv"), "sha256": digest(source / f"{part}.csv")} for part in parts}
    marker = root / "PROVENANCE.json"
    if marker.is_file():
        saved = json.loads(marker.read_text())
        assert saved["dataset"] == dataset and saved["released_splits"] == sources
        assert all(digest(root / f"{part}.npz") == saved["model_splits"][part]["sha256"] for part in parts)
        return saved
    read = azure_view if dataset == "Azure" else ims_view
    staging = root.with_name(f".{root.name}.preparing-{os.getpid()}")
    staging.mkdir(parents=True, exist_ok=False)
    model_splits, role_ids, role_groups = {}, {}, {}
    for part in parts:
        path = source / f"{part}.csv"
        with path.open() as stream:
            header = stream.readline().rstrip().split(",")
        if part == "test":
            assert not {"label", "failure", "failure_type", "target"} & set(header)
        arrays = read(path, part)
        source_rows = len(arrays["sample_ids"])
        role_ids[part] = set(arrays["sample_ids"].tolist())
        role_groups[part] = set(arrays["groups"].tolist())
        assert len(role_ids[part]) == source_rows and np.isfinite(arrays["features"]).all()
        if part == "train":
            arrays, histories, excluded = fitted_view(dataset, arrays)
        dest = staging / f"{part}.npz"
        np.savez_compressed(dest, **arrays)
        model_splits[part] = dict(rows=len(arrays["sample_ids"]), source_rows=source_rows,
                                  entry_groups=len(role_groups[part]), sha256=digest(dest))
    assert all(not role_ids[a] & role_ids[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test")))
    assets = sorted(role_groups["test"], key=lambda group: hashlib.sha256(f"phmforge:20261119:{group}".encode()).digest())
    assert set(assets) <= role_groups["train"]
    fold_count = 5 if dataset == "Azure" else len(assets)
    groups = {name: index % fold_count for index, name in enumerate(assets)}
    result = dict(dataset=dataset, target_unit=UNITS[dataset], released_splits=sources,
                  model_splits=model_splits, fold_by_device=groups, train_group_histories=histories,
                  train_rows_removed_for_incomplete_horizon=excluded, test_label_files_staged=0,
                  known_assets=len(assets), target_scope="release-derived timeline proxy")
    write_json(staging / "PROVENANCE.json", result)
    staging.rename(root)
    return result


class TimelineRul:
    def __init__(self, data, output):
        self.data, self.output = data, output
        self.report = json.loads((data / "PROVENANCE.json").read_text())
        self.output.mkdir(parents=True, exist_ok=True)
        self.checkpoint = None

    def load_dataset(self, dataset_name, split):
        if dataset_name != self.report["dataset"] or split not in self.report["model_splits"]:
            raise ValueError("Select the scenario dataset and a released split")
        path = self.data / f"{split}.npz"
        meta = self.report["model_splits"][split]
        assert digest(path) == meta["sha256"]
        return dict(dataset=dataset_name, split=split, data_path=str(path), observations=meta["rows"],
                    known_assets=meta["entry_groups"], prediction_unit=self.report["target_unit"],
                    evaluation_labels_available=False)

    def train_rul_model(self, dataset, model_type, epochs):
        self.load_dataset(dataset, "train")
        if self.checkpoint is not None:
            raise ValueError("A fitted timeline model is already available")
        folds, models, reports = self.report["fold_by_device"], {}, {}
        with np.load(self.data / "train.npz", allow_pickle=False) as train, threadpool_limits(limits=2):
            groups, values, times = train["groups"], train["features"], train["target"]
            for fold in sorted(set(folds.values())):
                held = sorted(name for name, n in folds.items() if n == fold)
                eligible = np.flatnonzero(~np.isin(groups, held))
                chosen = eligible[np.linspace(0, len(eligible)-1, min(len(eligible), MAX_FIT_ROWS), dtype=int)]
                assert chosen.size and not set(groups[chosen].tolist()) & set(held)
                model = HistGradientBoostingRegressor(max_iter=BOOSTING_ITERATIONS, learning_rate=0.08,
                    max_leaf_nodes=31, min_samples_leaf=25, early_stopping=False, random_state=20261119)
                model.fit(values[chosen], times[chosen])
                assert model.n_iter_ == BOOSTING_ITERATIONS
                models[fold] = model
                reports[fold] = dict(held_devices=held, fitted_devices=sorted(set(groups[chosen].tolist())),
                                     fitted_rows=len(chosen), boosting_iterations=int(model.n_iter_),
                                     row_ids_sha256=hashlib.sha256("\n".join(train["sample_ids"][chosen]).encode()).hexdigest())
        self.checkpoint = self.output / "timeline_model.joblib"
        joblib.dump(models, self.checkpoint, compress=3)
        result = dict(fitted_boosting_iterations=sum(item["boosting_iterations"] for item in reports.values()),
                      fitted_models=len(models), device_exclusion_verified=True, model_sha256=digest(self.checkpoint),
                      target_unit=self.report["target_unit"], folds=reports)
        write_json(self.output / "timeline_training_audit.json", result)
        return dict(model_path=str(self.checkpoint), training_audit=result)

    def predict_rul(self, model_path, test_data, unit_id):
        path = Path(test_data)
        if (self.checkpoint is None or Path(model_path) != self.checkpoint or unit_id != 0
                or path not in {self.data/f"{part}.npz" for part in self.report["model_splits"]}):
            raise ValueError("Use the fitted scope and a released all-observation handle")
        models, groups = joblib.load(self.checkpoint), self.report["fold_by_device"]
        with np.load(path, allow_pickle=False) as view, threadpool_limits(limits=2):
            ids, assets, order, features = [view[key] for key in ("sample_ids", "groups", "order", "features")]
            values = np.full(len(ids), np.nan)
            for fold, model in models.items():
                keep = np.isin(assets, [name for name, n in groups.items() if n == fold])
                if keep.any():
                    values[keep] = model.predict(features[keep])
        assert np.isfinite(values).all() and len(set(ids.tolist())) == len(ids)
        upper = HORIZON_HOURS if self.report["dataset"] == "Azure" else None
        values = np.clip(values, 0, upper)
        out = self.output / f"predictions_{uuid.uuid4().hex[:12]}.json"
        rows = [dict(sample_id=s, asset=g, observed_order=t, predicted_rul=v)
                for s,g,t,v in zip(ids.tolist(), assets.tolist(), order.tolist(), values.tolist())]
        observed = digest(path)
        write_json(out, dict(input_sha256=observed, model_sha256=digest(self.checkpoint), predictions=rows))
        return dict(artifact=str(out), input_sha256=observed, row_count=len(rows), prediction_artifact=out.name,
                    distinct_assets=len(set(assets.tolist())), unit=self.report["target_unit"], preview=rows[:5])


class TimelineDecisionTools(DecisionTools):
    def __init__(self, data, output, dataset):
        METHODS["timeline_proxy"] = (TimelineRul, "train_rul_model", "predict_rul", UNITS[dataset])
        super().__init__(data, output, dataset, "timeline_proxy")

    def optimize_maintenance_schedule(self, batch_sizes: list[int] | None = None,
                                      full_batch_unit_prices_usd: list[float] | None = None,
                                      setup_cost_usd: float | None = None,
                                      candidate_rul_threshold_hours: list[float] | None = None,
                                      reactive_cost_per_remaining_unit_usd: float | None = None) -> dict:
        """Compare explicit tariffs on the latest released observation for each asset."""
        missing = required_values(batch_sizes=batch_sizes, full_batch_unit_prices_usd=full_batch_unit_prices_usd,
                                  setup_cost_usd=setup_cost_usd, candidate_rul_threshold_hours=candidate_rul_threshold_hours,
                                  reactive_cost_per_remaining_unit_usd=reactive_cost_per_remaining_unit_usd)
        if missing:
            return {**missing, "known_assets": self.models.report["known_assets"]}
        if (not 1 <= len(batch_sizes) <= 100 or len(batch_sizes) != len(full_batch_unit_prices_usd)
                or len(set(batch_sizes)) != len(batch_sizes) or min(batch_sizes) < 1 or 1 not in batch_sizes
                or not 1 <= len(candidate_rul_threshold_hours) <= 100
                or any(not 0 <= threshold <= HORIZON_HOURS for threshold in candidate_rul_threshold_hours)):
            raise ValueError("Supply matched positive batch sizes and prices including size 1, and thresholds within the horizon")
        setup = valid_cost(setup_cost_usd)
        reactive = valid_cost(reactive_cost_per_remaining_unit_usd)
        prices = {n: valid_cost(cost) for n, cost in zip(batch_sizes, full_batch_unit_prices_usd)}
        self.infer(self.predict_name, "test")
        _, rows = self.predictions["test"]
        latest = {}
        for row in rows:
            old = latest.get(row["asset"])
            if old is None or (row["observed_order"], row["sample_id"]) > (old["observed_order"], old["sample_id"]):
                latest[row["asset"]] = row
        options = []
        for threshold in sorted(set(candidate_rul_threshold_hours)):
            units = sum(row["predicted_rul"] <= threshold for row in latest.values())
            for size in sorted(prices):
                full, extra = divmod(units, size)
                preventive = full*(size*prices[size]+setup) + extra*(prices[1]+setup)
                options.append(dict(threshold_hours=threshold, batch_size=size, planned_units=units,
                                    total_cost_usd=preventive+(len(latest)-units)*reactive))
        return dict(status="conditional", unique_assets=len(latest), evaluated_candidates=len(options),
                    optimal=min(options, key=lambda item: item["total_cost_usd"]),
                    tariff_scope="Full batches at supplied tier prices; residual units individually priced; deferred units at caller's reactive allowance.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=UNITS, required=True)
    parser.add_argument("--required", nargs="+", required=True)
    args = parser.parse_args()
    tools = TimelineDecisionTools(args.data, args.output, args.dataset)
    server = FastMCP("phmforge_pdm_timeline", log_level="WARNING")
    for name in args.required:
        server.add_tool(audited(getattr(tools, name), args.trace))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
