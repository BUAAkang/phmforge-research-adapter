"""EngineMT-QA trend, component, and conditional maintenance tools."""

import argparse
import hashlib
import math
import os
from pathlib import Path
import shutil

import joblib
from mcp.server.fastmcp import FastMCP
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from phmforge_battery_mcp20261119 import audited
from phmforge_engine_single_mcp20261119 import (
    ARCHIVE as SINGLE_ARCHIVE, COMPONENTS, SUPERVISION as SINGLE_DATA, UPSTREAM_REVISION,
    digest, read_json, save, source_ids,
)


ARCHIVE = Path(os.environ.get("PHMFORGE_AUTHOR_ARCHIVE", "author-archive"))
TREND_DATA = "source/shared_public/datasets/ENGINE_QA_TREND"


def archive_members(archive):
    receipt = read_json(archive / "ARCHIVE_VERIFIED.json")
    manifest_path = archive / receipt["manifest_filename"]
    assert receipt["status"] == "verified" and digest(manifest_path) == receipt["manifest_sha256"]
    members = {item["path"]: item for item in read_json(manifest_path)["files"]}

    def checked(name):
        path, entry = archive / name, members[name]
        assert path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"], name
        return path

    return checked, receipt["manifest_sha256"]


def prefix_features(prefixes):
    assert prefixes.ndim == 3 and prefixes.shape[1:] == (60, 33) and np.isfinite(prefixes).all()
    return np.concatenate([prefixes.mean(1), prefixes.std(1), prefixes.min(1), prefixes.max(1),
                           prefixes[:, 0], prefixes[:, -1]], axis=1).astype(np.float32)


def train_prefix_component_model(reserved):
    member, manifest_sha = archive_members(SINGLE_ARCHIVE)
    sequence_path = member(f"{SINGLE_DATA}/sequences.npz")
    train_path, val_path = (member(f"{SINGLE_DATA}/{split}.npz") for split in ("train", "val"))
    with np.load(sequence_path, allow_pickle=False) as source:
        seq_ids = source["sample_ids"].astype(str).tolist()
        assert len(seq_ids) == len(set(seq_ids)) == 2000
        index = {sid: i for i, sid in enumerate(seq_ids)}
        all_prefixes = source["sequences"][:, :60].astype(np.float64)
    x, y, parts = {}, {}, {}
    for split, path in (("train", train_path), ("val", val_path)):
        with np.load(path, allow_pickle=False) as obs:
            ids = obs["sample_ids"].astype(str).tolist()
            parts[split] = set(ids)
            assert {sid.removeprefix("engine_qa_") for sid in ids}.isdisjoint(reserved)
            x[split] = prefix_features(all_prefixes[[index[sid] for sid in ids]])
            y[split] = np.asarray([[int(bit) for bit in label] for label in obs["labels"].astype(str)])
    assert parts["train"].isdisjoint(parts["val"])
    estimator = ExtraTreesClassifier(n_estimators=100, max_features=1.0, n_jobs=2, random_state=20261119)
    estimator.fit(x["train"], y["train"])
    assert len(estimator.estimators_) == 100
    return estimator, dict(new_fits=1, fit_records=len(x["train"]), dev_records=len(x["val"]),
                           dev_joint_accuracy=float(estimator.score(x["val"], y["val"])),
                           archive_manifest_sha256=manifest_sha, sequences_sha256=digest(sequence_path),
                           train_sha256=digest(train_path), val_sha256=digest(val_path))


def prepare_shared(root, published_engine_cases):
    if (root / "PROVENANCE.json").is_file():
        return read_json(root / "PROVENANCE.json")
    member, manifest_sha = archive_members(ARCHIVE)
    settings = read_json(member("CAMPAIGN_CONFIG.json"))
    rows = {case["scenario_id"]: case for case in published_engine_cases}
    reserved = {sid for case in rows.values() for sid in source_ids(case["upstream_engine_records"])}
    aliases = {"prefix_" + hashlib.sha256(f"A316:{sid}".encode()).hexdigest()[:24] for sid in reserved}
    origins = read_json(member(f"{TREND_DATA}/tuple_members.json"))
    model_path = member("source/shared_reference/ordinary_extra_trees.joblib")
    training_path = member(f"{TREND_DATA}/train.npz")
    development_path = member(f"{TREND_DATA}/val.npz")
    with np.load(training_path, allow_pickle=False) as train, np.load(development_path, allow_pickle=False) as dev:
        train_ids, dev_ids = (data["sample_ids"].astype(str).tolist() for data in (train, dev))
        assert train["features"].shape == (5381, 1980) and dev["features"].shape == (1985, 1980)
        assert set(train_ids).isdisjoint(dev_ids) and set(train["groups"].tolist()).isdisjoint(dev["groups"].tolist())
        assert all(set(origins[sid]).isdisjoint(aliases) for sid in [*train_ids, *dev_ids])
        model = joblib.load(model_path)
        assert len(model.estimators_) == 500 and model.n_features_in_ == 1980
        dev_correct = int(np.count_nonzero(model.predict(dev["features"]).astype(str) == dev["labels"].astype(str)))
        assert dev_correct == 731
    temp = root.with_name(root.name + f".preparing-{os.getpid()}")
    temp.mkdir(parents=True, exist_ok=False)
    shutil.copy2(model_path, temp / "trend.joblib")
    bindings = {}
    for case in settings["cases"]:
        name, cohort = case["task_id"], case["cohort"]
        sources = source_ids(rows[name]["upstream_engine_records"])
        assert len(sources) == 10 and sources == case["source_ids"]
        raw_paths = [member(f"source/held/outputs/engine_signals_all/{sid}.npy") for sid in sources]
        records = [np.load(path, allow_pickle=False) for path in raw_paths]
        assert all(record.shape == (600, 33) for record in records)
        prefixes = np.stack([record[:60] for record in records])
        observed = member(f"{cohort}/evaluation_data/enginetrend316_{cohort}_initial/datasets/ENGINE_QA_TREND/test.npz")
        with np.load(observed, allow_pickle=False) as saved:
            assert "labels" not in saved and len(saved["sample_ids"]) == 1
            archived = saved["sequences"][0]
            np.testing.assert_array_equal(prefixes.reshape(600, 33).astype(archived.dtype), archived)
            np.testing.assert_array_equal(prefix_features(prefixes).reshape(-1), saved["features"][0])
        target = temp / f"{name}.npy"
        np.save(target, prefixes, allow_pickle=False)
        bindings[name] = dict(source_record_ids=sources, prefix_observation_sha256=digest(target),
                              raw_record_sha256s={sid: digest(path) for sid, path in zip(sources, raw_paths)},
                              archived_features_sha256=digest(observed), exact_derived_features=True)
    assert len(bindings) == 10
    component, component_audit = train_prefix_component_model(reserved)
    joblib.dump(component, temp / "components.joblib", compress=3)
    provenance = dict(source_archive=str(ARCHIVE), source_manifest_sha256=manifest_sha, upstream_revision=UPSTREAM_REVISION,
                      excluded_source_records=len(reserved), train_tuples=len(train_ids), development_tuples=len(dev_ids),
                      train_sha256=digest(training_path), development_sha256=digest(development_path),
                      trend_dev_correct=dev_correct, historical_model_new_fits=0, component_train_audit=component_audit,
                      models={name: digest(temp / name) for name in ("trend.joblib", "components.joblib")}, bindings=bindings,
                      physical_channel_mapping_verified=False, calibrated_failure_probability=False, target_labels_staged=0)
    save(temp / "PROVENANCE.json", provenance)
    temp.rename(root)
    return provenance


class TrendTools:
    def __init__(self, data, source):
        meta = read_json(data / "context.json")
        observed = data / "prefixes.npy"
        assert digest(observed) == meta["prefix_observation_sha256"]
        self.signals = np.load(observed, allow_pickle=False)
        assert self.signals.shape == (10, 60, 33)
        self.features = prefix_features(self.signals)
        self.ids = meta["source_record_ids"]
        for name, sha in meta["models"].items():
            assert digest(source / name) == sha
        self.trend = joblib.load(source / "trend.joblib")
        self.components = joblib.load(source / "components.joblib")

    def analyze_engine_signals(self, channels: list[int] | None = None) -> dict:
        """Read measured anonymous-channel summary values for the ten observation prefixes."""
        channels = [0, 1, 2] if channels is None else channels
        if not channels or len(channels) != len(set(channels)) or min(channels) < 0 or max(channels) >= 33:
            raise ValueError("Choose distinct channel numbers from 0 to 32")
        return {"source_record_ids": self.ids, "prefix_samples_per_record": 60,
                "channel_means": {str(ch): self.features[:, ch].astype(float).tolist() for ch in channels},
                "scope": "The columns are anonymous; no verified sensor names or physical units."}

    def detect_degradation_trend(self, channel: int = 0) -> dict:
        """Measure a signal trend and predict the publisher's condition and failure-range categories."""
        if not 0 <= channel < 33:
            raise ValueError("Choose a channel number from 0 to 32")
        slope = np.polyfit(np.arange(len(self.ids)), self.features[:, channel], 1)[0]
        label = str(self.trend.predict(self.features.reshape(1, -1))[0])
        condition, category = label.split("|", 1)
        return {"actual_model_forward": True, "channel": channel, "slope_per_record": float(slope),
                "qualitative_condition": condition, "failure_probability_range": category,
                "scope": "Publisher category prediction; the probability range is not a calibrated physical probability."}

    def assess_component_health(self) -> dict:
        """Run a trained component annotation classifier over each observed 60-sample prefix."""
        bits = self.components.predict(self.features)
        return {"actual_model_forward": True, "source_record_ids": self.ids,
                "per_record_faulty_components": [[name for name, bit in zip(COMPONENTS, row) if bit] for row in bits],
                "scope": "Predicted publisher components; does not authenticate a physical failure."}

    def optimize_maintenance_schedule(self, cycles: list[int], failure_probabilities: list[float],
                                      preventive_cost: float, unplanned_cost: float) -> dict:
        """Evaluate expected cost conditional on explicitly supplied probabilities and costs for the candidate cycles."""
        if (not cycles or len(cycles) != len(failure_probabilities) or len(set(cycles)) != len(cycles)
                or min(cycles) < 1 or not all(math.isfinite(p) and 0 <= p <= 1 for p in failure_probabilities)
                or not all(math.isfinite(c) and c >= 0 for c in (preventive_cost, unplanned_cost))):
            raise ValueError("Supply matched positive candidate cycles, valid probabilities, and nonnegative costs")
        outcomes = [dict(cycle=cycle, expected_cost=(1 - risk) * preventive_cost + risk * unplanned_cost)
                    for cycle, risk in zip(cycles, failure_probabilities)]
        return {"minimum_expected_cost": min(outcomes, key=lambda row: (row["expected_cost"], row["cycle"])),
                "candidate_costs": outcomes,
                "scope": "Conditional arithmetic with caller-supplied risk inputs; no source QA category is treated as calibrated risk."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--engine-source", type=Path, required=True)
    args = parser.parse_args()
    tools = TrendTools(args.data, args.engine_source)
    server = FastMCP("phmforge_engine_trend", log_level="WARNING")
    for action in (tools.analyze_engine_signals, tools.detect_degradation_trend, tools.assess_component_health,
                   tools.optimize_maintenance_schedule):
        server.add_tool(audited(action, args.trace))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
