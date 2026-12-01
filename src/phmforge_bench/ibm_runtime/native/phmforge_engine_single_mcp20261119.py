"""Run real EngineMT-QA signal and annotation tools for single-record tasks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import joblib
from mcp.server.fastmcp import FastMCP
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from phmforge_battery_mcp20261119 import audited


ARCHIVE = Path(os.environ.get("PHMFORGE_AUTHOR_ARCHIVE", "author-archive"))
UPSTREAM_REVISION = "ea2051a15512212976c22c1a075ec549c7d48eef"
COMPONENTS = ("Fan", "LPC", "HPC", "HPT", "LPT")
SUPERVISION = "source/shared_public/datasets/ENGINE_QA_HEALTH"


def read_json(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_ids(value):
    ids = [value] if isinstance(value, str) else value
    return [str(item) for item in ids or [] if str(item).isdecimal()]


def features(raw):
    if raw.shape != (600, 33) or not np.isfinite(raw).all():
        raise ValueError("Expected a finite EngineMT-QA 600×33 record")
    return np.concatenate([raw.mean(0), raw.std(0), raw.min(0), raw.max(0), raw[0], raw[-1]]).astype(np.float32)


def prepare_shared(root, published):
    """Fit the three annotation heads from verified training records only."""
    complete = root / "PROVENANCE.json"
    if complete.is_file():
        frozen = read_json(complete)
        assert digest(root / "model.joblib") == frozen["model_sha256"]
        return frozen
    receipt = read_json(ARCHIVE / "ARCHIVE_VERIFIED.json")
    archive_manifest = ARCHIVE / receipt["manifest_filename"]
    assert receipt["status"] == "verified" and digest(archive_manifest) == receipt["manifest_sha256"]
    members = {item["path"]: item for item in read_json(archive_manifest)["files"]}

    def verified(member):
        entry, path = members[member], ARCHIVE / member
        assert path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"], member
        return path

    source_rows = published["published_engine_cases"]
    reserved = {sid for row in source_rows for sid in source_ids(row["upstream_engine_records"])}
    cases = {row["task_id"]: row for row in read_json(verified("CAMPAIGN_CONFIG.json"))["cases"]}
    assert len(cases) == 18
    temp = root.with_name(root.name + f".preparing-{os.getpid()}")
    temp.mkdir(parents=True, exist_ok=False)
    training_path = verified(f"{SUPERVISION}/train.npz")
    development_path = verified(f"{SUPERVISION}/val.npz")
    supervision_path = verified(f"{SUPERVISION}/supervision.json")
    supervision = read_json(supervision_path)
    with np.load(training_path, allow_pickle=False) as train, np.load(development_path, allow_pickle=False) as dev:
        x, val_x = train["features"], dev["features"]
        fit_ids, val_ids = train["sample_ids"].astype(str).tolist(), dev["sample_ids"].astype(str).tolist()
        assert x.shape == (1600, 198) and val_x.shape == (400, 198)
        assert np.isfinite(x).all() and np.isfinite(val_x).all()
        assert set(fit_ids).isdisjoint(val_ids) and set(train["groups"].tolist()).isdisjoint(dev["groups"].tolist())
        assert {key.removeprefix("engine_qa_") for key in [*fit_ids, *val_ids]}.isdisjoint(reserved)
        assert all(supervision[key]["bits"] == expected and supervision[key]["part"] == "train"
                   for key, expected in zip(fit_ids, train["labels"].astype(str).tolist()))
        assert all(supervision[key]["bits"] == expected and supervision[key]["part"] == "val"
                   for key, expected in zip(val_ids, dev["labels"].astype(str).tolist()))

    settings = dict(n_estimators=100, max_features=1.0, min_samples_leaf=1, n_jobs=2, random_state=2026110105)
    interrupted = os.environ.get("PHM_ENGINE_INTERRUPTED_MODEL")
    recovered = None
    if interrupted:
        path = Path(interrupted)
        if path.parent.parent != root.parent or not path.parent.name.startswith(root.name + ".preparing-"):
            raise ValueError("A recovery checkpoint must belong to an interrupted engine preparation")
        assert digest(path) == os.environ["PHM_ENGINE_INTERRUPTED_MODEL_SHA256"]
        recovered = joblib.load(path)
        assert set(recovered) == {"bits", "health_state", "timing_causes"}
    estimators, audits = {}, {}
    for head in ("bits", "health_state", "timing_causes"):
        targets = [supervision[key][head] for key in fit_ids]
        check = [supervision[key][head] for key in val_ids]
        fit_mask = np.asarray([value is not None for value in targets])
        val_mask = np.asarray([value is not None for value in check])
        fit_y, val_y = (np.asarray([v for v in seq if v is not None]) for seq in (targets, check))
        if head == "bits":
            fit_y, val_y = (np.asarray([[int(bit) for bit in row] for row in seq]) for seq in (fit_y, val_y))
        model = recovered[head] if recovered is not None else ExtraTreesClassifier(**settings).fit(x[fit_mask], fit_y)
        assert {key: model.get_params()[key] for key in settings} == settings
        assert len(model.estimators_) == settings["n_estimators"]
        accuracy = float(model.score(val_x[val_mask], val_y))
        estimators[head] = model
        audits[head] = {"fit_count": 1, "fit_records": int(fit_mask.sum()), "dev_records": int(val_mask.sum()),
                        "dev_exact_accuracy": accuracy}

    model_path = temp / "model.joblib"
    if interrupted:
        shutil.copy2(interrupted, model_path)
    else:
        joblib.dump(estimators, model_path, compress=3)
    bindings = {}
    for row in source_rows:
        name = row["scenario_id"]
        if name not in cases:
            continue
        case = cases[name]
        sid, = source_ids(row["upstream_engine_records"])
        assert sid == case["source_id"], name
        record = verified(f"source/held/outputs/engine_signals_all/{sid}.npy")
        observation = verified(f"{case['cohort']}/restored/ENGINE_QA_HEALTH/data/test.npz")
        raw = np.load(record, allow_pickle=False)
        with np.load(observation, allow_pickle=False) as staging:
            assert "labels" not in staging and len(staging["sample_ids"]) == 1
            archived_sequence = staging["sequences"][0]
            np.testing.assert_array_equal(archived_sequence, raw.astype(archived_sequence.dtype))
            np.testing.assert_array_equal(staging["features"][0], features(raw))
        saved = temp / f"{name}.npy"
        shutil.copy2(record, saved)
        bindings[name] = {"source_record_id": sid, "raw_record_sha256": digest(saved),
                          "archived_features_sha256": digest(observation), "raw_dtype": str(raw.dtype),
                          "archived_dtype": str(archived_sequence.dtype), "exact_derived_features": True}
    assert set(bindings) == set(cases)
    provenance = dict(model_sha256=digest(model_path), source_archive=str(ARCHIVE),
                      source_manifest_sha256=receipt["manifest_sha256"], upstream_revision=UPSTREAM_REVISION,
                      training_sha256=digest(training_path), development_sha256=digest(development_path),
                      training_supervision_sha256=digest(supervision_path), source_record_exclusions=len(reserved),
                      excluded_source_records_sorted=sorted(reserved, key=int), fit_parameters=settings,
                      heads=audits, bindings=bindings, target_label_files_copied=0,
                      checkpoint_recovered_without_new_fit=interrupted,
                      physical_channel_mapping_verified=False, physical_engine_grouping_verified=False)
    save(temp / "PROVENANCE.json", provenance)
    temp.rename(root)
    return provenance


class EngineTools:
    def __init__(self, data, source):
        context = read_json(data / "context.json")
        self.sid = context["source_record_id"]
        raw_path = data / "observation.npy"
        if digest(raw_path) != context["raw_record_sha256"]:
            raise ValueError("Engine observation hash mismatch")
        self.raw = np.load(raw_path, allow_pickle=False)
        self.feature_vector = features(self.raw)[None]
        model_path = source / "model.joblib"
        if digest(model_path) != context["model_sha256"]:
            raise ValueError("Annotation model hash mismatch")
        self.models = joblib.load(model_path)

    def analyze_engine_signals(self, channels: list[int] | None = None) -> dict:
        """Compute measured statistics on the archived source's anonymous sensor columns, indexed 0–32."""
        if channels is None:
            channels = list(range(self.raw.shape[1]))
        if not channels or len(channels) != len(set(channels)) or min(channels) < 0 or max(channels) >= self.raw.shape[1]:
            raise ValueError("Choose distinct channel numbers from 0 to 32")
        data = self.feature_vector[0].reshape(6, 33)
        keys = ("mean", "std", "min", "max", "first", "last")
        return {"source_record_id": self.sid, "samples": int(self.raw.shape[0]),
                "channels": [{"channel_index": column, **{key: float(data[i, column]) for i, key in enumerate(keys)}}
                             for column in channels],
                "scope": "Published N-CMAPSS-derived observations; physical sensor-name mapping is unavailable."}

    def assess_component_health(self) -> dict:
        """Run trained models for EngineMT-QA component and overall health annotations."""
        bits = self.models["bits"].predict(self.feature_vector)[0]
        state = str(self.models["health_state"].predict(self.feature_vector)[0])
        return {"source_record_id": self.sid, "actual_model_forward": True,
                "components": {name: ("Fault" if bit else "Healthy") for name, bit in zip(COMPONENTS, bits)},
                "faulty_components": [name for name, bit in zip(COMPONENTS, bits) if bit],
                "overall_health_state": state,
                "scope": "Supervised publisher-annotation prediction; no physical fault or airworthiness certification."}

    def diagnose_timing_issues(self) -> dict:
        """Run the trained timing-annotation classifier on this source record."""
        label = str(self.models["timing_causes"].predict(self.feature_vector)[0])
        return {"source_record_id": self.sid, "actual_model_forward": True, "timing_cause_annotations": label.split("|"),
                "scope": "Publisher annotation inference; causal diagnosis has not been established."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--engine-source", type=Path, required=True)
    args = parser.parse_args()
    tools = EngineTools(args.data, args.engine_source)
    server = FastMCP("phmforge_engine_single", log_level="WARNING")
    for action in (tools.analyze_engine_signals, tools.assess_component_health, tools.diagnose_timing_issues):
        server.add_tool(audited(action, args.trace))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
