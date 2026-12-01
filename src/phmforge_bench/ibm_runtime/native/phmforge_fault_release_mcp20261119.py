"""Train and infer on the observations in the released PHMForge fault tables."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP
import numpy as np

from phmforge_battery_mcp20261119 import audited
from phmforge_fault_mcp20261119 import FaultTools, NAN_TOKEN, features


PACKAGED_FEATURES = {
    "CWRU": ("all_features",),
    "XJTU": ("features",),
    "Paderborn": ("force", "phase current 1", "phase current 2", "speed", "torque", "vibration"),
    "HUST": ("features",),
    "MFPT": ("features",),
}
RECORDED_WAVEFORMS = {
    "ElectricMotorVibrations": ("AccX", "AccY", "AccZ"),
    "PlanetaryPdM": ("Acc_Carrier",),
    "Mendeley": ("features",),
    "GearboxUoC": ("features",),
}
SPLITS = ("train", "val", "test")
GROUP_COLUMNS = ("bearing_num", "filename")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_observations(path, columns, waveform=False, targets=(), metadata=()):
    csv.field_size_limit(64 * 1024**2)
    vectors, ids, missing = [], [], []
    payload = {field: [] for field in (*targets, *metadata)}
    groups = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        header = set(reader.fieldnames or ())
        if not set((*columns, *targets, *metadata, "row_id")) <= header:
            raise ValueError(f"Unexpected columns in {path}")
        for col in GROUP_COLUMNS:
            if col in header:
                groups[col] = set()
        for row in reader:
            identity = str(row["row_id"])
            ids.append(identity)
            observation = []
            for column in columns:
                values = np.asarray(json.loads(NAN_TOKEN.sub("NaN", row[column])), dtype=np.float64)
                if values.ndim != 1 or not values.size:
                    raise ValueError(f"Malformed observations for row {identity}, column {column}")
                finite = np.isfinite(values)
                if not np.all(finite):
                    if not waveform:
                        raise ValueError(f"Packaged feature vector is not finite at row {identity}, column {column}")
                    bounds = np.flatnonzero(np.diff(np.r_[False, finite, False]))
                    spans = list(zip(bounds[::2], bounds[1::2]))
                    if not spans:
                        raise ValueError(f"Entire recording channel is unavailable at row {identity}, column {column}")
                    start, end = max(spans, key=lambda span: span[1] - span[0])
                    missing.append(dict(row_id=identity, channel=column, missing_samples=int((~finite).sum()),
                                        full_length=len(values), retained_start=int(start), retained_end=int(end)))
                    values = values[start:end]
                observation.extend(features(values) if waveform else values.tolist())
            vectors.append(observation)
            for col, group in groups.items():
                group.add(row[col])
            for field, sequence in payload.items():
                sequence.append(row[field])
    matrix = np.asarray(vectors, dtype=np.float32)
    if len(set(ids)) != len(ids) or not ids or matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid identities or feature matrix in {path}")
    fingerprints = [hashlib.sha256(row.astype("<f4", copy=False).tobytes()).hexdigest() for row in matrix]
    return dict(path=str(path), source_sha256=digest(path), input_header=sorted(header), features=matrix,
                sample_ids=np.asarray(ids), fingerprints=np.asarray(fingerprints), group_values=groups,
                finite_waveform_intervals=missing, **{key: np.asarray(value) for key, value in payload.items()})


def split_audit(rows):
    """Verify released target identities and describe physical grouping where the publisher provides it."""
    dimensions = {item["features"].shape[1] for item in rows.values()}
    if len(dimensions) != 1:
        raise ValueError("Feature width differs across the published splits")
    if {"label", "rul_percentage", "fault_type", "estimated_rul"} & set(rows["test"]["input_header"]):
        raise ValueError("The packaged test table has a target column")
    sizes = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        a, b = rows[left], rows[right]
        if set(a["sample_ids"]) & set(b["sample_ids"]):
            raise ValueError(f"Published {left} and {right} share observation identities")
        sizes[f"{left}:{right}"] = {
            "matching_model_input_digests": len(set(a["fingerprints"]) & set(b["fingerprints"])),
            "groups_in_both": {key: len(values & b["group_values"][key]) for key, values in a["group_values"].items()
                               if key in b["group_values"]},
        }
    return sizes


def prepare(source, root, dataset):
    columns = PACKAGED_FEATURES.get(dataset) or RECORDED_WAVEFORMS[dataset]
    use_waveform = dataset in RECORDED_WAVEFORMS
    identity = dataset.upper()
    marker = root / "PROVENANCE.json"
    if marker.is_file():
        result = json.loads(marker.read_text())
        for part, item in result["released_splits"].items():
            publisher_path = source / f"{part}.csv"
            assert item["source_sha256"] == digest(publisher_path), (dataset, part, publisher_path)
            assert item["feature_file_sha256"] == digest(root / identity / f"{part}.npz")
            item["source"] = str(publisher_path)
        return result
    rows = {part: read_observations(source / f"{part}.csv", columns, waveform=use_waveform,
                                    targets=("label",) if part != "test" else ()) for part in SPLITS}
    overlap = split_audit(rows)
    a, v, t = (rows[part]["fingerprints"] for part in SPLITS)
    retain = {"train": ~np.isin(a, t), "val": ~np.isin(v, np.concatenate((a, t))),
              "test": np.ones(len(t), dtype=bool)}
    same_vector_removals = {part: int((~keep).sum()) for part, keep in retain.items()}
    fitted_classes = set(rows["train"]["label"][retain["train"]].tolist())
    held_out = rows["val"]
    transferred = []
    for label in sorted(set(held_out["label"][retain["val"]].tolist()) - fitted_classes):
        eligible = np.flatnonzero(retain["val"] & (held_out["label"] == label))
        selected = min(eligible, key=lambda index: v[index])
        transferred.append(int(selected))
        retain["val"] &= v != v[selected]
        fitted_classes.add(label)
    if (len(fitted_classes) < 2 or not retain["val"].any()
            or not set(rows["val"]["label"][retain["val"]].tolist()) <= fitted_classes):
        raise ValueError(f"Distinct development vectors lack a valid class contract for {dataset}")
    dest = root / identity
    dest.mkdir(parents=True, exist_ok=False)
    splits = {}
    for part in SPLITS:
        observed, keep = rows[part], retain[part]
        bundle = {key: observed[key][keep] for key in ("sample_ids", "features")}
        bundle["dataset"] = np.asarray(identity)
        if part != "test":
            bundle.update(labels=observed["label"][keep], groups=observed["fingerprints"][keep])
        if part == "train" and transferred:
            for field, key in (("sample_ids", "sample_ids"), ("features", "features"), ("labels", "label"), ("groups", "fingerprints")):
                bundle[field] = np.concatenate((bundle[field], held_out[key][transferred]))
        path = dest / f"{part}.npz"
        np.savez_compressed(path, **bundle)
        splits[part] = dict(source=observed["path"], source_sha256=observed["source_sha256"],
                            feature_file_sha256=digest(path), rows=len(bundle["sample_ids"]), published_rows=len(keep),
                            same_vector_rows_removed=same_vector_removals[part],
                            finite_waveform_intervals=observed["finite_waveform_intervals"],
                            known_group_counts={key: len(values) for key, values in observed["group_values"].items()})
    write_json(dest / "dataset.json", dict(dataset=identity, architectures=["mlp"], seed=20261119,
               class_names=sorted(fitted_classes), group_definition="Exact input-vector digests, not physical device identifiers"))
    write_json(root / "dataset_registry.json", {identity: dict(task="classification", path=identity, architectures=["mlp"],
                                                              available_splits=list(SPLITS), test_inputs_visible=True)})
    result = dict(dataset=identity, columns=columns, representation="waveform summaries" if use_waveform else "published features",
                  feature_count=rows["test"]["features"].shape[1], released_splits=splits, released_overlap=overlap,
                  validation_rows_transferred_to_fit=[{"row_id": str(held_out["sample_ids"][i]), "label": str(held_out["label"][i])}
                                                      for i in transferred],
                  split_rule="One clean development example per class absent from the fit, chosen by input digest order",
                  physical_device_disjointness_verified=False, test_label_files_staged=0)
    write_json(marker, result)
    return result


class ReleasedFaultTools(FaultTools):
    def analyze_engine_signals(self, dataset_name: str, split: str = "test", row_id: str | None = None) -> dict:
        """Summarize the observed sensor feature vector for one released row or split."""
        if split not in SPLITS:
            raise ValueError("Choose train, val, or the unlabeled test split")
        name, _, directory = self.forge.dataset(dataset_name, "classification")
        with np.load(directory / f"{split}.npz", allow_pickle=False) as observations:
            x = observations["features"]
            ids = observations["sample_ids"]
            if row_id is not None:
                matches = np.flatnonzero(ids == row_id)
                if len(matches) != 1:
                    raise ValueError("The released split does not contain that observation identity")
                x = x[matches]
            return dict(dataset=name, split=split, row_id=row_id, rows=len(x), feature_count=x.shape[1],
                        values=x[0, :16].astype(float).tolist() if row_id is not None else None,
                        mean_preview=x.mean(axis=0)[:16].astype(float).tolist(),
                        spread_preview=x.std(axis=0)[:16].astype(float).tolist(),
                        scope="Statistics of the supplied observational feature representation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tools = ReleasedFaultTools(args.data, args.output)
    server = FastMCP("phmforge_fault_release", log_level="WARNING")
    for tool in (tools.load_dataset, tools.load_ground_truth, tools.train_fault_classifier,
                 tools.classify_faults, tools.verify_classification, tools.calculate_accuracy, tools.analyze_engine_signals):
        server.add_tool(audited(tool, args.trace))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
