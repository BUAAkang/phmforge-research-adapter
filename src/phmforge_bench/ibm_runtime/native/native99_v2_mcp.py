"""Stdio servers for the released anomaly definition and group-aware PHM observations."""
import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from phmforge_battery_mcp20261119 import BatteryData, audited

FEATURES = {"max_temperature": (1, 3.0), "avg_temperature": (1, 2.5),
            "min_voltage": (-1, 3.0), "duration_seconds": (-1, 2.5), "discharge_capacity": (0, 2.0)}


class Diagnostics(BatteryData):
    def anomaly_detector(self, battery_id: str, start_cycle: int, end_cycle: int, rolling_window: int = 20,
                         z_score_threshold: float | None = None, min_persistence: int = 1) -> dict:
        """Count (cycle, feature) events using preceding observations and feature-specific directions."""
        if rolling_window < 1 or min_persistence < 1:
            raise ValueError("Use positive window and persistence; fewer than three reference observations produce no event")
        if z_score_threshold is not None and (not math.isfinite(z_score_threshold) or z_score_threshold <= 0):
            raise ValueError("Use a positive finite threshold or omit it for feature defaults")
        if battery_id not in self.cells:
            raise ValueError("Unknown cell in this observation prefix")
        records = self.cells[battery_id]
        last = len(records) - 1
        # The released B0006 subject calls its 168 observations cycles 0 through 168.
        # Only this full recording has the documented one-past endpoint convention.
        stop = last if battery_id == "B0006" and last == 167 and end_cycle == 168 else end_cycle
        self.interval(battery_id, start_cycle, stop)
        events = []
        for field, (direction, default) in FEATURES.items():
            run = []
            for i in range(start_cycle, stop + 2):
                flagged = False
                if i <= stop and min(rolling_window, i) >= 3:
                    history = [records[j][field] for j in range(max(0, i - rolling_window), i)]
                    spread = statistics.pstdev(history)
                    if spread:
                        z = (records[i][field] - statistics.mean(history)) / spread
                        threshold = default if z_score_threshold is None else z_score_threshold
                        flagged = (direction * z if direction else abs(z)) > threshold
                if flagged:
                    label = field
                    if field == "discharge_capacity" and Decimal(str(records[i][field])) - Decimal(str(records[i-1][field])) >= Decimal("0.02"):
                        label = "capacity_regeneration"
                    run.append(dict(cycle=i, feature=field, z_score=z, label=label))
                else:
                    if len(run) >= min_persistence:
                        events.extend(run)
                    run = []
        events.sort(key=lambda event: (event["cycle"], event["feature"]))
        return dict(battery_id=battery_id, start_cycle=start_cycle, end_cycle=stop, requested_end_cycle=end_cycle,
                    clipped_to_observations=stop != end_cycle, rolling_window=rolling_window,
                    z_score_threshold=z_score_threshold, min_persistence=min_persistence,
                    eligible_cycles=max(0, stop - max(start_cycle, 3) + 1) if rolling_window >= 3 else 0,
                    anomaly_count=len(events), has_anomalies=bool(events), events=events,
                    count_by_feature={k: sum(e["feature"] == k for e in events) for k in FEATURES})


class Conditions:
    def __init__(self, context, data, output, task):
        self.context = json.loads(context.read_text())
        self.data, self.output, self.task = data, output, task

    def condition_rows(self, split: str = "test", offset: int = 0, limit: int = 25) -> dict:
        """Public row IDs and operating conditions, with counts over the entire split; page at most 100 rows."""
        parts = self.context["splits"]
        if split not in parts or offset < 0 or not 1 <= limit <= 100:
            raise ValueError("Use train, val or test and a nonnegative offset with limit 1–100")
        items = list(parts[split].items())
        columns = self.context["columns"]
        return dict(split=split, total=len(items), offset=offset, columns=columns,
                    counts={col: dict(Counter(row[col] for _, row in items)) for col in columns},
                    rows=[dict(row_id=key, **row) for key, row in items[offset:offset+limit]],
                    next_offset=offset+limit if offset+limit < len(items) else None)

    def condition_scores(self, prediction_artifact: str, condition: str, split: str = "val") -> dict:
        """Evaluate a complete episode training/validation prediction by a public condition. Test targets are sealed."""
        import numpy as np
        from native99_v2_contract import FILENAME, pack_path
        import re

        if split not in ("train", "val") or condition not in self.context["columns"]:
            raise ValueError("Select a public condition and a train or val split")
        path = self.output / Path(prediction_artifact).name
        if (not re.fullmatch(FILENAME, path.name) or path.is_symlink() or not path.is_file()
                or prediction_artifact not in (path.name, str(path))):
            raise ValueError("Use a prediction artifact from this episode")
        predicted = json.loads(path.read_text())["predictions"]
        # Validate both identities and prediction provenance from the same call log. A valid test handle
        # cannot become a development estimate even if any split labels/identities overlap.
        trace = self.output.parent / "mcp_calls.jsonl"
        receipts = [json.loads(line) for line in trace.read_text().splitlines()]
        prediction_calls = [r for r in receipts if r.get("ok") and r["tool"] in ("predict_rul", "classify_faults")
                            and (r.get("result") or {}).get("artifact") == str(path)]
        split_paths = {r["result"]["data_path"] for r in receipts if r.get("ok") and r["tool"] == "load_dataset"
                       and r["result"].get("split") == split}
        if not any(r["arguments"].get("test_data") in split_paths for r in prediction_calls):
            raise ValueError("No confirmed prediction on this episode's selected split")
        groups = self.context["splits"][split]
        with np.load(pack_path(self.data, split), allow_pickle=False) as arrays:
            ids = arrays["sample_ids"].astype(str).tolist()
            truth = arrays["rul_fraction"].astype(float)*100 if self.task == "femto_release" else arrays["labels"].astype(str)
        values = {str(r["sample_id"]): r for r in predicted}
        if set(ids) != set(values) or len(values) != len(predicted) or set(ids) != set(groups):
            raise ValueError("Prediction identities differ from selected split")
        errors = defaultdict(list)
        for key, y in zip(ids, truth, strict=True):
            result = values[key]
            error = float(result["predicted_rul"]) - y if self.task == "femto_release" else str(result["predicted_label"]) == y
            errors[groups[key][condition]].append(error)
        scores = {}
        for group, values in errors.items():
            if self.task == "femto_release":
                scores[group] = dict(rows=len(values), mae=statistics.mean(abs(x) for x in values),
                                     rmse=math.sqrt(statistics.mean(x*x for x in values)))
            else:
                scores[group] = dict(rows=len(values), accuracy=sum(values)/len(values))
        return dict(split=split, condition=condition, groups=scores, prediction_artifact=path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=("battery_diagnostics", "femto_release", "fault_release"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--context", type=Path)
    args = parser.parse_args()
    server = FastMCP("phmforge_research_v2", log_level="WARNING")
    if args.backend == "battery_diagnostics":
        data = Diagnostics(args.data)
        names = ("fetch_cycle_summary", "fetch_cycle_data", "capacity_soh_calculator", "thermal_anomaly_checker", "anomaly_detector")
    elif args.backend == "fault_release":
        from phmforge_fault_release_mcp20261119 import ReleasedFaultTools
        data = ReleasedFaultTools(args.data, args.output)
        names = ("load_dataset", "load_ground_truth", "train_fault_classifier", "classify_faults",
                 "verify_classification", "calculate_accuracy", "analyze_engine_signals")
    else:
        from phmforge_femto_release_mcp20261119 import FemtoTools
        data = FemtoTools(args.data, args.output)
        names = ("load_dataset", "load_ground_truth", "train_rul_model", "predict_rul", "verify_ground_truth",
                 "calculate_mae", "calculate_rmse", "analyze_engine_signals", "detect_degradation_trend")
    for name in names:
        server.add_tool(audited(getattr(data, name), args.trace))
    if args.context:
        context = Conditions(args.context, args.data, args.output, args.backend)
        server.add_tool(audited(context.condition_rows, args.trace))
        server.add_tool(audited(context.condition_scores, args.trace))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
