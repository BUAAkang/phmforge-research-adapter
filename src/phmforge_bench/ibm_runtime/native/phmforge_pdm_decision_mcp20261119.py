"""Run released prognostics and diagnostics with evidence-scoped decision tools."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from phmforge_battery_mcp20261119 import audited
from phmforge_cmapss_variants_mcp20261119 import RulTools
from phmforge_fault_mcp20261119 import FaultTools
from phmforge_femto_release_mcp20261119 import FemtoTools


FIT_EPOCHS = 12
METHODS = {
    "cmapss": (RulTools, "train_rul_model", "predict_rul", "cycles"),
    "femto": (FemtoTools, "train_rul_model", "predict_rul", "percent_of_life"),
    "fault": (FaultTools, "train_fault_classifier", "classify_faults", "publisher_class_code"),
}


def required_values(**arguments):
    missing = [name for name, value in arguments.items() if value is None]
    if missing:
        return dict(status="insufficient_input", required_inputs=missing,
                    evidence="The released package supplies no decision-specific values for these parameters.")
    return None


def valid_cost(value):
    if not math.isfinite(value) or value < 0:
        raise ValueError("Supply a finite nonnegative cost")
    return value


def valid_probability(value):
    if not 0 <= value <= 1 or not math.isfinite(value):
        raise ValueError("Supply a probability between zero and one")
    return value


class DecisionTools:
    def __init__(self, data, output, dataset, kind, alert_below=None, test_context=None):
        ctor, self.fit_name, self.predict_name, self.unit = METHODS[kind]
        self.models = ctor(data, output)
        self.dataset = dataset
        self.alert_below = alert_below
        self.model = None
        self.predictions = {}
        self.context = {}
        if test_context:
            with test_context.open(newline="") as stream:
                self.context = {row["row_id"]: (row["load_condition"], row["rpm"], row["load"])
                                for row in csv.DictReader(stream)}

    def load_dataset(self, dataset_name: str | None = None, split: str = "test") -> dict:
        """Locate a published split. The target observations have no final labels attached."""
        name = dataset_name or self.dataset
        if name.upper() != self.dataset.upper() or split not in ("train", "val", "test"):
            raise ValueError("Select the scenario dataset and a released split")
        data = self.models.load_dataset(self.dataset, split)
        return {**data, "output_unit": self.unit, "release_dataset": self.dataset}

    def infer(self, expected, split):
        if expected != self.predict_name:
            raise ValueError("This type of prediction is unavailable in the released data")
        if split in self.predictions:
            return self.predictions[split][0]
        inputs = self.load_dataset(split=split)
        if self.model is None:
            self.model = getattr(self.models, self.fit_name)(self.dataset, "mlp", FIT_EPOCHS)
        inference = getattr(self.models, self.predict_name)(self.model["model_path"], inputs["data_path"], 0)
        rows = json.loads(Path(inference["artifact"]).read_text())["predictions"]
        summary = {**inference, "unit": self.unit, "actual_fit_and_forward": True,
                   "training_audit": self.model["training_audit"]}
        if self.unit == "publisher_class_code":
            summary["predicted_class_counts"] = dict(Counter(str(row["predicted_label"]) for row in rows))
            summary["preview"] = rows[:5]
        elif self.context and split == "test":
            groups = {}
            for row in rows:
                condition = self.context[str(row["sample_id"])]
                groups.setdefault(condition, []).append(row["predicted_rul"])
            summary["by_observed_condition"] = [
                dict(load_condition=condition, rpm=rpm, load=load, observation_rows=len(values),
                     mean_predicted_rul=math.fsum(values) / len(values))
                for (condition, rpm, load), values in sorted(groups.items())
            ]
        self.predictions[split] = (summary, rows)
        return summary

    def predict_rul(self, split: str = "test") -> dict:
        """Fit on allowed training data once and infer remaining life on the selected observation split."""
        return self.infer("predict_rul", split)

    def classify_faults(self, split: str = "test") -> dict:
        """Fit on allowed training data once and infer the publisher fault codes on the selected split."""
        return self.infer("classify_faults", split)

    def analyze_engine_signals(self, split: str = "test", bearing_num: str | None = None) -> dict:
        """Summarize the recorded bearing vibration features for the specified subset."""
        return self.models.analyze_engine_signals(self.dataset, split, bearing_num)

    def calculate_maintenance_cost(self, units: int | None = None, unit_cost_usd: float | None = None) -> dict:
        """Calculate total preventive cost for a supplied affected count and unit cost, in USD."""
        missing = required_values(units=units, unit_cost_usd=unit_cost_usd)
        if missing:
            return missing
        if units < 0:
            raise ValueError("The affected unit count must be nonnegative")
        return dict(status="conditional", units=units, cost_usd=units * valid_cost(unit_cost_usd),
                    unit_cost_source="caller input")

    def calculate_failure_cost(self, units: int | None = None, unit_failure_cost_usd: float | None = None,
                               failure_probability: float | None = None) -> dict:
        """Compute expected failure cost conditional on the supplied horizon risk and unit cost."""
        missing = required_values(units=units, unit_failure_cost_usd=unit_failure_cost_usd,
                                  failure_probability=failure_probability)
        if missing:
            return missing
        if units < 0:
            raise ValueError("The affected unit count must be nonnegative")
        cost = units * valid_probability(failure_probability) * valid_cost(unit_failure_cost_usd)
        return dict(status="conditional", units=units, expected_cost_usd=cost, risk_and_cost_source="caller input")

    def optimize_maintenance_schedule(self, candidate_cycles: list[int] | None = None,
                                      failure_probabilities: list[float] | None = None,
                                      preventive_cost_usd: float | None = None,
                                      failure_cost_usd: float | None = None) -> dict:
        """Minimize one unit's expected cost over supplied cycles, risks and costs under mutually exclusive outcomes."""
        missing = required_values(candidate_cycles=candidate_cycles, failure_probabilities=failure_probabilities,
                                  preventive_cost_usd=preventive_cost_usd, failure_cost_usd=failure_cost_usd)
        if missing:
            return missing
        if (not 1 <= len(candidate_cycles) <= 500 or len(candidate_cycles) != len(failure_probabilities)
                or len(set(candidate_cycles)) != len(candidate_cycles) or any(c < 0 for c in candidate_cycles)):
            raise ValueError("Provide 1–500 distinct nonnegative candidate cycles with paired risks")
        preventive, failure = valid_cost(preventive_cost_usd), valid_cost(failure_cost_usd)
        results = []
        for cycle, probability in sorted(zip(candidate_cycles, failure_probabilities)):
            risk = valid_probability(probability)
            results.append(dict(cycle=cycle, expected_cost_usd=(1 - risk) * preventive + risk * failure))
        return dict(status="conditional", optimal=min(results, key=lambda option: option["expected_cost_usd"]),
                    candidates=results, population_scope="one unit", risk_and_cost_source="caller input")

    def assess_safety_risk(self, alert_below: float | None = None) -> dict:
        """Report the available modeled screening indicators and evidence needed for physical safety assessment."""
        prediction = self.infer(self.predict_name, "test")
        _, rows = self.predictions["test"]
        report = dict(status="screening", prediction_artifact=prediction["prediction_artifact"],
                      row_count=len(rows), prediction_unit=self.unit, calibrated_hazard_probability=None,
                      missing_inputs=["validated hazard model", "site operating configuration", "risk acceptance criteria"])
        if self.unit == "publisher_class_code":
            return {**report, "predicted_class_counts": prediction["predicted_class_counts"],
                    "severity_scope": "publisher class codes; physical hazard evidence required"}
        limit = self.alert_below if alert_below is None else alert_below
        if limit is None:
            return {**report, "rul_alert_threshold": None,
                    "minimum_predicted_rul": min(row["predicted_rul"] for row in rows)}
        if not math.isfinite(limit) or limit < 0:
            raise ValueError("The RUL threshold must be finite and nonnegative")
        selected = [row for row in rows if row["predicted_rul"] < limit]
        identity = "unit_id" if self.unit == "cycles" else "sample_id"
        return {**report, "rul_alert_threshold": limit, "threshold_source": "task input" if alert_below is None else "caller input",
                "threshold_rule": "predicted RUL strictly below threshold", "flagged_count": len(selected),
                "flagged_ids_preview": [row[identity] for row in selected[:50]]}

    def check_compliance(self, requested_standard: str | None = None) -> dict:
        """Check whether the supplied evidence supports a compliance finding for a requested standard."""
        return dict(status="insufficient_input", standard=requested_standard, compliance_finding=None,
                    required_inputs=["applicable standard clause and revision", "asset and site configuration",
                                     "qualified measurements in the clause's units", "certification records"])

    def generate_safety_recommendations(self) -> dict:
        """Summarize conditional follow-up checks grounded in the scenario's diagnostic or prognostic evidence."""
        screen = self.assess_safety_risk()
        return dict(status="screening", observations=screen,
                    action_scope="inspection prioritization", certification_or_operating_clearance=None,
                    follow_up=["Verify leading model alerts against qualified measurements",
                               "Apply the relevant site review and applicable limits with a qualified maintainer"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--kind", choices=METHODS, required=True)
    parser.add_argument("--required", nargs="+", required=True)
    parser.add_argument("--alert-below", type=float)
    parser.add_argument("--test-context", type=Path)
    args = parser.parse_args()
    tools = DecisionTools(args.data, args.output, args.dataset, args.kind, args.alert_below, args.test_context)
    server = FastMCP("phmforge_pdm_decision", log_level="WARNING")
    for name in args.required:
        server.add_tool(audited(getattr(tools, name), args.trace))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
