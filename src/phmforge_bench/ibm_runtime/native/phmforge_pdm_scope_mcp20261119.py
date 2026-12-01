"""Expose real diagnostic or prognostic computations when the other target is unavailable."""

import argparse
import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP
import numpy as np

from phmforge_battery_mcp20261119 import audited
from phmforge_cmapss_variants_mcp20261119 import RulTools
from phmforge_pdm_decision_mcp20261119 import DecisionTools
from real_rul_model import read_series


class CmapssScopeTools(RulTools):
    def classify_faults(self, dataset_name: str = "CMAPSS_FD004", split: str = "test") -> dict:
        """Check whether the released observations support predictions for the requested fault classes."""
        if dataset_name != self.dataset or split not in ("train", "test"):
            raise ValueError("Choose the released FD004 dataset and its train or test observations")
        observed = self.forge.root / self.dataset / f"{split}.txt"
        units = np.unique(read_series(observed)[:, 0])
        return dict(status="insufficient_input", available_dataset=self.dataset, split=split,
                    units=int(len(units)), fault_labeled_units=0, requested_dataset="XJTU",
                    missing_inputs=["XJTU observations for this scenario", "paired fault-type labels"],
                    supported_prediction_target="C-MAPSS FD004 remaining cycles")


class CwruScopeTools(DecisionTools):
    def __init__(self, data, output):
        super().__init__(data, output, "CWRU", "fault")
        self.release = json.loads((data / "PROVENANCE.json").read_text())

    def predict_rul(self, split: str = "test") -> dict:
        """Check whether the fault classification release includes an identifiable lifetime target."""
        observed = self.load_dataset(split=split)
        return dict(status="insufficient_input", dataset=self.dataset, split=observed["split"],
                    observed_rows=self.release["released_splits"][split]["rows"],
                    available_target="seeded bearing fault class", estimated_rul=None,
                    missing_inputs=["run-to-failure trajectories", "failure-time or censoring labels"])

    def assess_safety_risk(self, alert_below: float | None = None) -> dict:
        """Fit a fault model for screening and report the scope of the resulting class predictions."""
        screening = super().assess_safety_risk(alert_below)
        return {**screening, "training_audit": self.model["training_audit"],
                "available_target": "seeded bearing fault class", "estimated_rul": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=("cmapss_scope", "cwru_scope"), required=True)
    parser.add_argument("--required", nargs="+", required=True)
    args = parser.parse_args()
    ctor = CmapssScopeTools if args.kind == "cmapss_scope" else CwruScopeTools
    tools = ctor(args.data, args.output)
    server = FastMCP("phmforge_pdm_scope", log_level="WARNING")
    for name in args.required:
        server.add_tool(audited(getattr(tools, name), args.trace))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
