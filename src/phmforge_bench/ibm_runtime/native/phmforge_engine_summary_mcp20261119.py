"""Compute from the fixed endpoint observations in the two published engine summaries."""

import argparse
import json
from pathlib import Path
import re

from mcp.server.fastmcp import FastMCP

from phmforge_battery_mcp20261119 import audited
from phmforge_pdm_decision_mcp20261119 import DecisionTools


ENDPOINTS = re.compile(r"(-?\d+(?:\.\d+)?)\s*(K|psia|%)?\s*→\s*(-?\d+(?:\.\d+)?)\s*(K|psia|%)?")
FLAGS = re.compile(r"\b(?:anomaly|warning|critical|degraded|fault)\b", re.IGNORECASE)


def parse_summary(question):
    _, marker, text = question.partition("ENGINE SIGNAL DATA SUMMARY (10 operational cycles):")
    if not marker:
        raise ValueError("The released ten-cycle summary is missing")
    records = []
    component = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            component = line[1:-1]
        elif line.startswith("- "):
            name, _, description = line[2:].partition(":")
            if not component or not description:
                raise ValueError("The released summary has an incomplete observation")
            item = dict(component=component, channel=name, supplied_description=description.strip(),
                        supplied_flags=sorted({flag.lower() for flag in FLAGS.findall(description)}))
            endpoints = ENDPOINTS.search(description)
            if endpoints:
                start, initial_unit, end, final_unit = endpoints.groups()
                if initial_unit != final_unit:
                    raise ValueError("The supplied endpoints have different units")
                start, end = float(start), float(end)
                item.update(start=start, end=end, unit=initial_unit, delta=end-start,
                            total_relative_change_pct=100 * (end-start) / start if start else None)
            records.append(item)
    if len(records) != 11 or sum("delta" in item for item in records) != 8:
        raise ValueError("Unexpected observation coverage in the released summary")
    return records


class SummaryTools:
    def __init__(self, data):
        self.context = json.loads(data.read_text())
        self.records = parse_summary(self.context["published_question"])

    def analyze_engine_signals(self, channels: list[str] | None = None) -> dict:
        """Read the supplied report's named channels and recompute endpoint differences."""
        selected = self.records if channels is None else [item for item in self.records if item["channel"] in channels]
        if channels is not None and (not channels or len(selected) != len(channels)):
            raise ValueError("Choose distinct channel names from the published report")
        return dict(source_record=self.context["source_record_id"], cycles_in_summary=10,
                    observation_kind="publisher synthetic endpoint summary", observations=selected,
                    raw_timeseries_available=False)

    def detect_degradation_trend(self, channels: list[str] | None = None) -> dict:
        """Summarize directions and total endpoint changes in the published ten-cycle window."""
        data = self.analyze_engine_signals(channels)
        deltas = [{key: item[key] for key in ("channel", "start", "end", "unit", "delta", "total_relative_change_pct")}
                  for item in data["observations"] if "delta" in item]
        return dict(source_record=data["source_record"], window_cycles=10, endpoint_changes=deltas,
                    per_cycle_rate_available=False, calibrated_failure_probability=None,
                    rate_scope="Each value is total change from the two supplied endpoints.")

    def assess_component_health(self) -> dict:
        """Collect supplied component flags and report which physical conclusions require further evidence."""
        components = {}
        for item in self.records:
            components.setdefault(item["component"], []).append(dict(channel=item["channel"], flags=item["supplied_flags"]))
        return dict(source_record=self.context["source_record_id"], components=components,
                    scope="Publisher-supplied observations and descriptions", calibrated_failure_probability=None,
                    missing_inputs=["cycle-wise observations", "validated health limits", "calibrated failure model"])

    optimize_maintenance_schedule = DecisionTools.optimize_maintenance_schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    args = parser.parse_args()
    tools = SummaryTools(args.data)
    server = FastMCP("phmforge_engine_summary", log_level="WARNING")
    for action in (tools.analyze_engine_signals, tools.detect_degradation_trend, tools.assess_component_health,
                   tools.optimize_maintenance_schedule):
        server.add_tool(audited(action, args.trace))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
