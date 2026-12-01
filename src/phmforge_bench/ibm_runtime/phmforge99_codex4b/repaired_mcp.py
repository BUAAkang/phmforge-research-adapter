"""R1.1. Keep R1's data restrictions and accept issued test paths in the inspector."""

from functools import wraps
import json
from pathlib import Path
import sys

R1 = Path(__file__).resolve().parent.parent / "phmforge99_r1"
sys.path.insert(0, str(R1))
import mcp_tools

ANOMALY_HELP = (
    "Count rolling (cycle, feature) events. Set z_score_threshold to a number for the same "
    "threshold on all five features. Omit it or use null for the feature defaults: "
    "max_temperature 3.0, avg_temperature 2.5, min_voltage 3.0, duration_seconds 2.5, "
    "discharge_capacity 2.0. Positive temperature, negative voltage/duration, and absolute "
    "capacity excursions qualify. rolling_window defaults to 20 and min_persistence to 1."
)
INSPECT_HELP = (
    "Inspect a registered test prediction by filename or its exact returned artifact path. "
    "Use row_ids for up to 20 named rows. Class predictions return predicted_class_counts; "
    "top_k and below apply only to numeric predictions. top_k returns up to 20 smallest values; "
    "below returns all row IDs whose value is strictly below the supplied threshold."
)


def issued_name(handle, cfg, attempt):
    if not isinstance(handle, str) or not Path(handle).is_absolute():
        return handle
    name = Path(handle).name
    if not mcp_tools.NAME.fullmatch(name):
        return handle
    trace = attempt / "mcp_calls.jsonl"
    if not trace.is_file() or trace.is_symlink():
        return handle
    for line in trace.read_bytes().splitlines():
        event = json.loads(line)
        receipt = event.get("result") or {}
        if (event.get("ok") and isinstance(receipt, dict)
                and receipt.get("prediction_artifact") == name
                and receipt.get("artifact") == handle
                and receipt.get("input_sha256") == cfg["batch"]["input_sha"]):
            return name
    return handle


class InspectorRegistration:
    def __init__(self, server, cfg, attempt):
        self.server = server
        self.cfg = cfg
        self.attempt = attempt

    def add_tool(self, fn, *, name):
        if name != "inspect_prediction_artifact":
            return self.server.add_tool(fn, name=name)

        @wraps(fn)
        def inspect(**arguments):
            original = arguments["prediction_artifact"]
            normalized = issued_name(original, self.cfg, self.attempt)
            if normalized != original:
                with (self.attempt / "inspection_aliases.jsonl").open("a") as log:
                    log.write(json.dumps({"issued_path": original, "registered_name": normalized}) + "\n")
            return fn(**{**arguments, "prediction_artifact": normalized})

        return self.server.add_tool(inspect, name=name, description=INSPECT_HELP)


if __name__ == "__main__":
    initial = mcp_tools.extend
    add_tool = mcp_tools.FastMCP.add_tool

    def register(server, fn, *args, **kwargs):
        if kwargs.get("name", fn.__name__) == "anomaly_detector":
            kwargs["description"] = ANOMALY_HELP
        return add_tool(server, fn, *args, **kwargs)

    def extend(server, cfg, attempt):
        initial(InspectorRegistration(server, cfg, attempt), cfg, attempt)

    mcp_tools.extend = extend
    mcp_tools.FastMCP.add_tool = register
    mcp_tools.main()
