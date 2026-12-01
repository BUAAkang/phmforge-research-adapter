"""R1 MCP extension. This module only reads the episode's allowed observation paths."""

import csv
import json
import math
from pathlib import Path
import re
import runpy
import sys
from collections import Counter
from mcp.server.fastmcp import FastMCP
from phmforge_battery_mcp20261119 import audited

NAME = re.compile(r"predictions_[0-9a-f]{12}\.json")


def extend(server, cfg, attempt):
    trace = attempt / "mcp_calls.jsonl"

    def inspect_public_split(split: str) -> dict:
        """Return original split sizes and available class counts; return row IDs only for the unlabeled test split."""
        if split not in ("train", "val", "test"):
            raise ValueError("Select train, val or test")
        return json.loads((attempt / "split_profile.json").read_text())[split]

    def read_measurements(battery_id: str, start_cycle: int, end_cycle: int) -> dict:
        """Read observed discharge measurements for an inclusive interval of at most 50 cycles."""
        if (
            battery_id not in cfg["cutoffs"]
            or not 0 <= start_cycle <= end_cycle <= cfg["cutoffs"][battery_id]
            or end_cycle - start_cycle >= 50
        ):
            raise ValueError(
                "Choose an available cell and an interval inside its observed prefix (max 50 rows)"
            )
        with (attempt / "observation_prefixes" / (battery_id + ".csv")).open(
            newline=""
        ) as f:
            result = [
                {
                    k: (int(v) if k == "discharge_cycle" else float(v))
                    for k, v in row.items()
                }
                for row in csv.DictReader(f)
                if start_cycle <= int(row["discharge_cycle"]) <= end_cycle
            ]
        return {"battery_id": battery_id, "cycles": result}

    def inspect_prediction_artifact(
        prediction_artifact: str,
        row_ids: list[str] | None = None,
        top_k: int = 0,
        below: float | None = None,
    ) -> dict:
        """Inspect the selected registered test predictions. Look up up to 20 row IDs, lowest k (max 20) or rows below a numeric threshold."""
        if (
            not NAME.fullmatch(prediction_artifact)
            or not 0 <= top_k <= 20
            or row_ids
            and len(row_ids) > 20
            or below is not None
            and not math.isfinite(below)
        ):
            raise ValueError("Supply a registered basename and bounded arguments")
        sub = cfg["batch"]
        root = attempt / "backend_artifacts" / sub["artifact_dir"]
        p = root / prediction_artifact
        if not p.is_file() or p.is_symlink():
            raise ValueError("No such prediction in this episode")
        ledger = root / "submission_handles.jsonl"
        # Some original timeline servers issue only a trace receipt.
        accepted = False
        for path in (ledger, trace):
            if not path.is_file() or path.is_symlink():
                continue
            for line in path.read_bytes().splitlines():
                event = json.loads(line)
                r = (
                    event
                    if path == ledger
                    else event.get("result")
                    if event.get("ok")
                    else None
                )
                if (
                    isinstance(r, dict)
                    and r.get("name", r.get("prediction_artifact"))
                    == prediction_artifact
                    and r.get("input_sha256") == sub["input_sha"]
                ):
                    accepted = True
                    break
            if accepted:
                break
        if not accepted:
            raise ValueError(
                "This artifact is not registered for the current test input"
            )
        pack = json.loads(p.read_bytes())
        if pack["input_sha256"] != sub["input_sha"]:
            raise ValueError("Wrong split")
        seq = pack["predictions"]
        vals = {str(v[sub["identity"]]): v[sub["value"]] for v in seq}
        if len(vals) != len(seq):
            raise ValueError("Duplicate observation ID")
        if row_ids and any(i not in vals for i in row_ids):
            raise ValueError("Unknown test row ID")
        out = {"row_count": len(vals), "examples": {i: vals[i] for i in row_ids or []}}
        if sub["value"] == "predicted_label":
            if top_k or below is not None:
                raise ValueError("No numeric priority for class codes")
            out["predicted_class_counts"] = dict(Counter(str(v) for v in vals.values()))
        else:
            if top_k:
                out["lowest"] = [
                    {"row_id": i, "value": vals[i]}
                    for i in sorted(vals, key=lambda i: (vals[i], i))[:top_k]
                ]
            if below is not None:
                out["ids_below"] = [i for i in vals if vals[i] < below]
        return out

    for fn in (inspect_public_split, read_measurements, inspect_prediction_artifact):
        if fn.__name__ in cfg["tools"]:
            server.add_tool(audited(fn, trace), name=fn.__name__)


def main():
    config = Path(sys.argv[1])
    cfg = json.loads(config.read_bytes())
    attempt = config.parent

    def resolve(arguments):
        alias = cfg.get("dataset_alias")
        if not alias:
            return arguments
        out = dict(arguments)
        for key in ("dataset", "dataset_name"):
            value = out.get(key)
            if not isinstance(value, str):
                continue
            if value.casefold() in (
                alias["scenario"].casefold(),
                alias["dataset"].casefold(),
            ):
                if value != alias["dataset"]:
                    with (attempt / "identifier_aliases.jsonl").open("a") as f:
                        f.write(
                            json.dumps(
                                {
                                    "parameter": key,
                                    "received": value,
                                    "resolved": alias["dataset"],
                                }
                            )
                            + "\n"
                        )
                out[key] = alias["dataset"]
            elif key == "dataset_name" and re.fullmatch(r"[a-zA-Z0-9_-]+", value):
                raise ValueError(
                    f'This task serves dataset_name="{alias["dataset"]}". Its own scenario ID is also accepted.'
                )
        return out

    if cfg["split_audit"]:
        server = FastMCP("PHMForge-R1-public-splits")
        extend(server, cfg, attempt)
        server.run()
        return
    parent = sys.argv[2]
    sys.argv = sys.argv[2:]
    if len(sys.argv) > 1 and sys.argv[1] == "cmapss":
        # This server uses the SDK's low-level decorators instead of FastMCP.run.
        from mcp.server import Server

        extra = FastMCP("r1-observation-tools")
        extend(extra, cfg, attempt)
        list_api, call_api = Server.list_tools, Server.call_tool

        def list_tools(server):
            def register(fn):
                async def listing():
                    return [*await fn(), *await extra.list_tools()]

                return list_api(server)(listing)

            return register

        def call_tool(server, **options):
            def register(fn):
                async def call(name, arguments):
                    if name == "inspect_prediction_artifact":
                        return await extra.call_tool(name, arguments)
                    return await fn(name, resolve(arguments))

                return call_api(server, **options)(call)

            return register

        Server.list_tools, Server.call_tool = list_tools, call_tool
        try:
            runpy.run_path(parent, run_name="__main__")
        finally:
            Server.list_tools, Server.call_tool = list_api, call_api
        return
    start = FastMCP.run
    call_api = FastMCP.call_tool

    async def call_tool(server, name, arguments):
        return await call_api(server, name, resolve(arguments))

    def run(server, *args, **kwargs):
        extend(server, cfg, attempt)
        return start(server, *args, **kwargs)

    FastMCP.run = run
    FastMCP.call_tool = call_tool
    try:
        runpy.run_path(parent, run_name="__main__")
    finally:
        FastMCP.run = start
        FastMCP.call_tool = call_api


if __name__ == "__main__":
    main()
