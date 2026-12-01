"""Expose the verified PHMForge C-MAPSS research backend over real MCP stdio."""

import argparse
import asyncio
import contextlib
import hashlib
import json
from pathlib import Path
import sys
import time

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import CallToolResult, TextContent, Tool

from verified_phmforge import VerifiedForge


TOOLS = {
    "load_dataset": "Identify a training, development (val), or unlabeled test split. Paths are handles for these tools.",
    "load_ground_truth": "Fetch labels for train or val. Test labels are available only to the external grader.",
    "train_rul_model": "Fit an actual CPU MLP, LSTM, or transformer to training engines with a positive integer epoch count per fit; report development error and observed parameter updates.",
    "predict_rul": "Predict on an observation handle returned by load_dataset. unit_id=0 predicts every unit. An all-test prediction handle can be submitted.",
    "verify_ground_truth": "Check identities and compute regression error for explicit development records. No final test outputs are returned.",
    "calculate_mae": "Compute MAE for equal-length numeric vectors supplied as JSON strings.",
    "calculate_rmse": "Compute RMSE for equal-length numeric vectors supplied as JSON strings.",
}


async def serve(args):
    forge = VerifiedForge(args.data, args.output)
    catalog = json.loads(args.catalog.read_text())
    server = Server("phmforge_cmapss")

    @server.list_tools()
    async def listing():
        return [Tool(name=name, description=description, inputSchema=catalog[name]["inputSchema"])
                for name, description in TOOLS.items()]

    @server.call_tool()
    async def call(name, arguments):
        before = time.monotonic()
        receipt = {"tool": name, "arguments": arguments, "ok": False}
        try:
            if name not in TOOLS:
                raise ValueError("Unknown tool")
            if name == "load_ground_truth" and arguments.get("file") not in ("train", "val"):
                raise ValueError("Choose development labels via file=train or file=val; test truth is private")
            if name == "train_rul_model":
                epochs = arguments.get("epochs", 40)
                if type(epochs) is not int or (type(epochs) is not int or epochs < 1):
                    raise ValueError("Use a positive integer epoch count for each training invocation")
                arguments = {**arguments, "epochs": epochs}
                if isinstance(arguments.get("model_type"), str):
                    arguments["model_type"] = arguments["model_type"].strip().lower()
            with contextlib.redirect_stdout(sys.stderr):
                value = forge.call(name, arguments)
            if value.get("status") != "success":
                raise ValueError(value.get("reason", "Unavailable tool result"))
            if name == "train_rul_model":
                training = value["training_audit"]
                if not training["nonzero_gradient_steps"] or not training["changed_parameter_tensors"]:
                    raise ValueError("No model parameter update verified")
                keys = ("architecture", "epochs_executed", "optimizer_steps", "nonzero_gradient_steps",
                        "changed_parameter_tensors", "selected_validation", "train_validation_engine_overlap")
                value["training_audit"] = {key: training[key] for key in keys}
            if name == "predict_rul" and value["prediction_scope"] == "all_units":
                test = args.data / "CMAPSS_FD001/test.txt"
                with test.open("rb") as stream:
                    test_digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if value["input_sha256"] == test_digest:
                    relative = Path(value["artifact"]).name
                    value["prediction_artifact"] = relative
                    path = args.output / "submission_handles.jsonl"
                    with path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps({"name": relative, "input_sha256": test_digest}) + "\n")
            receipt.update(ok=True, result=value)
        except (KeyError, ValueError, OSError) as error:
            value = {"error": str(error)}
            receipt["error"] = str(error)
        receipt["elapsed_s"] = round(time.monotonic() - before, 6)
        with args.trace.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(receipt, ensure_ascii=False, allow_nan=False) + "\n")
        return CallToolResult(content=[TextContent(type="text", text=json.dumps(value, allow_nan=False))],
                              isError=not receipt["ok"])

    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


from fit_frontend import loaded_training_module
loaded_training_module(__file__)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    asyncio.run(serve(parser.parse_args()))
