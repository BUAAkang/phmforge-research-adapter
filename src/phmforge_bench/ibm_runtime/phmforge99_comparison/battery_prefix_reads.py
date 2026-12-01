"""Optional MCP revision that reads an observed battery interval with one agent action."""
from functools import wraps
import json
from pathlib import Path
import runpy
import sys


READERS = {"fetch_cycle_data", "read_measurements"}
DESCRIPTION = ("Read measured discharge rows for an inclusive interval within this cell's "
               "observed prefix. The server reads long intervals in pages.")


def install(actor):
    previous = actor.stage_backend

    def stage(case, attempt):
        command = previous(case, attempt)
        assert case["cutoffs"] and max(case["cutoffs"].values()) >= 50
        assert Path(command[2]).name == "repaired_mcp.py"
        return [*command[:2], str(Path(__file__).resolve()), *command[2:]]

    actor.stage_backend = stage
    return actor


def reader(original, cutoffs):
    @wraps(original)
    def read_interval(battery_id: str, start_cycle: int, end_cycle: int) -> dict:
        if battery_id not in cutoffs or not 0 <= start_cycle <= end_cycle <= cutoffs[battery_id]:
            raise ValueError("Choose an available cell and an interval within its observed prefix")
        if end_cycle - start_cycle < 50:
            return original(battery_id=battery_id, start_cycle=start_cycle, end_cycle=end_cycle)
        rows = []
        for start in range(start_cycle, end_cycle + 1, 50):
            end = min(start + 49, end_cycle)
            page = original(battery_id=battery_id, start_cycle=start, end_cycle=end)
            if page["battery_id"] != battery_id or [row["discharge_cycle"] for row in page["cycles"]] != list(range(start, end + 1)):
                raise ValueError("The staged public observations do not contain the requested interval")
            rows.extend(page["cycles"])
        return {"battery_id": battery_id, "cycles": rows}

    return read_interval


def main():
    from mcp.server.fastmcp import FastMCP
    from phmforge_battery_mcp20261119 import audited

    base = Path(sys.argv[1]).resolve()
    config = Path(sys.argv[2])
    assert base == Path(__file__).resolve().parents[1] / "phmforge99_codex4b/repaired_mcp.py"
    assert config.name == "r1_tools.json"
    cutoffs = json.loads(config.read_bytes())["cutoffs"]
    assert cutoffs and all(type(v) is int and v >= 0 for v in cutoffs.values())
    registration = FastMCP.add_tool

    def register(server, fn, *args, **kwargs):
        if kwargs.get("name", fn.__name__) in READERS:
            # Both original functions are audited. Rewrap each raw reader once so pages
            # remain server internals and the trace records exactly the requested action.
            fn = audited(reader(fn.__wrapped__, cutoffs), config.parent / "mcp_calls.jsonl")
            kwargs["description"] = DESCRIPTION
        return registration(server, fn, *args, **kwargs)

    FastMCP.add_tool = register
    sys.argv = sys.argv[1:]
    sys.path.insert(0, str(base.parent))
    runpy.run_path(str(base), run_name="__main__")


if __name__ == "__main__":
    main()
