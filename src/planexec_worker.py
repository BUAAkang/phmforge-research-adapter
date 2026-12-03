"""Tool server for the plan-and-execute controller; it runs inside the task sandbox.

One JSON request per stdin line, one JSON answer per stdout line. The local tools
touch only the workspace; every other tool name goes through the same VerifiedForge
backend and audit log as the coding agents' MCP worker.
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

LOCAL = {
    "bash": {
        "description": "Run a shell command in the workspace (/app) and return exit code, stdout and stderr.",
        "inputSchema": {"type": "object", "properties": {
            "command": {"type": "string", "description": "Shell command, run with bash -c from /app."},
            "timeout_seconds": {"type": "integer", "description": "Optional limit; default 300, at most the tool limit."}},
            "required": ["command"]}},
    "read_file": {
        "description": "Read a text file inside the workspace or the read-only data directory.",
        "inputSchema": {"type": "object", "properties": {
            "path": {"type": "string"},
            "offset": {"type": "integer", "description": "First line to return, 1-based; default 1."},
            "limit": {"type": "integer", "description": "Maximum lines to return; default 400."}},
            "required": ["path"]}},
    "write_file": {
        "description": "Create or overwrite a text file inside the workspace (/app).",
        "inputSchema": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}},
}
OUTPUT_CAP = 20000          # characters kept per bash stream
FILE_CAP = 200_000          # characters returned per read_file
DEFAULT_BASH_TIMEOUT = 300


def clip(text, cap=OUTPUT_CAP):
    text = text or ""
    return dict(text=text[:cap], truncated=len(text) > cap, characters=len(text))


def confine(value, roots, base):
    path = Path(value)
    path = (path if path.is_absolute() else base/path).resolve()
    if not any(path.is_relative_to(root) for root in roots):
        raise PermissionError("Path lies outside the permitted directories")
    return path


class Worker:
    def __init__(self, workspace, data, output, tool_timeout):
        self.workspace, self.data, self.output = (Path(p).resolve() for p in (workspace, data, output))
        self.tool_timeout = tool_timeout
        self.output.mkdir(parents=True, exist_ok=True)
        self.catalog = json.loads((self.data/"tool_catalog.json").read_text())
        self.backend = None

    def schemas(self):
        return {**LOCAL, **self.catalog}

    def bash(self, arguments):
        requested = arguments.get("timeout_seconds")
        limit = DEFAULT_BASH_TIMEOUT if requested is None else int(requested)
        if limit < 1:
            raise ValueError("timeout_seconds must be positive")
        limit = min(limit, self.tool_timeout)
        process = subprocess.Popen(["bash", "-c", arguments["command"]], cwd=self.workspace, env=dict(os.environ),
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace",
                                   start_new_session=True)
        try:
            out, err = process.communicate(timeout=limit)
            timed_out = False
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            out, err = process.communicate()
            timed_out = True
        return dict(exit_code=process.returncode, stdout=clip(out), stderr=clip(err), timed_out=timed_out)

    def read_file(self, arguments):
        path = confine(arguments["path"], [self.workspace, self.data], self.workspace)
        if path.is_dir():
            return dict(directory=True, entries=sorted(p.name for p in path.iterdir())[:500])
        offset = max(int(arguments.get("offset") or 1), 1)
        limit = max(int(arguments.get("limit") or 400), 1)
        window, size = [], 0
        with path.open("rb") as handle:
            if b"\0" in handle.read(8192):
                raise ValueError("Binary file; inspect it with bash instead")
            handle.seek(0)
            for number, raw in enumerate(handle, 1):
                if number < offset:
                    continue
                if len(window) >= limit or size > FILE_CAP:
                    break
                line = raw.decode("utf-8", errors="replace").rstrip("\n")
                window.append(line)
                size += len(line)
            more = handle.readline() != b""
        return dict(path=str(path), offset=offset, returned=len(window), content="\n".join(window),
                    truncated=more)   # stopped by the line or size cap: more lines were left

    def write_file(self, arguments):
        path = confine(arguments["path"], [self.workspace], self.workspace)
        if path.is_dir():
            raise IsADirectoryError(str(path))
        path.parent.mkdir(parents=True, exist_ok=True)
        data = arguments["content"].encode("utf-8")
        path.write_bytes(data)
        return dict(path=str(path), bytes_written=len(data))

    def mcp(self, name, arguments):
        # Same backend, audit record and stdout hygiene as verified_benchmark_worker.py.
        if self.backend is None:
            from verified_phmforge import VerifiedForge
            self.backend = VerifiedForge(self.data, self.output)
        started = time.monotonic()
        with contextlib.redirect_stdout(sys.stderr):
            result = self.backend.call(name, arguments)
        record = dict(tool=name, arguments=arguments, result=result, elapsed_seconds=time.monotonic()-started)
        with (self.output/"tool_calls.jsonl").open("a") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str)+"\n")
        return result

    def dispatch(self, tool, arguments):
        if tool == "list_tools":
            return self.schemas()
        if tool in LOCAL:
            return getattr(self, tool)(arguments)
        if tool in self.catalog:
            return self.mcp(tool, arguments)
        raise ValueError("Unknown tool " + str(tool))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", default="/app")
    parser.add_argument("--data", default="/data")
    parser.add_argument("--output", default="/app/artifacts")
    parser.add_argument("--tool-timeout", type=int, default=600)
    args = parser.parse_args(argv)
    worker = Worker(args.workspace, args.data, args.output, args.tool_timeout)
    # Tools may write to fd 1 from C code; keep the protocol on a private duplicate.
    protocol = os.dup(1)
    os.dup2(2, 1)
    for line in sys.stdin:
        started, request = time.monotonic(), {}
        try:
            request = json.loads(line)
            answer = dict(id=request.get("id"), ok=True,
                          result=worker.dispatch(request["tool"], request.get("arguments") or {}))
        except Exception as error:
            answer = dict(id=request.get("id"), ok=False, error_type=type(error).__name__, error=str(error)[:1000])
        answer["elapsed_seconds"] = time.monotonic()-started
        os.write(protocol, (json.dumps(answer, ensure_ascii=False, default=str)+"\n").encode())


if __name__ == "__main__":
    main()
