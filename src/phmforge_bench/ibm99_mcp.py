"""Route MCP requests to the same per-task research backends used in the experiment."""
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import timedelta
import json
import os
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.server import Server
from mcp.server.stdio import stdio_server

from .ibm99 import PACKAGE, RUNTIME, read, resolve, sha, strict_chat_answer, write
from .model_api import complete

EXTENSIONS = {"predict_operating_regime_rul": "rul", "classify_bearing_envelope": "bearing",
              "classify_cross_sensor_trend": "trend"}


def catalog(tool):
    return {"type": "function", "function": {"name": tool.name, "description": tool.description, "parameters": tool.inputSchema}}


def payload(reply):
    if reply.structuredContent is not None:
        return reply.structuredContent
    if len(reply.content) == 1 and reply.content[0].type == "text":
        try:
            return json.loads(reply.content[0].text)
        except ValueError:
            return reply.content[0].text
    return [b.model_dump(mode="json", exclude_none=True) for b in reply.content]


def environment(episode):
    # A child receives only numerical runtime settings. Model credentials stay in the client.
    paths = [RUNTIME / s for s in ("native", "extra", "phmforge99_r1", "phmforge99_comparison")]
    paths.append(PACKAGE.parent)
    if os.environ.get("PHMFORGE_DEPENDENCIES"):
        paths.append(Path(os.environ["PHMFORGE_DEPENDENCIES"]).resolve())
    tmp = str(episode / "scratch")
    return {"PATH": os.defpath, "PYTHONPATH": os.pathsep.join(map(str, paths)), "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1", "TMPDIR": tmp, "TEMP": tmp, "TMP": tmp, "HF_HOME": tmp,
            "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "HOME": tmp,
            "TORCHINDUCTOR_CACHE_DIR": str(episode / "scratch/torchinductor"),
            "PHMFORGE_EPISODE_ASSETS": str(episode / "inputs")}


@asynccontextmanager
async def open_tools(index, tid, episode, mode, read_timeout=1200):
    task = index["tasks"][tid]
    family = task["family"]
    extensions = mode == "three" or (mode == "two" and family in ("rul", "bearing"))
    expected = [t for t in index["catalogs"][task["catalog"]]
                if extensions or t["function"]["name"] not in EXTENSIONS]
    commands = [[resolve(x, episode) for x in task["argv"]]] if task["argv"] else []
    if extensions and family != "ordinary":
        commands.append([str(RUNTIME / "extra/numeric_mcp.py"), str(episode), family])
    async with AsyncExitStack() as stack:
        tools, routes = [], {}
        for number, argv in enumerate(commands):
            params = StdioServerParameters(command=sys.executable, args=["-B", *argv], env=environment(episode), cwd=episode)
            log = stack.enter_context((episode / f"mcp-{number}.log").open("a"))
            rd, wr = await stack.enter_async_context(stdio_client(params, errlog=log))
            session = await stack.enter_async_context(ClientSession(rd, wr, read_timeout_seconds=timedelta(seconds=read_timeout)))
            await session.initialize()
            for tool in (await session.list_tools()).tools:
                if tool.name in routes:
                    raise ValueError("Duplicate MCP route " + tool.name)
                routes[tool.name] = session
                tools.append(tool)
        if [catalog(t) for t in tools] != expected:
            raise ValueError(f"{tid}: live tool names, descriptions or schemas differ from the experiment")
        async def call(name, arguments):
            if name not in routes:
                raise ValueError("Tool not available for this task")
            args = dict(arguments)
            file_schema = next(t for t in tools if t.name == name).inputSchema
            default_val = (file_schema.get("properties", {}).get("file", {}).get("default") == "val"
                           and "file" not in file_schema.get("required", []))
            fill = name == "load_ground_truth" and "file" not in args and default_val
            if fill:
                args["file"] = "val"
            reply = await routes[name].call_tool(name, args)
            if name == "load_ground_truth" and not reply.isError:
                out = payload(reply)
                denied = isinstance(out,dict) and ("denied" in str(out.get("status","")).lower() or out.get("labels_available") is False)
                if not denied:
                    if args.get("file") not in ("train", "val"):
                        raise RuntimeError("Backend returned an unverified label response")
                    if fill:
                        if not isinstance(out,dict) or out.get("split") != "val" or out.get("final_evaluation_labels_available",False) is not False:
                            raise RuntimeError("Expected a development-only validation receipt")
                        profile = task.get("validation_default")
                        if profile:
                            artifact = Path(out.get("artifact") or "").resolve()
                            if (out.get("rows") != profile["rows"] or artifact.parent != episode / "backend_artifacts"
                                    or not artifact.name.startswith("development_labels_") or sha(artifact)!=profile["validation_artifact_sha256"]):
                                raise RuntimeError("Validation label artifact did not match the public reference")
            return reply
        yield tools, call


async def run_agent(episode, args, tools, call):
    if args.steps < 1 or args.max_tokens < 1:
        raise ValueError("Budgets must be positive")
    if (episode / "answer.json").exists():
        raise FileExistsError("Use a fresh episode for a new answer")
    key = args.key_file.read_text().strip() if args.key_file else os.environ["PHMFORGE_API_KEY"]
    messages = [{"role":"user","content":(episode / "prompt.txt").read_text()}]
    for step in range(1, args.steps + 1):
        body = {"model":args.model,"messages":messages,"max_tokens":args.max_tokens}
        if tools:
            body["tools"] = [catalog(t) for t in tools]
        response = await asyncio.to_thread(complete, args.base_url, key, body, args.ca)
        choice = response["choices"][0]
        msg = choice["message"]
        with (episode / "api_usage.jsonl").open("a") as log:
            print(json.dumps({"step":step, "finish_reason":choice.get("finish_reason"),
                              "usage":response.get("usage")}), file=log)
        public = {k:v for k,v in msg.items() if k in ("role","content","tool_calls")}
        messages.append(public)
        calls = public.get("tool_calls") or []
        if not calls:
            answer = strict_chat_answer(public.get("content") or "")
            write(episode / "transcript.json", messages)
            if answer is None:
                if choice.get("finish_reason") == "length":
                    raise ValueError("Model output reached its token limit before submission. See api_usage.jsonl.")
                raise ValueError("The final model response did not contain a valid JSON object")
            write(episode / "answer.json", answer)
            print(episode / "answer.json")
            return
        for item in calls:
            f = item["function"]
            try:
                reply = await call(f["name"], json.loads(f["arguments"]))
                out = payload(reply)
            except (KeyError, TypeError, ValueError) as exc:
                out = {"error":str(exc)}
            messages.append({"role":"tool","tool_call_id":item["id"],"content":json.dumps(out,ensure_ascii=False)})
    write(episode / "transcript.json", messages)
    raise TimeoutError("Reached the configured model step budget")


async def dispatch(index, tid, episode, args):
    if args.command == "react":
        from .ibm99_react import run_study
        await run_study(index, tid, episode, args)
        return
    async with open_tools(index, tid, episode, args.tools) as (tools, call):
        if args.command == "check":
            print(json.dumps({"task":tid,"matching_experimental_schema":True,"tools":[t.name for t in tools]}))
        elif args.command == "call":
            reply = await call(args.tool, args.arguments)
            print(json.dumps(payload(reply), ensure_ascii=False))
            if reply.isError:
                raise SystemExit(1)
        elif args.command == "run":
            await run_agent(episode, args, tools, call)
        else:
            server = Server("PHMForge-99 research MCP")
            @server.list_tools()
            async def listed():
                return tools
            @server.call_tool(validate_input=False)
            async def invoke(name, arguments):
                return await call(name, arguments)
            async with stdio_server() as (rd, wr):
                await server.run(rd, wr, server.create_initialization_options())
