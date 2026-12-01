"""The 2026-11-30 shared-tools ReAct baseline, with a remote model transport."""
import asyncio
import hashlib
import json
import os
import time

from .ibm99 import PACKAGE, read, strict_chat_answer, write
from .ibm99_mcp import catalog, open_tools
from .model_api import complete

SYSTEM = ("Solve the task using the actual MCP tools listed in the interface. "
          "Return the final answer as one JSON object, with no markdown. Tool observations are task evidence.")
PROTOCOL = PACKAGE / "resources/ibm99_react_protocol.json"
MAX_REQUESTS = 100_000_000
MAX_TOKENS = 10**12
PER_REPLY = 8192


def seed_for(size, tid, turn):
    recipe = json.dumps([20261129, size, tid, turn], separators=(",", ":")).encode()
    return int(hashlib.sha256(recipe).hexdigest()[:8], 16) % 2147483647


def initial_messages(prompt):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]


def wire_history(messages):
    # The study projected only an unparsable prior call paired with its exact local parser receipt.
    output = list(messages)
    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        for pos, call in enumerate(msg.get("tool_calls", [])):
            raw = call["function"]["arguments"]
            if not isinstance(raw, str) or idx + pos + 1 >= len(messages):
                continue
            try:
                json.loads(raw)
                continue
            except json.JSONDecodeError as err:
                expected = json.dumps({"isError": True, "message": str(err)}, ensure_ascii=False)
            reply = messages[idx + pos + 1]
            if (reply.get("role"), reply.get("tool_call_id"), reply.get("content")) != ("tool", call["id"], expected):
                continue
            if output[idx] is msg:
                output[idx] = {**msg, "tool_calls": list(msg["tool_calls"])}
            arguments = json.dumps({"_unparsed_model_arguments": raw}, ensure_ascii=False)
            output[idx]["tool_calls"][pos] = {**call, "function": {**call["function"], "arguments": arguments}}
    return output


def request_body(model, size, tid, turn, messages, tools, remaining_output=MAX_TOKENS):
    result = {"model": model, "messages": wire_history(messages), "max_tokens": min(PER_REPLY, remaining_output),
              "stream": False, "seed": seed_for(size, tid, turn), "cache_prompt": False}
    if tools:
        result.update(tools=tools, tool_choice="auto")
    return result


def assistant_message(message):
    assistant = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("tool_calls"):
        assistant["tool_calls"] = message["tool_calls"]
    return assistant


def observation(reply):
    out = reply.model_dump(mode="json", exclude_none=True)
    if out.get("structuredContent") is not None:
        out.pop("content", None)
    return out


def tool_message(call, value):
    return {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(value, ensure_ascii=False)}


def retry_message(has_tools):
    text = "Continue with a domain tool if needed, or return just the JSON object." if has_tools else "Return just the JSON object."
    return {"role": "user", "content": text}


async def solve(tid, episode, args, size, seconds, tools, call, trace):
    key = args.key_file.read_text().strip() if args.key_file else os.environ["PHMFORGE_API_KEY"]
    messages = initial_messages((episode / "prompt.txt").read_text())
    names = {t.name for t in tools}
    schema = [catalog(t) for t in tools]
    deadline = time.monotonic() + seconds
    counts = {"requests": 0, "confirmed_responses": 0, "input_tokens": 0, "output_tokens": 0}
    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("The study task wall budget expired")
        return left
    try:
        while counts["requests"] < MAX_REQUESTS and max(counts["input_tokens"], counts["output_tokens"]) < MAX_TOKENS:
            remaining()
            counts["requests"] += 1
            turn = counts["requests"]
            step = trace / f"step_{turn:02d}"
            body = request_body(args.model, size, tid, turn, messages, schema, MAX_TOKENS - counts["output_tokens"])
            write(step / "request.json", body)
            response = await asyncio.to_thread(complete, args.base_url, key, body, args.ca, remaining())
            write(step / "response.json", response)
            if response["model"] != args.model:
                raise ValueError("The selected model and the service response differ")
            counts["confirmed_responses"] += 1
            counts["input_tokens"] += int(response["usage"]["prompt_tokens"])
            counts["output_tokens"] += int(response["usage"]["completion_tokens"])
            msg = assistant_message(response["choices"][0]["message"])
            messages.append(msg)
            calls = msg.get("tool_calls", [])
            for pos, action in enumerate(calls):
                f = action["function"]
                try:
                    arguments = json.loads(f["arguments"])
                    if f["name"] not in names or not isinstance(arguments, dict):
                        raise ValueError("Unknown tool or invalid arguments")
                    reply = await asyncio.wait_for(call(f["name"], arguments), timeout=remaining())
                    value = observation(reply)
                except (TypeError, ValueError) as exc:
                    value = {"isError": True, "message": str(exc)}
                write(step / f"mcp_{pos:02d}.json", value)
                messages.append(tool_message(action, value))
            if calls:
                continue
            answer = strict_chat_answer(msg["content"])
            if answer is not None:
                write(episode / "answer.json", answer)
                return
            messages.append(retry_message(bool(tools)))
        raise TimeoutError("The study request or token budget was exhausted")
    finally:
        write(trace / "usage.json", {**counts, "wall_seconds": seconds, "submitted": (episode / "answer.json").is_file()})


async def run_study(index, tid, episode, args):
    spec = read(PROTOCOL)
    size = next((s for s, name in spec["models"].items() if name == args.model), None)
    if size is None:
        raise ValueError("Use a study model ID: " + ", ".join(spec["models"].values()))
    audit = episode / "mcp_calls.jsonl"
    if ((episode / "answer.json").exists() or (audit.exists() and audit.stat().st_size)
            or any((episode / "backend_artifacts").iterdir()) or (episode / "api_usage.jsonl").exists()):
        raise ValueError("Prepare a fresh episode for the study baseline")
    trace = episode / "react_trace"
    trace.mkdir(exist_ok=False)
    seconds = spec["wall_seconds"][tid]
    async with open_tools(index, tid, episode, args.tools, read_timeout=seconds) as (tools, call):
        await solve(tid, episode, args, size, seconds, tools, call, trace)
    print(episode / "answer.json")
