"""Share a loopback OpenAI-compatible text model through a keyed HTTPS endpoint."""
import argparse
import hashlib
import hmac
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import ssl
import urllib.request
from urllib.parse import urlsplit


CLIENT = re.compile(r"[A-Za-z0-9_-]{1,48}")
TOKEN = re.compile(r"phm_([A-Za-z0-9_-]{1,48})\.([0-9a-f]{64})")
MAX_BODY = 2 * 1024 * 1024
CHAT_FIELDS = set(
    "model messages stream stream_options max_tokens max_completion_tokens temperature top_p "
    "top_k frequency_penalty presence_penalty seed stop response_format tools tool_choice "
    "parallel_tool_calls reasoning_effort cache_prompt n".split()
)


def create_private(path, text):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as fh:
        fh.write(text + "\n")


def key_record(directory, client):
    if not CLIENT.fullmatch(client):
        raise ValueError("Client name must be 1–48 letters, digits, underscores or hyphens")
    return directory / (client + ".sha256")


def issue(directory, client, output):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    record = key_record(directory, client)
    token = "phm_" + client + "." + secrets.token_hex(32)
    create_private(output, token)
    try:
        create_private(record, hashlib.sha256(token.encode("ascii")).hexdigest())
    except BaseException:
        output.unlink()
        raise


def authorized(header, directory):
    scheme, _, key = header.partition(" ")
    match = TOKEN.fullmatch(key)
    if scheme.lower() != "bearer" or not match:
        return False
    try:
        expected = key_record(directory, match[1]).read_text().strip()
    except FileNotFoundError:
        return False
    return hmac.compare_digest(hashlib.sha256(key.encode("ascii")).hexdigest(), expected)


def validate_chat(body, model, max_output):
    if not isinstance(body, dict) or body.get("model") != model:
        raise ValueError("Choose the model listed by GET /v1/models")
    unknown = body.keys() - CHAT_FIELDS
    if unknown:
        raise ValueError("Unsupported chat field: " + ", ".join(sorted(unknown)))
    if body.get("n", 1) != 1 or not isinstance(body.get("stream", False), bool):
        raise ValueError("Use n=1 and a boolean stream flag")
    if "max_tokens" in body and "max_completion_tokens" in body:
        raise ValueError("Supply one output limit")
    count = body.pop("max_completion_tokens", body.get("max_tokens", max_output))
    if type(count) is not int or not 1 <= count <= max_output:
        raise ValueError(f"Output limit must be 1–{max_output}")
    body["max_tokens"] = count
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Supply a nonempty messages array")
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in ("system","developer","user","assistant","tool"):
            raise ValueError("Invalid message role")
        content = msg.get("content")
        if content is None and msg["role"] == "assistant" and msg.get("tool_calls"):
            continue
        if isinstance(content, str):
            continue
        if not isinstance(content, list) or not all(isinstance(p, dict) and p.get("type") == "text"
                                                    and isinstance(p.get("text"), str) for p in content):
            raise ValueError("Only text content and function tool calls are supported")
    tools = body.get("tools", [])
    if not isinstance(tools, list) or not all(isinstance(t, dict) and t.get("type") == "function"
                                              and isinstance(t.get("function"), dict) for t in tools):
        raise ValueError("Only client-executed function tools are supported")


def invalid_number(value):
    raise ValueError(f"Invalid JSON number: {value}")


def build_app(args):
    import asyncio
    from contextlib import asynccontextmanager
    import httpx
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse, Response, StreamingResponse
    from starlette.routing import Route

    backend = urlsplit(args.upstream)
    if (backend.scheme != "http" or not backend.hostname or not ipaddress.ip_address(backend.hostname).is_loopback
            or backend.username or backend.password or backend.path not in ("", "/") or backend.query or backend.fragment):
        raise ValueError("Upstream must be a fixed loopback HTTP origin")
    if args.max_active < 1 or args.max_output < 1:
        raise ValueError("Concurrency and output limits must be positive")

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(base_url=args.upstream.rstrip("/"), trust_env=False,
                                     follow_redirects=False, timeout=httpx.Timeout(3600, connect=5)) as client:
            app.state.client = client
            app.state.slots = asyncio.Semaphore(args.max_active)
            yield

    def error(status, message, headers=None):
        return JSONResponse({"error": {"message": message}}, status_code=status, headers=headers)

    def denied(request):
        if not authorized(request.headers.get("authorization", ""), args.keys_dir):
            return error(401, "Invalid API key", {"WWW-Authenticate": "Bearer"})
        return None

    async def models(request):
        rejection = denied(request)
        if rejection is not None:
            return rejection
        try:
            resp = await request.app.state.client.get("/v1/models")
            resp.raise_for_status()
            found = any(m["id"] == args.model for m in resp.json()["data"])
        except (httpx.HTTPError, KeyError, ValueError, TypeError):
            found = False
        if not found:
            return error(503, "Configured model is offline")
        return JSONResponse({"object": "list", "data": [{"object": "model", "id": args.model, "owned_by": "local"}]})

    class Relay(StreamingResponse):
        async def __call__(self, scope, receive, send):
            try:
                await super().__call__(scope, receive, send)
            finally:
                try:
                    await self.upstream_response.aclose()
                finally:
                    self.slot.release()

    async def chat(request):
        rejection = denied(request)
        if rejection is not None:
            return rejection
        if request.headers.get("content-type", "").split(";")[0].lower() != "application/json":
            return error(415, "Use application/json")
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > MAX_BODY:
                return error(413, "Request body too large")
            raw.extend(chunk)
        try:
            body = json.loads(raw, parse_constant=invalid_number)
            # JSON exponents can also overflow to infinity without parse_constant.
            json.dumps(body, allow_nan=False)
            validate_chat(body, args.model, args.max_output)
        except (ValueError, UnicodeError, RecursionError) as exc:
            return error(400, str(exc))
        slots = request.app.state.slots
        if slots.locked():
            return error(429, "All inference slots are busy", {"Retry-After": "2"})
        await slots.acquire()
        client = request.app.state.client
        try:
            outgoing = client.build_request("POST", "/v1/chat/completions", json=body)
            upstream = await client.send(outgoing, stream=True)
        except httpx.HTTPError:
            slots.release()
            return error(502, "Model backend unavailable")
        except BaseException:
            slots.release()
            raise
        if body.get("stream") and upstream.is_success:
            relay = Relay(upstream.aiter_bytes(), media_type="text/event-stream",
                          headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
            relay.upstream_response, relay.slot = upstream, slots
            return relay
        try:
            return Response(await upstream.aread(), status_code=upstream.status_code,
                            media_type="application/json", headers={"Cache-Control": "no-store"})
        except httpx.HTTPError:
            return error(502, "Model backend interrupted")
        finally:
            try:
                await upstream.aclose()
            finally:
                slots.release()

    return Starlette(routes=[Route("/v1/models", models), Route("/v1/chat/completions", chat, methods=["POST"])],
                     lifespan=lifespan)


def complete(base_url, key, payload, ca=None, timeout=600):
    endpoint = urlsplit(base_url)
    local = endpoint.hostname in ("localhost", "127.0.0.1", "::1")
    if (not endpoint.hostname or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment
            or endpoint.scheme not in (("http","https") if local else ("https",))):
        raise ValueError("Use a verified HTTPS URL or a loopback endpoint")
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None
    handlers = [NoRedirect(), urllib.request.HTTPSHandler(
        context=ssl.create_default_context(cafile=str(ca) if ca else None))]
    if local:
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(base_url.rstrip("/")+"/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer "+key})
    with opener.open(req, timeout=timeout) as response:
        return json.load(response)


def infer(base_url, key, model, prompt, ca=None, max_tokens=256):
    return complete(base_url, key, {"model": model, "messages": [{"role": "user", "content": prompt}],
                                   "max_tokens": max_tokens}, ca)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    gen = commands.add_parser("issue", help="Issue a new key to a private file")
    gen.add_argument("--keys-dir", type=Path, required=True)
    gen.add_argument("--client", required=True)
    gen.add_argument("--output", type=Path, required=True)
    rev = commands.add_parser("revoke", help="Revoke a key for subsequent requests")
    rev.add_argument("--keys-dir", type=Path, required=True)
    rev.add_argument("--client", required=True)
    serve = commands.add_parser("serve", help="Serve /v1/models and /v1/chat/completions")
    serve.add_argument("--keys-dir", type=Path, required=True)
    serve.add_argument("--upstream", required=True)
    serve.add_argument("--model", required=True)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=48443)
    serve.add_argument("--cert", type=Path)
    serve.add_argument("--tls-key", type=Path)
    serve.add_argument("--max-active", type=int, default=4)
    serve.add_argument("--max-output", type=int, default=8192)
    call = commands.add_parser("infer", help="Make one authenticated text completion")
    call.add_argument("--base-url", required=True)
    call.add_argument("--key-file", type=Path)
    call.add_argument("--ca", type=Path)
    call.add_argument("--model", required=True)
    call.add_argument("--prompt", required=True)
    call.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args(argv)
    if args.cmd == "issue":
        issue(args.keys_dir, args.client, args.output)
        print("Issued private key file:", args.output)
    elif args.cmd == "revoke":
        key_record(args.keys_dir, args.client).unlink()
        print("Revoked client:", args.client)
    elif args.cmd == "infer":
        key = args.key_file.read_text().strip() if args.key_file else os.environ["PHMFORGE_API_KEY"]
        print(json.dumps(infer(args.base_url, key, args.model, args.prompt, args.ca, args.max_tokens), ensure_ascii=False))
    else:
        if bool(args.cert) != bool(args.tls_key) or (not ipaddress.ip_address(args.host).is_loopback and not args.cert):
            parser.error("An external listener requires both --cert and --tls-key")
        if not args.keys_dir.is_dir():
            parser.error("Issue an API key before starting the service")
        import uvicorn
        uvicorn.run(build_app(args), host=args.host, port=args.port, proxy_headers=False, access_log=False,
                    ssl_certfile=str(args.cert) if args.cert else None,
                    ssl_keyfile=str(args.tls_key) if args.tls_key else None)


if __name__ == "__main__":
    main()
