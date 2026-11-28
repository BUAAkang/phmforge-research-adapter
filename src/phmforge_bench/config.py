"""Run-policy defaults, extracted from previously hardcoded values (2026-11-24).

Precedence: an explicit CLI flag (e.g. ``--timeout``) always overrides these.
The task gateway and the in-sandbox relay import this module too, so timing
policy stays consistent across the outer monitor, the gateway, and the relay.

2026-11-24 (round 2): after fd002/codex died on the 65,536 output-token wall,
every budget that can interrupt a run was doubled and centralized here.
Controlled comparison is off; delivery is the priority.
"""

# Agent session budget in seconds. With ALLOW_RESPONSE_DELAY_IGNORED the
# budget clock stops whenever a model request is waiting for its first
# response byte, so provider-side stalls do not consume the session.
TIMEOUT = 3600

# True: the request -> first-response-byte wait of every model request is
# excluded from TIMEOUT above. False: plain wall-clock budget.
ALLOW_RESPONSE_DELAY_IGNORED = True

# How often the outer monitor re-reads gateway wait accounting, in seconds.
BUDGET_POLL_SECONDS = 1.0

# --- gateway admission budgets (any of these freezes further requests) ---
MAX_REQUESTS = 240              # request count cap (was 120 this round, 40/80 in v05pair)
MAX_INPUT_TOKENS = 24000000     # cumulative input-token admission wall (was 8M; ldm/codex hit it at 78 turns.
                                # 99% of codex cumulative input is cache-hit history resend, so this caps turns,
                                # not information: unique content was only ~81K tokens. 24M ≈ 3x turn headroom.)
MAX_OUTPUT_TOKENS = 262144      # cumulative output-token wall (was 65536 -> 131072; mfpt/codex-02 burned the
                                # full 131072 at 82 requests under reasoning_effort=max and died mid-turn)
MAX_OUTPUT_PER_REQUEST = 16384  # per-request output clamp (was 8192; truncated ldm-02)

# --- transport timeouts that can sever a live session ---
# Upstream (provider) read timeout enforced by the task gateway, in seconds.
# Must stay >= the worst provider stall we are willing to sit out, otherwise
# the delay exclusion never gets to see those waits.
GATEWAY_UPSTREAM_TIMEOUT = 1200

# Idle timeout of the in-sandbox TCP relay, in seconds. The relay sees no
# bytes while a request waits for its first response byte, so this must
# exceed GATEWAY_UPSTREAM_TIMEOUT or the relay cuts the connection first.
RELAY_IDLE_TIMEOUT = 1250

# Codex client stream idle timeout, milliseconds. Same reasoning as
# RELAY_IDLE_TIMEOUT: the client must outlast the gateway's upstream wait.
CODEX_STREAM_IDLE_TIMEOUT_MS = 1220000

# Codex MCP tool-call timeout, seconds. Long but legitimate tool calls
# (cross-validation, slow fits) must not be killed mid-flight.
CODEX_TOOL_TIMEOUT_SEC = 600

# Codex client transport retries (2026-11-24 round 3): three relaxed-policy
# codex cells died because ONE upstream transport error (URLError after a
# ~948 s stall, RemoteDisconnected) ended the session under the old zero-
# retry policy. A blip must no longer be fatal.
CODEX_REQUEST_MAX_RETRIES = 3
CODEX_STREAM_MAX_RETRIES = 3

# dsh client stream idle timeout, milliseconds (route-level streamIdleTimeoutMs;
# dsh default 300,000). Covers only the body-streaming phase, after the
# response headers arrived. The wait for the headers itself is bounded by
# undici's headersTimeout (300 s runtime default), which no dsh setting
# reaches: that one is disabled by the wrapper's preload.mjs, the same
# call pi's cli.js makes at startup. Provider stalls reach ~950 s, and a
# client that gives up early leaves the abandoned gateway handler holding
# its concurrency slot until the upstream first byte; two stalls in one
# session exhausted max_inflight=2 and the next sequential request drew a
# fatal 409 (v05pair-dsh-fd004, v05r2-dsh-mfpt: 2026-11-27/28).
DSH_STREAM_IDLE_TIMEOUT_MS = 1250000

# Gateway concurrency admission (2026-11-24 round 4): opencode fires auxiliary
# requests (title generation, summarization) alongside the main conversation
# request. With max_inflight=1 the second request queued 10 s, then drew a
# 409 that opencode treated as fatal (despite isRetryable=true) -- this killed
# mendeley/oc and femto/oc. Admit one auxiliary request in parallel and let
# genuine bursts queue longer instead of being rejected.
MAX_INFLIGHT = 2
CONCURRENT_QUEUE_SECONDS = 30

# Environment variable name through which the dsh profile's llm-pi-ai route
# reads its credential. The relay ignores the value; the matching dummy value
# is set in the sandbox environment by agent.py.
DSH_RELAY_KEY_ENV = 'PHM_RELAY_KEY'

# Cold-scoring timeout for the agent's frozen submission, seconds. This is
# the last step after a successful session; it must not be the thing that
# loses the result.
SCORE_TIMEOUT = 900
