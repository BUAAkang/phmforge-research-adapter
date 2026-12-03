"""A hand-written plan-and-execute agent for the isolated numeric tasks.

Only the control flow differs from the coding CLIs: the session prompt, sandbox,
tools, cold scoring and budgets are theirs too. This controller runs outside the
sandbox and calls DeepSeek's chat-completions API directly; every tool call goes
to planexec_worker.py inside the sandbox, so the credential and the network stay
out of the agent's reach.
"""
from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import queue
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from . import config as run_config
from .agent import session_prompt
from .data import file_sha256, write_json
from .ibm99_scoring import strict_chat_answer
from .runner import _ready, evaluate, train_reference, workspace

FLAVOR = 'planexec'
VERSION = 'planexec 0.1 (hand-written)'
DEFAULT_MAX_STEPS = 30
MAX_CALLS_PER_STEP = 4
MAX_PLAN_STEPS = 12
LOCAL_TOOLS = ('bash', 'read_file', 'write_file')
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
BACKOFF = (2, 5, 10)
OBSERVATION_CAP = 4000          # characters of one tool observation kept in the step history
HISTORY_CAP = 60_000            # ... and for the whole history shown in a prompt; the oldest steps shrink to one line

PLANNER_SYSTEM = (
    "You are the PLANNER of a plan-and-execute agent working on a numerical prognostics task. "
    "Read the goal and the available tools, then write a short plan that leads to the required "
    "deliverable: a complete executable submission in /app/submission. Prefer few, concrete, "
    "verifiable steps (inspect the task and data, establish a baseline, improve, validate, finalize). "
    'Return exactly one JSON object of the form {"steps": ["step 1", "step 2", ...]} with 3 to 8 steps '
    "and no other text.")

EXECUTOR_SYSTEM = (
    "You are the EXECUTOR of a plan-and-execute agent. You carry out ONE step of the current plan. "
    "Use the tools to act: run code with bash, inspect files with read_file, save files with write_file, "
    "or call the PHMForge MCP tools. Work only inside /app, keep temporary files under /app/.runtime, "
    f"and never use final test data. Make at most {MAX_CALLS_PER_STEP} tool calls for this step, all in this "
    "one response and in the order they should run. You will not see any result until the step is over, so a "
    "step that needs a script must write it and run it in the same response. Then stop; the replanner reviews "
    "the observations and decides what happens next. Do not start work that belongs to other steps.")

REPLANNER_SYSTEM = (
    "You are the REPLANNER of a plan-and-execute agent. You see the goal, the plan and what each "
    "executed step observed. Decide what happens next. If the deliverable is complete (an executable "
    "submission with solution.py and every model file it needs is saved in /app/submission and was "
    'checked to run), return {"response": {"summary": "...", "limitations": "..."}}. Otherwise '
    'return {"steps": ["next step", ...]} with only what still has to be done. An executed step is '
    "behind you: never repeat it, and never add a step whose only purpose is to see its output again. "
    "The observations are excerpts of the tool outputs, shortened for your review; an excerpt never "
    "means that a step failed or left something unread. Reply with exactly one JSON object and no "
    "other text.")

FORMAT_REMINDER = {
    'planner': 'The object must look like {"steps": ["...", ...]}.',
    'replanner': 'The object must be either {"response": {"summary": "...", "limitations": "..."}} '
                 'or {"steps": ["...", ...]}.'}


class BudgetExhausted(Exception):
    """A run budget (requests, tokens or wall clock) ran out."""


class PlanFormatError(Exception):
    """The planner or replanner did not return a usable JSON object."""


class TransportError(Exception):
    def __init__(self, message, retryable):
        super().__init__(message)
        self.retryable = retryable


class ToolError(Exception):
    """A tool reported an error; the agent sees it as an observation."""
    def __init__(self, error_type, message):
        super().__init__(message)
        self.info = dict(isError=True, error_type=error_type, message=message)


class WorkerExited(Exception):
    """The sandboxed tool server closed its end of the pipe."""


# --- model wire format -------------------------------------------------------

def parse_stream(raw):
    events = []
    for line in raw.decode('utf-8', errors='replace').splitlines():
        if not line.startswith('data: '):
            continue
        data = line[6:].strip()
        if data == '[DONE]':
            continue
        try:
            events.append(json.loads(data))
        except ValueError:
            pass
    return events


def assemble(events):
    """Fold chat-completions stream deltas into one assistant message plus usage."""
    content, reasoning, calls, order = [], [], {}, []
    finish = usage = model = None
    for event in events:
        model = event.get('model') or model
        if event.get('usage'):
            usage = event['usage']
        for choice in event.get('choices') or []:
            finish = choice.get('finish_reason') or finish
            delta = choice.get('delta') or {}
            content.append(delta.get('content') or '')
            reasoning.append(delta.get('reasoning_content') or '')
            for part in delta.get('tool_calls') or []:
                index = part.get('index', 0)
                if index not in calls:
                    calls[index] = {'id': '', 'type': 'function', 'function': {'name': '', 'arguments': ''}}
                    order.append(index)
                function = part.get('function') or {}
                calls[index]['id'] += part.get('id') or ''
                calls[index]['function']['name'] += function.get('name') or ''
                calls[index]['function']['arguments'] += function.get('arguments') or ''
    return dict(content=''.join(content), reasoning=''.join(reasoning), finish_reason=finish,
                tool_calls=[calls[i] for i in order], usage=usage, model=model)


def https_transport():
    """Direct connection: no proxy, no redirects, verified TLS (as the task gateway)."""
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect(),
                                         urllib.request.HTTPSHandler(context=ssl.create_default_context()))
    return lambda request, timeout: opener.open(request, timeout=timeout)


class ModelClient:
    """Chat-completions client with the gateway's admission rules, clock and ledger."""

    def __init__(self, run, base_url, model, budgets, reasoning_effort=None, key=None,
                 transport=None, sleep=time.sleep, retries=run_config.CODEX_REQUEST_MAX_RETRIES):
        endpoint = urlsplit(base_url)
        local = endpoint.hostname in ('localhost', '127.0.0.1', '::1')
        if (not endpoint.hostname or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment
                or endpoint.scheme not in (('http', 'https') if local else ('https',))):
            raise ValueError('Model base URL must be HTTPS and contain no credentials, query, or fragment')
        self.key = key if key is not None else os.environ.get('DEEPSEEK_API_KEY')
        if not self.key:
            raise ValueError('Set DEEPSEEK_API_KEY in the environment of the outer process')
        self.url, self.model, self.budgets = base_url.rstrip('/')+'/chat/completions', model, budgets
        self.reasoning_effort = reasoning_effort
        self.transport = transport or https_transport()
        self.sleep, self.retries = sleep, retries
        self.folder = run/'model_gateway/agent'
        self.folder.mkdir(parents=True)
        self.state = dict(job='agent', requests=0, input_tokens=0, output_tokens=0, inflight=False,
                          inflight_count=0, reserved_output_tokens=0, peak_inflight=0,
                          response_wait_seconds=0.0, pending_wait_starts=[], active=True,
                          returned_model_ids=[], credential_in_agent=False, transport='chat/completions')
        self.save()

    def save(self):
        write_json(self.folder/'status.json', self.state)

    def _admit(self):
        if (self.state['requests'] >= self.budgets['max_requests']
                or self.state['input_tokens'] >= self.budgets['max_input_tokens']
                or self.state['output_tokens'] >= self.budgets['max_output_tokens']):
            raise BudgetExhausted('Task model budget exhausted')

    def chat(self, messages, tools=None, phase='', step=None, timeout=run_config.GATEWAY_UPSTREAM_TIMEOUT):
        """One assistant turn. Retries transient transport failures like the coding CLIs do."""
        for attempt in range(self.retries+1):
            self._admit()
            body = {'model': self.model, 'messages': messages, 'stream': True,
                    'stream_options': {'include_usage': True},
                    'max_tokens': min(self.budgets['max_output_per_request'],
                                      self.budgets['max_output_tokens']-self.state['output_tokens'])}
            if tools:
                body.update(tools=tools, tool_choice='auto')
            if self.reasoning_effort:
                body['reasoning_effort'] = self.reasoning_effort
            try:
                return self._send(body, phase, step, timeout)
            except TransportError as error:
                if attempt >= self.retries or not error.retryable:
                    raise
                self.sleep(BACKOFF[min(attempt, len(BACKOFF)-1)])

    def _send(self, body, phase, step, timeout):
        serial = self.state['requests']+1
        safe = json.dumps(body, ensure_ascii=False).encode()
        (self.folder/f'{serial:03d}_request.json').write_bytes(safe)
        self.state.update(requests=serial, inflight=True, inflight_count=1,
                          peak_inflight=max(self.state['peak_inflight'], 1))
        receipt = dict(job='agent', sequence=serial, model_requested=self.model, phase=phase, step=step,
                       request_sha256=hashlib.sha256(safe).hexdigest(), transport='chat/completions')
        started = time.monotonic()
        # The budget clock skips this interval: the request now waits for the provider's first byte.
        self.state['pending_wait_starts'] = [started]
        self.save()
        raw, assembled, failure = b'', None, None
        try:
            request = urllib.request.Request(self.url, data=safe, method='POST', headers={
                'Authorization': 'Bearer '+self.key, 'Content-Type': 'application/json',
                'Accept': 'text/event-stream'})
            with self.transport(request, timeout=timeout) as response:
                receipt['upstream_status'] = response.status
                # First response byte arrived: the budget clock resumes; book the wait as excluded time.
                receipt['response_wait_seconds'] = time.monotonic()-started
                self.state['response_wait_seconds'] += receipt['response_wait_seconds']
                self.state['pending_wait_starts'] = []
                self.save()
                raw = response.read()
            assembled = assemble(parse_stream(raw))
            if not assembled['finish_reason'] or not assembled['usage']:
                failure = TransportError('The model stream ended before it was complete', True)
        except urllib.error.HTTPError as error:
            body_text = error.read().replace(self.key.encode(), b'[REDACTED]')
            (self.folder/f'{serial:03d}_provider_error.txt').write_bytes(body_text)
            failure = TransportError(f'HTTP {error.code}', error.code in RETRY_STATUS)
            receipt.update(upstream_status=error.code, error_type='HTTPError', error=str(failure))
        except (urllib.error.URLError, http.client.HTTPException, OSError, TransportError) as error:
            failure = TransportError(f'{type(error).__name__}: {error}', True)
            receipt.update(error_type=type(error).__name__, error=str(failure).replace(self.key, '[REDACTED]'))
        except Exception as error:   # anything else is a client bug: record it, never retry it
            failure = TransportError(f'{type(error).__name__}: {error}', False)
            receipt.update(error_type=type(error).__name__, error=str(failure).replace(self.key, '[REDACTED]'))
        (self.folder/f'{serial:03d}_response.sse').write_bytes(raw.replace(self.key.encode(), b'[REDACTED]'))
        self.state.update(inflight=False, inflight_count=0, pending_wait_starts=[])
        if failure is not None:
            receipt['error'] = str(failure)
        else:
            usage = assembled['usage']
            used = int(usage.get('prompt_tokens', 0)), int(usage.get('completion_tokens', 0))
            receipt.update(usage=dict(input_tokens=used[0], output_tokens=used[1],
                                      prompt_tokens=used[0], completion_tokens=used[1],
                                      prompt_cache_hit_tokens=usage.get('prompt_cache_hit_tokens', 0),
                                      reasoning_tokens=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens')),
                           returned_model_ids=[assembled['model']] if assembled['model'] else [],
                           response_sha256=hashlib.sha256(raw).hexdigest())
            self.state['input_tokens'] += used[0]
            self.state['output_tokens'] += used[1]
            self.state['returned_model_ids'] = sorted(set(self.state['returned_model_ids']+receipt['returned_model_ids']))
        self.save()
        write_json(self.folder/f'{serial:03d}_receipt.json', receipt)
        if failure is not None:
            raise failure
        message = {'role': 'assistant', 'content': assembled['content']}
        if assembled['tool_calls']:
            message['tool_calls'] = assembled['tool_calls']
        return dict(sequence=serial, message=message, reasoning=assembled['reasoning'],
                    finish_reason=assembled['finish_reason'], usage=receipt['usage'],
                    wait_seconds=receipt['response_wait_seconds'])

    def close(self):
        self.state['active'] = False
        self.save()


# --- sandboxed tools ---------------------------------------------------------

def sandbox_arguments(ws, root, tool_timeout):
    """The coding-agent sandbox (agent.py) without CLI, relay and gateway mounts."""
    bwrap = shutil.which('bwrap')
    if not bwrap:
        raise FileNotFoundError('bubblewrap is required for isolated agent execution')
    tools = Path(__file__).resolve().parents[1]
    args = [bwrap, '--unshare-user', '--unshare-pid', '--unshare-ipc', '--unshare-uts', '--unshare-net',
            '--die-with-parent', '--new-session', '--clearenv']
    mounted = set()
    def bind(path):
        path = Path(os.path.abspath(path)); resolved = path.resolve()
        if str(path) in mounted:
            return
        if resolved == Path('/') or root.is_relative_to(resolved) or resolved.is_relative_to(root):
            raise ValueError('Runtime bind would expose the evaluation data root')
        args.extend(['--ro-bind', str(path), str(path)])
        mounted.add(str(path))
    for path in [Path(p) for p in ['/usr', '/bin', '/sbin', '/lib', '/lib64', '/etc'] if Path(p).exists()]:
        bind(path)
    extras = []
    for value in os.environ.get('PYTHONPATH', '').split(os.pathsep):
        if value:
            extra = Path(value).resolve()
            if not extra.is_dir() or extra == Path('/') or root.is_relative_to(extra) or extra.is_relative_to(root):
                raise ValueError('Unsafe PYTHONPATH entry in agent runtime')
            extras.append(extra)
            bind(extra)
    for path in [Path(sys.prefix), Path(sys.base_prefix)]:
        bind(path)
    args += ['--ro-bind', str(tools), '/tools', '--bind', str(ws), '/app',
             '--ro-bind', str(ws/'data'), '/app/data', '--ro-bind', str(ws/'data'), '/data',
             '--dir', '/home/agent', '--proc', '/proc', '--dev', '/dev', '--chdir', '/app', '--remount-ro', '/']
    env = {'HOME': '/home/agent', 'PATH': str(Path(sys.executable).parent)+':/usr/bin:/bin',
           'PYTHONPATH': ':'.join(['/tools', *[str(p) for p in extras]]),
           'PYTHONDONTWRITEBYTECODE': '1', 'TMPDIR': '/app/.runtime/tmp', 'TMP': '/app/.runtime/tmp',
           'TEMP': '/app/.runtime/tmp', 'MPLCONFIGDIR': '/app/.runtime/mpl', 'XDG_CACHE_HOME': '/app/.runtime/xdg',
           'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '2'}
    for name, value in env.items():
        args += ['--setenv', name, value]
    args += [str(Path(os.path.abspath(sys.executable))), '-B', '/tools/planexec_worker.py',
             '--workspace', '/app', '--data', '/data', '--output', '/app/artifacts',
             '--tool-timeout', str(tool_timeout)]
    return args, env


class SandboxWorker:
    def __init__(self, arguments, stderr_path):
        self.log = open(stderr_path, 'w')
        self.process = subprocess.Popen(arguments, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.log, env={'PATH': '/usr/bin:/bin'})
        self.lines = queue.Queue()
        self.serial = 0
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def call(self, tool, arguments, timeout):
        self.serial += 1
        self.process.stdin.write(json.dumps({'id': self.serial, 'tool': tool, 'arguments': arguments},
                                            ensure_ascii=False).encode()+b'\n')
        self.process.stdin.flush()
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f'{tool} exceeded the remaining wall budget') from None
        if line is None:
            raise WorkerExited(f'The sandboxed tool server exited with status {self.process.poll()}')
        answer = json.loads(line)
        if answer.get('id') != self.serial:
            raise WorkerExited('The sandboxed tool server answered out of order')
        if not answer.get('ok'):
            raise ToolError(answer.get('error_type'), answer.get('error'))
        return answer['result'], answer.get('elapsed_seconds')

    def close(self):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait()
        self.log.close()


# --- plan -> execute -> replan ------------------------------------------------

def clip(text, cap):
    text = str(text)
    return text if len(text) <= cap else text[:cap//2]+'\n…\n'+text[-cap//2:]+'\n[truncated]'


def observation_text(tool, arguments, result):
    if tool == 'bash':
        return clip(f"$ {arguments.get('command', '')}\nexit code: {result['exit_code']}"
                    f"{' (timed out)' if result['timed_out'] else ''}\n{result['stdout']['text']}"
                    f"\n{result['stderr']['text']}", OBSERVATION_CAP)
    return clip(json.dumps(result, ensure_ascii=False, default=str), OBSERVATION_CAP)


def history_text(history):
    """The executed steps with their observations, oldest first.

    The newest steps keep their full observations. Once the text would pass HISTORY_CAP the oldest
    steps shrink to one line, so a prompt stays bounded while every executed step stays listed.
    """
    full, used, brief = [], 0, []
    for record in reversed(history):
        block = f"Step {record['step']} (\"{record['text']}\")\n" + '\n'.join(
            f"  - {call['tool']}: {call['observation']}" for call in record['calls'])
        if full and used+len(block) > HISTORY_CAP:
            brief.append(f"Step {record['step']} (\"{record['text']}\"): {len(record['calls'])} tool call(s), "
                         'observations omitted from this review')
        else:
            full.append(block)
            used += len(block)
    return '\n\n'.join(brief[::-1]+full[::-1]) or '(nothing executed yet)'


def executor_message(goal, steps, position, history):
    plan = '\n'.join(f'{n}. {text}' for n, text in enumerate(steps, 1))
    user = (f"# Goal\n{goal}\n\n# Current plan\n{plan}\n\n# Your step\nStep {position}: {steps[position-1]}\n\n"
            f"# Observations so far\n{history_text(history)}")
    return [{'role': 'system', 'content': EXECUTOR_SYSTEM}, {'role': 'user', 'content': user}]


def replanner_text(goal, steps, history, max_steps):
    """The user turn for the replanner: goal, plan, step budget and every executed step with its observations."""
    plan = '\n'.join(f'{n}. {text}' for n, text in enumerate(steps, 1))
    return (f"# Goal\n{goal}\n\n# Plan\n{plan}\n\n# Step budget\n{len(history)} of at most {max_steps} steps "
            f"executed.\n\n# Executed steps and observations\n{history_text(history)}")


def plan_shape(value):
    steps = value.get('steps') if isinstance(value, dict) else None
    if (not isinstance(steps, list) or not steps or len(steps) > MAX_PLAN_STEPS
            or not all(isinstance(item, str) and item.strip() for item in steps)):
        return 'steps must be a non-empty list of short strings'
    return None


def decision_shape(value):
    if not isinstance(value, dict) or ('response' in value) == ('steps' in value):
        return 'return either response or steps, not both and not neither'
    if 'response' in value:
        return None if isinstance(value['response'], dict) else 'response must be an object'
    return plan_shape(value)


def solve(client, worker, tools, goal, max_steps, replan, trace, events, remaining):
    """Run plan -> execute -> replan. Returns (outcome, final plan, response)."""
    def wait():
        left = remaining()
        if left <= 0:                      # the wall callback may report exhaustion instead of raising
            raise BudgetExhausted('The session wall budget expired')
        return min(left, run_config.GATEWAY_UPSTREAM_TIMEOUT)
    schemas = [dict(type='function', function=dict(name=name, description=spec['description'],
                                                   parameters=spec['inputSchema'])) for name, spec in tools.items()]
    def display(name):
        return name if name in LOCAL_TOOLS else 'mcp__phmforge__'+name

    def json_call(system, user, phase, step, shape):
        """Planner/replanner turn; one corrective retry when the JSON is missing or malformed."""
        messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]
        for attempt in (1, 2):
            reply = client.chat(messages, None, phase, step, wait())
            value = strict_chat_answer(reply['message']['content'])
            problem = 'Return exactly one JSON object and no other text.' if value is None else shape(value)
            if problem is None:
                return value, reply
            if attempt == 2:
                raise PlanFormatError(f'{phase} output is unusable: {problem}')
            messages = messages+[reply['message'], {'role': 'user', 'content': problem+' '+FORMAT_REMINDER[phase]}]

    catalog = '\n'.join(f"- {name}: {spec['description']}" for name, spec in tools.items())
    plan, reply = json_call(PLANNER_SYSTEM, f"# Goal\n{goal}\n\n# Available tools\n{catalog}\n\n"
                            f"# Step budget\nAt most {max_steps} steps will be executed in this session.",
                            'planner', 0, plan_shape)
    steps = plan['steps']
    write_json(trace/'plan.json', dict(sequence=reply['sequence'], steps=steps, reasoning=reply['reasoning']))
    history, outcome, response, position = [], 'steps_exhausted', None, 1
    for index in range(1, max_steps+1):          # index counts executed steps; position indexes the current plan
        if position > len(steps):
            outcome = 'plan_completed'
            break
        remaining()
        text = steps[position-1]
        reply = client.chat(executor_message(goal, steps, position, history), schemas, 'executor', index, wait())
        folder = trace/f'step_{index:02d}'
        write_json(folder/'executor.json', dict(sequence=reply['sequence'], step=text, message=reply['message'],
                                                reasoning=reply['reasoning'], finish_reason=reply.get('finish_reason')))
        record = dict(step=index, text=text, calls=[])
        calls = reply['message'].get('tool_calls') or []
        if not calls:
            record['calls'].append(dict(tool='(no tool call)', arguments=None, elapsed_seconds=None,
                                        observation=reply['message']['content'] or '(the executor returned nothing)'))
        for offset, call in enumerate(calls):
            if offset >= MAX_CALLS_PER_STEP:   # said, but not run: say so where the replanner will read it
                record['calls'].append(dict(tool=display(call['function']['name']), arguments=None, elapsed_seconds=None,
                                            observation=f'(not executed: one step fits at most {MAX_CALLS_PER_STEP} tool calls)'))
                continue
            name, arguments, elapsed = call['function']['name'], {}, None
            call_id = f's{index:02d}c{offset}'
            events.write(json.dumps({'type': 'tool_call', 'callId': call_id, 'tool': display(name)})+'\n')
            try:
                arguments = json.loads(call['function']['arguments'])
                if not isinstance(arguments, dict):
                    raise ValueError('Tool arguments must be a JSON object')
                result, elapsed = worker.call(name, arguments, remaining())
            except ToolError as error:
                result = error.info
            except ValueError as error:
                result = dict(isError=True, message=str(error))
            observation = observation_text(name, arguments, result)
            write_json(folder/f'tool_{offset:02d}.json', dict(tool=name, arguments=arguments, result=result,
                                                                elapsed_seconds=elapsed))
            failed = (name == 'bash' and isinstance(result, dict) and result.get('exit_code') != 0) or (
                isinstance(result, dict) and result.get('isError'))
            events.write(json.dumps({'type': 'tool_result', 'callId': call_id,
                                     'status': 'error' if failed else 'completed', 'result': observation})+'\n')
            record['calls'].append(dict(tool=display(name), arguments=arguments, observation=observation,
                                        elapsed_seconds=elapsed))
        if reply.get('finish_reason') == 'length':   # the reasoning ate the per-request output limit
            record['calls'].append(dict(tool='(output limit)', arguments=None, elapsed_seconds=None,
                                        observation='The response reached the per-request output limit and was cut; '
                                                    'calls or text after the cut are missing'))
        history.append(record)
        if not replan:
            position += 1
            continue
        decision, reply = json_call(REPLANNER_SYSTEM, replanner_text(goal, steps, history, max_steps), 'replanner',
                                    index, decision_shape)
        write_json(folder/'replan.json', dict(sequence=reply['sequence'], decision=decision, reasoning=reply['reasoning']))
        if 'response' in decision:
            outcome, response = 'response', decision['response']
            break
        steps, position = decision['steps'], 1   # the revised plan is executed from its first step
    return outcome, steps, response


# --- one run -----------------------------------------------------------------

def run_planexec(data_root, run_dir, base_url, epochs=1, timeout=run_config.TIMEOUT,
                 max_requests=run_config.MAX_REQUESTS, max_input_tokens=run_config.MAX_INPUT_TOKENS,
                 max_output_tokens=run_config.MAX_OUTPUT_TOKENS,
                 max_output_per_request=run_config.MAX_OUTPUT_PER_REQUEST, smoke=False, max_steps=DEFAULT_MAX_STEPS,
                 replan=True, reasoning_effort=None, model='deepseek-flash'):
    """Plan, execute and replan inside the coding-agent sandbox; then cold-score the submission."""
    root, meta = _ready(data_root)
    run = Path(run_dir).resolve()
    if run.exists():
        raise FileExistsError(run)
    if run.is_relative_to(root) or root.is_relative_to(run):
        raise ValueError('Run directory and evaluation data root must be separate')
    if min(epochs, timeout, max_requests, max_input_tokens, max_output_tokens, max_output_per_request, max_steps) < 1:
        raise ValueError('All training, time, and model budgets must be positive')
    if not os.environ.get('DEEPSEEK_API_KEY'):
        raise ValueError('Set DEEPSEEK_API_KEY in the environment of the outer process')
    budgets = dict(max_requests=max_requests, max_input_tokens=max_input_tokens, max_output_tokens=max_output_tokens,
                   max_output_per_request=max_output_per_request)
    run.mkdir(parents=True)
    ws = run/'workspace'
    for name in ['logs', 'planexec_trace']:
        (run/name).mkdir()
    client = ModelClient(run, base_url, model, budgets, reasoning_effort)
    write_json(run/'PROTOCOL.json', {
        'task_id': meta['task_id'], 'dataset': meta['dataset'], 'model_requested': model,
        'provider_base_url': base_url.rstrip('/'),
        'model_transport': 'direct chat/completions; only the outer controller can reach the provider',
        'cli_flavor': FLAVOR, 'cli_version': VERSION, 'cli_sha256': file_sha256(Path(__file__)),
        'timeout_seconds': timeout, 'response_delay_ignored': True,
        'timeout_clock': 'wall-clock minus model request first-byte wait',
        'request_timeout': run_config.GATEWAY_UPSTREAM_TIMEOUT, **budgets,
        'network': 'isolated sandbox for the agent and its tools',
        'development_data': 'training and development only', 'final_observations_and_labels_in_development': False,
        'starter': 'genuinely fitted reference, independently replaceable', 'starter_epochs': epochs,
        'mode': 'engineering smoke test' if smoke else 'open research task',
        'planexec': {'max_steps': max_steps, 'replan': replan,
                     'reasoning_effort': reasoning_effort or 'model default',
                     'tools': ['bash', 'read_file', 'write_file', 'the PHMForge MCP tools of the task']},
        'actual_returned_model_ids': 'see model_gateway status and receipts',
        'scope': 'engineering / research adaptation, not an official PHMForge score',
        'created_utc': datetime.now(timezone.utc).isoformat()})
    workspace(root, ws)
    starter = train_reference(root, ws/'submission', epochs)
    for name in ['tmp', 'mpl', 'xdg']:
        (ws/'.runtime'/name).mkdir(parents=True)
    (ws/'AGENTS.md').write_text('Use only the provided training and development files. Keep all temporary files in /app/.runtime. Final inputs, labels and scores are unavailable. Submit executable code and any model files under /app/submission.\n')
    goal = session_prompt(timeout, smoke)
    (run/'PROMPT.txt').write_text(goal+'\n')
    args, env = sandbox_arguments(ws, root, run_config.CODEX_TOOL_TIMEOUT_SEC)
    write_json(run/'ISOLATION.json', {'arguments': args, 'agent_environment': env, 'credential_in_agent': False})
    started = time.monotonic()
    def remaining():
        left = timeout-(time.monotonic()-started)+client.state['response_wait_seconds']
        if left <= 0:
            raise BudgetExhausted('The session wall budget expired')
        return left
    (run/'logs/gateway_stderr.log').write_text('')   # no gateway process; the acceptance script reads it
    events = open(run/'logs/agent_events.jsonl', 'w')
    worker = SandboxWorker(args, run/'logs/agent_stderr.log')
    outcome, error, steps, response = 'error', None, [], None
    try:
        tools, _ = worker.call('list_tools', {}, 120)
        outcome, steps, response = solve(client, worker, tools, goal, max_steps, replan,
                                         run/'planexec_trace', events, remaining)
    except (BudgetExhausted, TimeoutError) as failure:
        outcome, error = 'budget_exhausted', f'{type(failure).__name__}: {failure}'
    except Exception as failure:   # always leave a RUN.json behind; the trace holds the details
        error = f'{type(failure).__name__}: {failure}'
    finally:
        events.write(json.dumps({'type': 'turn_end', 'reason': outcome})+'\n')
        events.close()
        worker.close()
        client.close()
    state = client.state
    report = {'status': 'completed' if outcome == 'response' else outcome, 'task_id': meta['task_id'],
              'smoke_mode': smoke, 'starter_training': starter, 'agent_elapsed_seconds': time.monotonic()-started,
              'excluded_response_wait_seconds': round(state['response_wait_seconds'], 1),
              'returned_models_and_usage': 'model_gateway/agent/status.json',
              'planexec': {'outcome': outcome, 'final_plan': steps, 'response': response, 'error': error,
                           'requests': state['requests'], 'input_tokens': state['input_tokens'],
                           'output_tokens': state['output_tokens'], 'max_steps': max_steps, 'replan': replan}}
    if error:
        report['error'] = error
    if outcome == 'response':
        try:
            report['score'] = evaluate(root, ws/'submission', run/'evaluation', timeout=run_config.SCORE_TIMEOUT)
        except Exception as failure:   # the agent declared a submission that does not run or violates the contract
            report.update(status='invalid_submission', error=f'{type(failure).__name__}: {failure}')
    elif (ws/'submission'/'solution.py').is_file():
        # Not a delivery: score what is on disk for information only, outside evaluation/.
        try:
            report['postmortem_score'] = evaluate(root, ws/'submission', run/'evaluation_postmortem',
                                                  timeout=run_config.SCORE_TIMEOUT)
        except Exception as failure:
            report['postmortem_error'] = f'{type(failure).__name__}: {failure}'
    write_json(run/'RUN.json', report)
    return report
