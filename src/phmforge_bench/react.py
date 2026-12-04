"""A hand-written ReAct agent for the isolated numeric tasks.

The same harness as planexec.py (handwritten.py); the control flow is the plain ReAct loop: the
model thinks, calls tools, reads what they returned, and continues until it replies without a
tool call. Next to planexec it isolates the architecture: same model, prompt, sandbox, tools and
budgets, a conversation instead of a plan.
"""
from pathlib import Path

from . import config as run_config
from .data import write_json
from .handwritten import budget_wait, run_session, run_tool_call, tool_schemas

FLAVOR = 'react'
VERSION = 'react 0.1 (hand-written)'
MAX_CALLS_PER_TURN = 8
MAX_STALLS = 2                   # cut-off or empty replies that get a nudge before the run is given up
OBSERVATION_CAP = 8000           # characters of one tool result shown to the model
CONTEXT_CAP = 360_000            # ... and for the whole conversation; the oldest tool results are folded first

REACT_SYSTEM = (
    "You are a coding agent working on a numerical prognostics task in a sandbox. Move towards the goal "
    "step by step: think, act with the tools, read what they returned, and continue. Run code with bash, "
    "inspect files with read_file, save files with write_file, or call the PHMForge MCP tools. Work only "
    "inside /app, keep temporary files under /app/.runtime, and never use final test data. When the "
    "submission in /app/submission is complete and checked to run, stop calling tools and reply with what "
    "you did and its limitations.")

OMITTED = '[earlier result omitted: {} characters; issue the call again if you need it]'
NUDGE = {
    'length': 'Your previous reply was cut off by the output limit before it held any text or tool call. '
              'Continue the task and keep your reasoning short.',
    'empty': 'Your previous reply held neither text nor a tool call. Continue with a tool call, or finish '
             'with a summary of what you did and its limitations.'}


def fold(messages):
    """Hold the conversation under CONTEXT_CAP: the oldest tool results shrink to a note, first.

    Every tool call keeps its answer (the wire format needs one per call); only the text of old
    results is dropped, oldest first.
    """
    total = sum(len(message['content']) for message in messages)
    for message in messages:
        if total <= CONTEXT_CAP:
            break
        size = len(message['content'])
        if message['role'] == 'tool' and size > len(OMITTED):
            message['content'] = OMITTED.format(size)
            total -= size-len(message['content'])
    return messages


def solve(client, worker, tools, goal, trace, events, remaining):
    """Run the ReAct loop. Returns (outcome, record) for RUN.json."""
    schemas = tool_schemas(tools)
    messages = [{'role': 'system', 'content': REACT_SYSTEM}, {'role': 'user', 'content': goal}]
    turns, stalls, outcome, final = 0, 0, 'error', None
    while True:
        remaining()
        turns += 1
        reply = client.chat(fold(messages), schemas, 'react', turns, budget_wait(remaining))
        message = reply['message']
        calls = message.get('tool_calls') or []
        if len({call.get('id') for call in calls}) != len(calls):   # answers must name one call each
            for offset, call in enumerate(calls):
                call['id'] = ''
        for offset, call in enumerate(calls):
            call['id'] = call['id'] or f't{turns:02d}c{offset}'
        folder = trace/f'turn_{turns:02d}'
        write_json(folder/'assistant.json', dict(sequence=reply['sequence'], message=message,
                                                 reasoning=reply['reasoning'], finish_reason=reply.get('finish_reason')))
        if not calls:
            if reply.get('finish_reason') == 'length':
                problem = 'length'            # the reasoning ate the output limit; nothing usable came back
            elif not (message['content'] or '').strip():
                problem = 'empty'
            else:
                outcome, final = 'response', message['content']
                break
            stalls += 1
            if stalls > MAX_STALLS:
                outcome, final = 'stalled', message['content'] or ''
                break
            messages = messages+[message, {'role': 'user', 'content': NUDGE[problem]}]
            continue
        messages.append(message)
        for offset, call in enumerate(calls):
            if offset >= MAX_CALLS_PER_TURN:
                observation = f'(not executed: one turn fits at most {MAX_CALLS_PER_TURN} tool calls)'
            else:
                done, _ = run_tool_call(worker, call['function']['name'], call['function']['arguments'],
                                        call['id'], folder, offset, events, remaining(), OBSERVATION_CAP)
                observation = done['observation']
            messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': observation})
    return outcome, dict(turns=turns, final_message=final)


def run_react(data_root, run_dir, base_url, epochs=1, timeout=run_config.TIMEOUT,
              max_requests=run_config.MAX_REQUESTS, max_input_tokens=run_config.MAX_INPUT_TOKENS,
              max_output_tokens=run_config.MAX_OUTPUT_TOKENS,
              max_output_per_request=run_config.MAX_OUTPUT_PER_REQUEST, smoke=False,
              reasoning_effort=None, model='deepseek-flash'):
    """Run the ReAct loop inside the coding-agent sandbox; then cold-score the submission."""
    return run_session(
        dict(flavor=FLAVOR, version=VERSION, source=Path(__file__), trace='react_trace',
             details={'reasoning_effort': reasoning_effort or 'model default',
                      'tools': ['bash', 'read_file', 'write_file', 'the PHMForge MCP tools of the task'],
                      'observation_cap_characters': OBSERVATION_CAP, 'context_cap_characters': CONTEXT_CAP}),
        solve, data_root, run_dir, base_url, epochs, timeout, max_requests, max_input_tokens,
        max_output_tokens, max_output_per_request, smoke, reasoning_effort, model)
