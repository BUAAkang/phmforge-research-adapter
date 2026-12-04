"""A hand-written plan-and-execute agent for the isolated numeric tasks.

The harness (model client, sandbox, tool execution, run directory) is shared with react.py and
lives in handwritten.py; this module holds only the control flow: plan, execute one step, replan.
"""
from pathlib import Path

from . import config as run_config
from .data import write_json
from .handwritten import budget_wait, clip, run_session, run_tool_call, tool_display, tool_schemas
from .ibm99_scoring import strict_chat_answer

FLAVOR = 'planexec'
VERSION = 'planexec 0.1 (hand-written)'
DEFAULT_MAX_STEPS = run_config.MAX_REQUESTS // 2   # so the request budget, not the step cap, ends a long session
MAX_CALLS_PER_STEP = 4
MAX_PLAN_STEPS = 12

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


class PlanFormatError(Exception):
    """The planner or replanner did not return a usable JSON object."""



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
    """Run plan -> execute -> replan. Returns (outcome, record) for RUN.json."""
    wait = lambda: budget_wait(remaining)
    schemas = tool_schemas(tools)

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
                record['calls'].append(dict(tool=tool_display(call['function']['name']), arguments=None, elapsed_seconds=None,
                                            observation=f'(not executed: one step fits at most {MAX_CALLS_PER_STEP} tool calls)'))
                continue
            done, _ = run_tool_call(worker, call['function']['name'], call['function']['arguments'],
                                    f's{index:02d}c{offset}', folder, offset, events, remaining(), OBSERVATION_CAP)
            record['calls'].append(done)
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
    return outcome, dict(final_plan=steps, response=response, max_steps=max_steps, replan=replan)


def run_planexec(data_root, run_dir, base_url, epochs=1, timeout=run_config.TIMEOUT,
                 max_requests=run_config.MAX_REQUESTS, max_input_tokens=run_config.MAX_INPUT_TOKENS,
                 max_output_tokens=run_config.MAX_OUTPUT_TOKENS,
                 max_output_per_request=run_config.MAX_OUTPUT_PER_REQUEST, smoke=False, max_steps=DEFAULT_MAX_STEPS,
                 replan=True, reasoning_effort=None, model='deepseek-flash'):
    """Plan, execute and replan inside the coding-agent sandbox; then cold-score the submission."""
    if max_steps < 1:
        raise ValueError('All training, time, and model budgets must be positive')
    return run_session(
        dict(flavor=FLAVOR, version=VERSION, source=Path(__file__), trace='planexec_trace',
             details={'max_steps': max_steps, 'replan': replan, 'reasoning_effort': reasoning_effort or 'model default',
                      'tools': ['bash', 'read_file', 'write_file', 'the PHMForge MCP tools of the task']}),
        lambda client, worker, tools, goal, trace, events, remaining: solve(client, worker, tools, goal, max_steps,
                                                                            replan, trace, events, remaining),
        data_root, run_dir, base_url, epochs, timeout, max_requests, max_input_tokens, max_output_tokens,
        max_output_per_request, smoke, reasoning_effort, model)
