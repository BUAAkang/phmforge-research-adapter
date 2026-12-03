"""The hand-written plan-and-execute agent: loop, transport, tools and sandbox isolation."""
import http.server
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error

import numpy as np

from phmforge_bench import agent, planexec
import planexec_worker

BUDGETS = dict(max_requests=50, max_input_tokens=1_000_000, max_output_tokens=100_000, max_output_per_request=4096)
TOOLS = {
    'bash': {'description': 'Run a shell command.', 'inputSchema': {
        'type': 'object', 'properties': {'command': {'type': 'string'}}, 'required': ['command']}},
    'load_dataset': {'description': 'Load a data split.', 'inputSchema': {
        'type': 'object', 'properties': {'dataset_name': {'type': 'string'}}}},
}
BASH_OK = dict(exit_code=0, stdout=dict(text='ok\n', truncated=False, characters=3),
               stderr=dict(text='', truncated=False, characters=0), timed_out=False)


def stream(content='', calls=(), reasoning='', usage=(10, 5), done=True, finish=True, model='deepseek-flash'):
    """Raw chat-completions SSE bytes the way the provider streams them."""
    events = [{'model': model, 'choices': [{'index': 0, 'delta': {'role': 'assistant', 'reasoning_content': reasoning}}]}]
    if content:
        events.append({'model': model, 'choices': [{'index': 0, 'delta': {'content': content}}]})
    for call in calls:
        function = {'name': call['name'], 'arguments': json.dumps(call.get('arguments', {}))}
        events.append({'model': model, 'choices': [{'index': 0, 'delta': {
            'tool_calls': [{'index': 0, 'id': 'call_'+call['name'], 'type': 'function', 'function': function}]}}]})
    if finish:
        events.append({'model': model, 'choices': [
            {'index': 0, 'delta': {}, 'finish_reason': 'tool_calls' if calls else 'stop'}]})
    if usage and finish:
        events.append({'model': model, 'choices': [], 'usage': {
            'prompt_tokens': usage[0], 'completion_tokens': usage[1],
            'prompt_cache_hit_tokens': 4, 'completion_tokens_details': {'reasoning_tokens': 3}}})
    raw = b''.join(b'data: '+json.dumps(event).encode()+b'\n\n' for event in events)
    return raw+(b'data: [DONE]\n\n' if done else b'')


class Response:
    def __init__(self, raw, status=200):
        self.raw, self.status = raw, status
    def read(self):
        return self.raw
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False


class FakeTransport:
    def __init__(self, outcomes, delay=0.0):
        self.outcomes, self.seen, self.delay = list(outcomes), [], delay
    def __call__(self, request, timeout):
        self.seen.append((json.loads(request.data), request.get_header('Authorization'), timeout))
        outcome = self.outcomes.pop(0)
        if self.delay:
            time.sleep(self.delay)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def client_in(folder, outcomes, transport=None, delay=0.0, **options):
    """A ModelClient on a scripted transport; `options` go to the client (budgets, reasoning_effort, ...)."""
    sleeps = []
    made = planexec.ModelClient(folder, 'https://api.deepseek.com', 'deepseek-flash', BUDGETS, key='fixture-key',
                                transport=transport or FakeTransport(outcomes, delay), sleep=sleeps.append, **options)
    return made, transport or made.transport, sleeps


def busy(code=503, text=b'busy'):
    return urllib.error.HTTPError('https://api.deepseek.com/chat/completions', code, 'Error', {}, io.BytesIO(text))


class FakeClient:
    def __init__(self, replies):
        self.replies, self.calls = {phase: list(items) for phase, items in replies.items()}, []
    def chat(self, messages, tools=None, phase='', step=None, timeout=0):
        self.calls.append((phase, step, messages, tools))
        reply = self.replies[phase].pop(0)
        if isinstance(reply, Exception):
            raise reply
        message = {'role': 'assistant', 'content': reply.get('content', '')}
        for call in ([{'name': reply['tool'], 'arguments': reply.get('arguments', {})}] if 'tool' in reply
                     else reply.get('tools', [])):
            function = {'name': call['name'],                                   # `raw` stands in for streamed text
                        'arguments': call['raw'] if 'raw' in call else json.dumps(call.get('arguments', {}))}
            message.setdefault('tool_calls', []).append(
                {'id': 'call_'+call['name'], 'type': 'function', 'function': function})
        return dict(sequence=len(self.calls), message=message, reasoning='', usage={}, wait_seconds=0.0,
                    finish_reason=reply.get('finish', 'tool_calls' if message.get('tool_calls') else 'stop'))


class FakeWorker:
    def __init__(self, results=None):
        self.results, self.calls = results or {}, []
    def call(self, tool, arguments, timeout):
        self.calls.append((tool, arguments))
        result = self.results.get(tool)
        if isinstance(result, Exception):
            raise result
        if result is None:
            raise planexec.ToolError('ValueError', 'Unknown tool '+tool)
        return (result(arguments) if callable(result) else result), 0.01


def fixture_data(folder):
    """A public-style data root: registry, tool catalog and one tiny classification dataset."""
    dataset = folder/'datasets/FIXTURE'
    dataset.mkdir(parents=True)
    np.savez_compressed(dataset/'train.npz', dataset=np.asarray('FIXTURE'), features=np.asarray([[1.], [2.]]),
                        sample_ids=np.asarray(['a', 'b']), labels=np.asarray([0, 1]), groups=np.asarray(['g', 'g']))
    (folder/'dataset_registry.json').write_text(json.dumps({'FIXTURE': {
        'task': 'classification', 'path': 'datasets/FIXTURE', 'architectures': ['mlp'], 'available_splits': ['train']}}))
    (folder/'tool_catalog.json').write_text(json.dumps({
        'load_dataset': {'description': 'Load a split.', 'inputSchema': {
            'type': 'object', 'properties': {'dataset_name': {'type': 'string'}, 'split': {'type': 'string'}},
            'required': ['dataset_name']}},
        'web_search': {'description': 'Search the web.', 'inputSchema': {
            'type': 'object', 'properties': {'query': {'type': 'string'}}, 'required': ['query']}}}))
    return folder


class WireFormat(unittest.TestCase):
    def test_stream_deltas_fold_into_one_message_and_usage(self):
        raw = stream('I will look.', calls=[{'name': 'bash', 'arguments': {'command': 'ls'}}], reasoning='thinking')
        assembled = planexec.assemble(planexec.parse_stream(raw))
        self.assertEqual(assembled['content'], 'I will look.')
        self.assertEqual(assembled['reasoning'], 'thinking')
        self.assertEqual(assembled['finish_reason'], 'tool_calls')
        self.assertEqual(assembled['model'], 'deepseek-flash')
        self.assertEqual(assembled['tool_calls'][0]['function'], {'name': 'bash', 'arguments': '{"command": "ls"}'})
        self.assertEqual(assembled['usage']['completion_tokens_details']['reasoning_tokens'], 3)

    def test_fragmented_tool_call_arguments_are_joined(self):
        events = [
            {'choices': [{'delta': {'tool_calls': [{'index': 0, 'id': 'c1', 'function': {'name': 'ba', 'arguments': '{"com'}}]}}]},
            {'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'name': 'sh', 'arguments': 'mand": "ls"}'}}]}}]},
            {'choices': [{'delta': {}, 'finish_reason': 'tool_calls'}]},
            {'choices': [], 'usage': {'prompt_tokens': 1, 'completion_tokens': 2}},
        ]
        raw = b''.join(b'data: '+json.dumps(event).encode()+b'\n\n' for event in events)
        assembled = planexec.assemble(planexec.parse_stream(raw))
        self.assertEqual(assembled['tool_calls'], [
            {'id': 'c1', 'type': 'function', 'function': {'name': 'bash', 'arguments': '{"command": "ls"}'}}])

    def test_the_session_prompt_is_the_coding_agents_prompt(self):
        self.assertIs(planexec.session_prompt, agent.session_prompt)
        plain = agent.session_prompt(3600, False)
        self.assertTrue(agent.session_prompt(3600, True).startswith(plain+' This is only an engineering smoke test'))
        self.assertIn('limited to 480 seconds', agent.session_prompt(480, False))


class ModelClientTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.mkdtemp(prefix='phmforge-planexec-client-')
        self.folder = Path(self.temp)
    def tearDown(self):
        shutil.rmtree(self.temp)
    def ledger(self, name):
        return json.loads((self.folder/'model_gateway/agent'/name).read_text())

    def test_one_turn_is_recorded_like_a_gateway_request(self):
        made, transport, _ = client_in(self.folder, [Response(stream('{"steps": ["a", "b"]}'))])
        reply = made.chat([{'role': 'user', 'content': 'x'}], None, 'planner', 0, timeout=77)
        self.assertEqual(reply['message']['content'], '{"steps": ["a", "b"]}')
        self.assertEqual((reply['usage']['input_tokens'], reply['usage']['output_tokens']), (10, 5))
        self.assertEqual(reply['usage']['prompt_cache_hit_tokens'], 4)
        self.assertEqual(reply['finish_reason'], 'stop')
        body = transport.seen[0][0]
        self.assertEqual((body['stream'], body['stream_options'], body['max_tokens']), (True, {'include_usage': True}, 4096))
        self.assertNotIn('tools', body)
        self.assertNotIn('reasoning_effort', body)
        self.assertEqual(transport.seen[0][1:], ('Bearer fixture-key', 77))
        state = self.ledger('status.json')
        self.assertEqual((state['requests'], state['input_tokens'], state['output_tokens']), (1, 10, 5))
        self.assertEqual((state['inflight_count'], state['pending_wait_starts'], state['peak_inflight']), (0, [], 1))
        receipt = self.ledger('001_receipt.json')
        self.assertEqual((receipt['phase'], receipt['step'], receipt['returned_model_ids']), ('planner', 0, ['deepseek-flash']))
        self.assertEqual(receipt['usage']['reasoning_tokens'], 3)

    def test_transient_failures_are_retried_and_each_attempt_is_on_the_ledger(self):
        made, _, sleeps = client_in(self.folder, [busy(), busy(), Response(stream('ok'))])
        self.assertEqual(made.chat([{'role': 'user', 'content': 'x'}])['message']['content'], 'ok')
        self.assertEqual((sleeps, made.state['requests'], made.state['output_tokens']), ([2, 5], 3, 5))
        self.assertEqual(self.ledger('001_receipt.json')['error'], 'HTTP 503')
        self.assertEqual(self.ledger('003_receipt.json')['usage']['output_tokens'], 5)

    def test_a_rejected_request_is_not_retried(self):
        made, _, sleeps = client_in(self.folder, [busy(400, b'nope')])
        with self.assertRaises(planexec.TransportError):
            made.chat([{'role': 'user', 'content': 'x'}])
        self.assertEqual((sleeps, made.state['requests']), ([], 1))
        self.assertEqual((self.folder/'model_gateway/agent/001_provider_error.txt').read_bytes(), b'nope')

    def test_a_truncated_stream_counts_as_a_transient_failure(self):
        # cut off mid-generation: no finish marker and no usage, whatever the text says
        made, _, sleeps = client_in(self.folder, [Response(stream('partial', finish=False)), Response(stream('full'))])
        self.assertEqual(made.chat([{'role': 'user', 'content': 'x'}])['message']['content'], 'full')
        self.assertEqual(sleeps, [2])
        self.assertIn('before it was complete', self.ledger('001_receipt.json')['error'])

    def test_budgets_stop_admission_and_clamp_the_request(self):
        transport = FakeTransport([Response(stream(usage=(10, 100)))])
        made = planexec.ModelClient(self.folder, 'https://api.deepseek.com', 'deepseek-flash',
                                    {**BUDGETS, 'max_output_tokens': 100}, key='fixture-key',
                                    transport=transport, sleep=lambda seconds: None)
        made.chat([{'role': 'user', 'content': 'x'}])
        self.assertEqual(transport.seen[0][0]['max_tokens'], 100)   # never more than the remaining output wall
        with self.assertRaises(planexec.BudgetExhausted):
            made.chat([{'role': 'user', 'content': 'y'}])
        self.assertEqual(len(transport.seen), 1)                   # the exhausted budget is refused before sending

    def test_waiting_for_the_first_byte_is_excluded_time(self):
        made, _, _ = client_in(self.folder, [Response(stream())], delay=0.2)
        reply = made.chat([{'role': 'user', 'content': 'x'}])
        self.assertGreaterEqual(reply['wait_seconds'], 0.15)
        self.assertAlmostEqual(made.state['response_wait_seconds'], reply['wait_seconds'])
        self.assertEqual(made.state['pending_wait_starts'], [])

    def test_the_credential_never_reaches_the_ledger(self):
        made, _, _ = client_in(self.folder, [Response(stream('echo fixture-key'))])
        made.chat([{'role': 'user', 'content': 'x'}])
        for name in ['001_request.json', '001_response.sse', '001_receipt.json', 'status.json']:
            self.assertNotIn(b'fixture-key', (self.folder/'model_gateway/agent'/name).read_bytes(), name)

    def test_reasoning_effort_is_sent_only_when_requested(self):
        made, transport, _ = client_in(self.folder, [Response(stream())], reasoning_effort='max')
        made.chat([{'role': 'user', 'content': 'x'}])
        self.assertEqual(transport.seen[0][0]['reasoning_effort'], 'max')

    def test_tools_are_sent_as_function_definitions(self):
        made, transport, _ = client_in(self.folder, [Response(stream(calls=[{'name': 'bash'}]))])
        reply = made.chat([{'role': 'user', 'content': 'x'}], [dict(type='function', function=dict(name='bash'))])
        self.assertEqual(transport.seen[0][0]['tool_choice'], 'auto')
        self.assertEqual(reply['message']['tool_calls'][0]['function']['name'], 'bash')

    def test_refuses_an_insecure_endpoint_or_a_missing_credential(self):
        with self.assertRaises(ValueError):
            planexec.ModelClient(self.folder/'a', 'http://example.com', 'deepseek-flash', BUDGETS, key='k')
        with self.assertRaises(ValueError):
            planexec.ModelClient(self.folder/'b', 'https://api.deepseek.com', 'deepseek-flash', BUDGETS, key='')


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.mkdtemp(prefix='phmforge-planexec-loop-')
        self.trace, self.events = Path(self.temp)/'trace', io.StringIO()
    def tearDown(self):
        shutil.rmtree(self.temp)

    def run_loop(self, replies, worker=None, max_steps=5, replan=True, tools=TOOLS):
        client, worker = FakeClient(replies), worker or FakeWorker({'bash': BASH_OK})
        outcome = planexec.solve(client, worker, tools, 'GOAL', max_steps, replan, self.trace, self.events,
                                 lambda: 1000.0)
        return client, worker, outcome

    def events_list(self):
        return [json.loads(line) for line in self.events.getvalue().splitlines()]

    def test_a_replanned_plan_restarts_from_its_first_step(self):
        client, worker, (outcome, steps, response) = self.run_loop({
            'planner': [{'content': '{"steps": ["A", "B", "C"]}'}],
            'executor': [{'tool': 'bash', 'arguments': {'command': 'ls'}}, {'tool': 'bash'}],
            'replanner': [{'content': '{"steps": ["X", "Y"]}'},
                          {'content': '{"response": {"summary": "done", "limitations": "n=1"}}'}]})
        self.assertEqual((outcome, steps, response), ('response', ['X', 'Y'], {'summary': 'done', 'limitations': 'n=1'}))
        self.assertEqual([call[:2] for call in client.calls],
                         [('planner', 0), ('executor', 1), ('replanner', 1), ('executor', 2), ('replanner', 2)])
        second = client.calls[3][2][1]['content']
        self.assertIn('# Your step\nStep 1: X', second)          # the position restarts inside the revised plan
        self.assertIn('1. X\n2. Y', second)
        self.assertEqual([name for name, _ in worker.calls], ['bash', 'bash'])
        for name in ['plan.json', 'step_01/executor.json', 'step_01/tool_00.json', 'step_01/replan.json',
                     'step_02/replan.json']:
            self.assertTrue((self.trace/name).is_file(), name)
        events = self.events_list()
        self.assertEqual([event['type'] for event in events], ['tool_call', 'tool_result']*2)
        self.assertEqual((events[-1]['status'], events[-1]['callId']), ('completed', 's02c0'))

    def test_without_replanning_the_whole_plan_is_executed_once(self):
        client, worker, (outcome, steps, _) = self.run_loop({
            'planner': [{'content': '{"steps": ["A", "B"]}'}],
            'executor': [{'tool': 'bash'}, {'tool': 'bash'}]}, replan=False)
        self.assertEqual((outcome, steps), ('plan_completed', ['A', 'B']))
        self.assertEqual([call[0] for call in client.calls], ['planner', 'executor', 'executor'])
        self.assertIn('Step 2: B', client.calls[2][2][1]['content'])
        self.assertEqual(len(worker.calls), 2)

    def test_the_step_cap_ends_the_run(self):
        client, _, (outcome, _, _) = self.run_loop({
            'planner': [{'content': '{"steps": ["A"]}'}],
            'executor': [{'tool': 'bash'}]*3,
            'replanner': [{'content': '{"steps": ["next"]}'}]*3}, max_steps=2)
        self.assertEqual(outcome, 'steps_exhausted')
        self.assertEqual([call[0] for call in client.calls].count('executor'), 2)

    def test_a_malformed_plan_gets_exactly_one_corrective_retry(self):
        client, _, (outcome, _, _) = self.run_loop({
            'planner': [{'content': 'Sure, here is the plan:'}, {'content': '```json\n{"steps": ["A"]}\n```'}],
            'executor': [{'content': 'nothing to run'}],
            'replanner': [{'content': '{"response": {"summary": "s"}}'}]})
        self.assertEqual(outcome, 'response')
        assistant, correction = client.calls[1][2][-2:]
        self.assertEqual((assistant['role'], assistant['content']), ('assistant', 'Sure, here is the plan:'))
        self.assertEqual(correction['role'], 'user')
        self.assertTrue(correction['content'].startswith('Return exactly one JSON object'))
        self.assertIn(planexec.FORMAT_REMINDER['planner'], correction['content'])

    def test_two_malformed_plans_fail_the_run(self):
        with self.assertRaises(planexec.PlanFormatError):
            self.run_loop({'planner': [{'content': 'nope'}, {'content': 'still nope'}], 'executor': [], 'replanner': []})
        self.assertEqual(self.events_list(), [])

    def test_plan_and_decision_shapes(self):
        self.assertIsNone(planexec.plan_shape({'steps': ['a', 'b']}))
        self.assertEqual(planexec.plan_shape({'steps': []}), 'steps must be a non-empty list of short strings')
        self.assertIsNotNone(planexec.plan_shape({'steps': ['a']*13}))
        self.assertIsNotNone(planexec.plan_shape({'plan': ['a']}))
        self.assertIsNone(planexec.decision_shape({'response': {'summary': 's'}}))
        self.assertIsNone(planexec.decision_shape({'steps': ['a']}))
        self.assertIsNotNone(planexec.decision_shape({'response': {}, 'steps': ['a']}))
        self.assertIsNotNone(planexec.decision_shape({}))
        self.assertIsNotNone(planexec.decision_shape({'response': 'done'}))

    def test_tool_errors_and_failed_commands_become_observations(self):
        client, _, (outcome, _, _) = self.run_loop({
            'planner': [{'content': '{"steps": ["A"]}'}],
            'executor': [{'tools': [{'name': 'bash', 'arguments': {'command': 'false'}}, {'name': 'nope'},
                                    {'name': 'load_dataset', 'arguments': {'dataset_name': 'FIXTURE'}}]}],
            'replanner': [{'content': '{"response": {"summary": "s"}}'}]},
            worker=FakeWorker({'bash': {**BASH_OK, 'exit_code': 1},
                               'load_dataset': {'status': 'success', 'data_path': '/data/x'}}))
        events = self.events_list()
        self.assertEqual([(event['tool'] if event['type'] == 'tool_call' else event['status']) for event in events],
                         ['bash', 'error', 'mcp__phmforge__nope', 'error', 'mcp__phmforge__load_dataset', 'completed'])
        tool = json.loads((self.trace/'step_01/tool_01.json').read_text())
        self.assertEqual((tool['result']['isError'], tool['result']['message']), (True, 'Unknown tool nope'))
        self.assertEqual(outcome, 'response')

    def test_observations_are_carried_into_the_later_prompts(self):
        client, _, _ = self.run_loop({
            'planner': [{'content': '{"steps": ["A", "B"]}'}],
            'executor': [{'tool': 'bash', 'arguments': {'command': 'ls'}}, {'tool': 'bash'}],
            'replanner': [{'content': '{"steps": ["B"]}'}, {'content': '{"response": {"summary": "s"}}'}]})
        second = client.calls[3][2][1]['content']
        self.assertIn('Step 1 ("A")\n  - bash: $ ls\nexit code: 0\nok', second)
        replanner = client.calls[4][2][1]['content']
        self.assertIn('Step 2 ("B")', replanner)
        self.assertIn('- bash:', replanner)

    def test_every_prompt_sent_to_the_model_is_plain_text(self):
        # regression: the replanner turn was once handed a message list where a string belongs
        client, _, _ = self.run_loop({
            'planner': [{'content': '{"steps": ["A"]}'}],
            'executor': [{'tools': [{'name': 'bash'}]}],
            'replanner': [{'content': '{"response": {"summary": "s"}}'}]})
        for phase, _, messages, _ in client.calls:
            self.assertEqual([message['role'] for message in messages], ['system', 'user'], phase)
            for message in messages:
                self.assertIsInstance(message['content'], str, phase)
        replanner = client.calls[2][2][1]['content']
        self.assertTrue(replanner.startswith('# Goal\nGOAL'), replanner[:40])

    def test_the_planner_and_replanner_see_the_step_budget(self):
        # regression: unaware of the budget, the replanner spent a whole run re-inspecting
        client, _, _ = self.run_loop({
            'planner': [{'content': '{"steps": ["A", "B", "C"]}'}],
            'executor': [{'tool': 'bash'}]*2,
            'replanner': [{'content': '{"steps": ["C"]}'}, {'content': '{"response": {"summary": "s"}}'}]}, max_steps=5)
        self.assertIn('# Step budget\nAt most 5 steps will be executed', client.calls[0][2][1]['content'])
        self.assertIn('# Step budget\n1 of at most 5 steps executed', client.calls[2][2][1]['content'])
        self.assertIn('# Step budget\n2 of at most 5 steps executed', client.calls[4][2][1]['content'])
        self.assertIn('never repeat it', client.calls[2][2][0]['content'])
        self.assertIn('an excerpt never', client.calls[2][2][0]['content'])

    def test_a_long_history_stays_bounded_but_lists_every_executed_step(self):
        history = [dict(step=n, text=f'do {n}', calls=[dict(tool='bash', observation=f'{n}: '+'x'*4000)]) for n in range(1, 21)]
        text = planexec.history_text(history)
        self.assertLessEqual(len(text), planexec.HISTORY_CAP+1500)          # the one-line notices are all that may add
        for n in range(1, 21):
            self.assertIn(f'Step {n} ("do {n}")', text)                      # nothing executed may vanish from the list
        self.assertLess(text.index('Step 1 ("do 1")'), text.index('Step 20 ("do 20")'))   # oldest first
        self.assertIn('20: '+'x'*4000, text)                                 # the newest steps stay in full
        self.assertIn('observations omitted from this review', text)
        self.assertEqual(planexec.history_text([]), '(nothing executed yet)')

    def test_calls_beyond_the_step_limit_are_reported_instead_of_run(self):
        calls = [{'name': 'bash'}]*6
        client, worker, _ = self.run_loop({
            'planner': [{'content': '{"steps": ["A"]}'}], 'executor': [{'tools': calls}],
            'replanner': [{'content': '{"response": {"summary": "s"}}'}]})
        self.assertEqual(len(worker.calls), planexec.MAX_CALLS_PER_STEP)
        replanner = client.calls[2][2][1]['content']
        self.assertEqual(replanner.count('  - bash: $'), planexec.MAX_CALLS_PER_STEP)
        self.assertEqual(replanner.count('(not executed: one step fits at most'), 6-planexec.MAX_CALLS_PER_STEP)
        self.assertEqual([event['type'] for event in self.events_list()],
                         ['tool_call', 'tool_result']*planexec.MAX_CALLS_PER_STEP)

    def test_a_response_cut_by_the_output_limit_is_reported_to_the_replanner(self):
        client, worker, _ = self.run_loop({
            'planner': [{'content': '{"steps": ["A"]}'}],
            'executor': [{'tools': [{'name': 'bash', 'arguments': {'command': 'ls'}},
                                    {'name': 'write_file', 'raw': '{"path": "/app/x.py", "content": "def f('}],
                          'finish': 'length'}],
            'replanner': [{'content': '{"response": {"summary": "s"}}'}]})
        self.assertEqual([name for name, _ in worker.calls], ['bash'])              # the cut call never ran
        replanner = client.calls[2][2][1]['content']
        self.assertIn('"isError": true', replanner)                                  # ... and shows as an error
        self.assertIn('The response reached the per-request output limit and was cut', replanner)
        self.assertIn('write it and run it in the same response', client.calls[1][2][0]['content'])
        record = json.loads((self.trace/'step_01/executor.json').read_text())
        self.assertEqual(record['finish_reason'], 'length')

    def test_long_observations_are_cut_with_a_marker(self):
        self.assertEqual(planexec.clip('short', 10), 'short')
        cut = planexec.clip('x'*100+'END', 20)
        self.assertIn('[truncated]', cut)
        self.assertLess(len(cut), 40)
        self.assertTrue(cut.endswith('END\n[truncated]'))

    def test_a_turn_without_a_tool_call_is_recorded_as_an_observation(self):
        client, worker, (outcome, _, _) = self.run_loop({
            'planner': [{'content': '{"steps": ["A"]}'}],
            'executor': [{'content': 'I would inspect the data first.'}],
            'replanner': [{'content': '{"response": {"summary": "s"}}'}]}, tools={})
        self.assertEqual((outcome, worker.calls), ('response', []))
        self.assertEqual(client.calls[1][3], [])
        record = json.loads((self.trace/'step_01/executor.json').read_text())
        self.assertEqual(record['message']['content'], 'I would inspect the data first.')

    def test_the_wall_budget_is_checked_between_steps(self):
        client = FakeClient({'planner': [{'content': '{"steps": ["A", "B"]}'}],
                             'executor': [{'tool': 'bash'}]*4, 'replanner': [{'content': '{"steps": ["B"]}'}]*4})
        worker = FakeWorker({'bash': BASH_OK})
        ticks = iter([1000.0]*4+[0.0]+[1000.0]*20)
        with self.assertRaises(planexec.BudgetExhausted):
            planexec.solve(client, worker, TOOLS, 'GOAL', 5, True, self.trace, self.events, lambda: next(ticks))
        self.assertEqual((len(worker.calls), [call[0] for call in client.calls]),
                         (1, ['planner', 'executor']))   # the budget ran out before the first replanner turn


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix='phmforge-planexec-worker-'))
        self.ws, self.output = self.temp/'app', self.temp/'out'
        self.ws.mkdir()
        self.data = fixture_data(self.temp/'data')
        (self.ws/'notes.txt').write_text('l1\nl2\nl3\nl4\nl5\n')
        (self.ws/'blob.bin').write_bytes(b'\x00\x01')
        (self.ws/'escape').symlink_to('/etc')
        self.worker = planexec_worker.Worker(self.ws, self.data, self.output, 5)

    def tearDown(self):
        shutil.rmtree(self.temp)

    def test_the_catalog_is_the_three_local_tools_plus_the_task_tools(self):
        schemas = self.worker.dispatch('list_tools', {})
        self.assertEqual(list(schemas), ['bash', 'read_file', 'write_file', 'load_dataset', 'web_search'])
        self.assertEqual(schemas['load_dataset'], self.worker.catalog['load_dataset'])

    def test_bash_reports_exit_code_output_and_timeouts(self):
        result = self.worker.dispatch('bash', {'command': 'echo out; echo err 1>&2; exit 3'})
        self.assertEqual((result['exit_code'], result['stdout']['text'], result['stderr']['text']), (3, 'out\n', 'err\n'))
        started = time.monotonic()
        result = self.worker.dispatch('bash', {'command': 'sleep 8; echo late', 'timeout_seconds': 1})
        self.assertEqual((result['timed_out'], result['exit_code']), (True, -9))
        self.assertLess(time.monotonic()-started, 6)
        with self.assertRaises(ValueError):
            self.worker.dispatch('bash', {'command': 'true', 'timeout_seconds': 0})

    def test_long_output_is_cut_but_its_full_length_is_reported(self):
        result = self.worker.dispatch('bash', {'command': 'python3 -c "print(\'x\'*50000)"'})
        self.assertEqual((len(result['stdout']['text']), result['stdout']['truncated'], result['stdout']['characters']),
                         (planexec_worker.OUTPUT_CAP, True, 50001))

    def test_reading_is_confined_to_the_workspace_and_the_data(self):
        read = self.worker.dispatch
        window = read('read_file', {'path': 'notes.txt', 'offset': 2, 'limit': 2})
        self.assertEqual((window['content'], window['truncated']), ('l2\nl3', True))
        self.assertEqual(read('read_file', {'path': 'notes.txt', 'offset': 9})['returned'], 0)
        self.assertEqual(read('read_file', {'path': '.'})['directory'], True)
        for path, error in [(str(self.data/'datasets/FIXTURE/train.npz'), ValueError), ('blob.bin', ValueError),
                            ('../secret.txt', PermissionError), ('/etc/passwd', PermissionError),
                            ('escape/passwd', PermissionError)]:
            with self.assertRaises(error, msg=path):
                read('read_file', {'path': path})

    def test_writing_is_confined_to_the_workspace(self):
        written = self.worker.dispatch('write_file', {'path': 'submission/solution.py', 'content': 'print(1)'})
        self.assertEqual(((self.ws/'submission/solution.py').read_text(), written['bytes_written']), ('print(1)', 8))
        for path in ['../outside.txt', '/etc/probe', 'escape/probe']:
            with self.assertRaises(PermissionError, msg=path):
                self.worker.dispatch('write_file', {'path': path, 'content': 'x'})

    def test_mcp_tools_use_the_shared_backend_and_its_audit_log(self):
        loaded = self.worker.dispatch('load_dataset', {'dataset_name': 'FIXTURE', 'split': 'train'})
        self.assertEqual(loaded['status'], 'success')
        self.assertEqual(self.worker.dispatch('web_search', {'query': 'x'})['status'], 'unavailable')
        audit = [json.loads(line) for line in (self.output/'tool_calls.jsonl').read_text().splitlines()]
        self.assertEqual([record['tool'] for record in audit], ['load_dataset', 'web_search'])
        self.assertEqual(audit[0]['arguments'], {'dataset_name': 'FIXTURE', 'split': 'train'})
        with self.assertRaises(ValueError):
            self.worker.dispatch('teleport', {})


class LoopbackTransport(unittest.TestCase):
    def test_the_default_transport_streams_from_an_http_endpoint(self):
        seen, raw = [], stream('{"steps": ["a"]}')
        class Handler(http.server.BaseHTTPRequestHandler):
            failures = 1
            def do_POST(self):
                seen.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
                if Handler.failures:
                    Handler.failures -= 1
                    self.send_response(503); self.end_headers(); self.wfile.write(b'busy'); return
                self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.end_headers()
                self.wfile.write(raw); self.wfile.flush()
            def log_message(self, *args):
                pass
        server = http.server.HTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory(prefix='phmforge-planexec-http-') as folder:
                made = planexec.ModelClient(Path(folder), f'http://127.0.0.1:{server.server_address[1]}',
                                            'deepseek-flash', BUDGETS, key='fixture-key', sleep=lambda seconds: None)
                reply = made.chat([{'role': 'user', 'content': 'x'}], None, 'planner', 0)
                self.assertEqual(reply['message']['content'], '{"steps": ["a"]}')
                self.assertEqual((made.state['requests'], len(seen), seen[0]['stream']), (2, 2, True))
        finally:
            server.shutdown()


@unittest.skipUnless(shutil.which('bwrap'), 'bubblewrap is required for the isolation test')
class SandboxedTools(unittest.TestCase):
    def test_agent_tools_run_isolated_and_the_audit_log_stays_outside(self):
        with tempfile.TemporaryDirectory(prefix='phmforge-planexec-sandbox-') as folder:
            base = Path(folder); ws, root = base/'workspace', base/'root'
            (root/'private').mkdir(parents=True); (root/'private/labels.json').write_text('private fixture')
            (root/'holdout').mkdir(); (root/'holdout/test.npz').write_text('observation fixture')
            fixture_data(ws/'data')
            for name in ['tmp', 'mpl', 'xdg']:
                (ws/'.runtime'/name).mkdir(parents=True)
            args, env = planexec.sandbox_arguments(ws, root, 60)
            for flag in ['--unshare-net', '--unshare-pid', '--clearenv', '--remount-ro', '--die-with-parent',
                         '--new-session']:
                self.assertIn(flag, args)
            self.assertNotIn(str(root), json.dumps(args))        # the private data root is never mounted
            self.assertNotIn('DEEPSEEK_API_KEY', json.dumps(env))
            worker = planexec.SandboxWorker(args, base/'worker.log')
            try:
                tools, _ = worker.call('list_tools', {}, 120)
                self.assertEqual(set(tools), {'bash', 'read_file', 'write_file', 'load_dataset', 'web_search'})
                def sh(command):
                    return worker.call('bash', {'command': command}, 60)[0]
                self.assertIn('readonly', sh('test -w /data && echo writable || echo readonly')['stdout']['text'])
                self.assertNotIn('DEEPSEEK_API_KEY', sh('env')['stdout']['text'])
                probe = sh("timeout 3 bash -c '</dev/tcp/1.1.1.1/443' && echo reachable || echo isolated")
                self.assertIn('isolated', probe['stdout']['text'])
                hidden = sh(f'ls {root}/private {root}/holdout 2>&1')
                self.assertIn('No such file', hidden['stdout']['text']+hidden['stderr']['text'])
                worker.call('write_file', {'path': '/app/probe/notes.txt', 'content': 'ok'}, 60)
                self.assertEqual((ws/'probe/notes.txt').read_text(), 'ok')
                with self.assertRaises(planexec.ToolError):
                    worker.call('write_file', {'path': '/etc/probe', 'content': 'x'}, 60)
                with self.assertRaises(planexec.ToolError):
                    worker.call('read_file', {'path': '/app/../../etc/passwd'}, 60)
                loaded = worker.call('load_dataset', {'dataset_name': 'FIXTURE', 'split': 'train'}, 120)[0]
                self.assertEqual(loaded['status'], 'success')
                self.assertEqual(worker.call('web_search', {'query': 'x'}, 60)[0]['status'], 'unavailable')
            finally:
                worker.close()
            audit = [json.loads(line) for line in (ws/'artifacts/tool_calls.jsonl').read_text().splitlines()]
            self.assertEqual([record['tool'] for record in audit], ['load_dataset', 'web_search'])
            # The mount list itself keeps a credential out, whatever the parent environment holds.
            environment = dict(os.environ, DEEPSEEK_API_KEY='fixture-only-not-a-credential', PYTHONPATH='')
            raw = subprocess.run(args, input=b'{"id":1,"tool":"bash","arguments":{"command":"env"}}\n',
                                 capture_output=True, timeout=60, env=environment)
            self.assertEqual(json.loads(raw.stdout.splitlines()[-1])['ok'], True)
            self.assertNotIn(b'fixture-only-not-a-credential', raw.stdout)

    def test_a_pythonpath_entry_inside_the_data_root_is_refused(self):
        with tempfile.TemporaryDirectory(prefix='phmforge-planexec-mount-') as folder:
            ws, root = Path(folder)/'workspace', Path(folder)/'root'
            ws.mkdir(); root.mkdir()
            previous = os.environ.get('PYTHONPATH')
            os.environ['PYTHONPATH'] = str(root/'venv')
            try:
                with self.assertRaises(ValueError):
                    planexec.sandbox_arguments(ws, root, 60)
            finally:
                os.environ['PYTHONPATH'] = previous or ''


if __name__ == '__main__':
    unittest.main()
