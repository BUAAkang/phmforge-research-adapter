"""Fixtures shared by the hand-written agent tests: scripted transports, clients, workers and data."""
import io
import json
import time
import urllib.error

import numpy as np

from phmforge_bench import handwritten as hw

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
    made = hw.ModelClient(folder, 'https://api.deepseek.com', 'deepseek-flash', BUDGETS, key='fixture-key',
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
            raise hw.ToolError('ValueError', 'Unknown tool '+tool)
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


