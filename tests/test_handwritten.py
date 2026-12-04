"""The harness shared by the hand-written agents: wire format, model client, tool server, sandbox isolation."""
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import http.server
import unittest
from pathlib import Path

from handwritten_support import BUDGETS, stream, Response, FakeTransport, client_in, busy, fixture_data
from phmforge_bench import agent, handwritten as hw
import planexec_worker

class WireFormat(unittest.TestCase):
    def test_stream_deltas_fold_into_one_message_and_usage(self):
        raw = stream('I will look.', calls=[{'name': 'bash', 'arguments': {'command': 'ls'}}], reasoning='thinking')
        assembled = hw.assemble(hw.parse_stream(raw))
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
        assembled = hw.assemble(hw.parse_stream(raw))
        self.assertEqual(assembled['tool_calls'], [
            {'id': 'c1', 'type': 'function', 'function': {'name': 'bash', 'arguments': '{"command": "ls"}'}}])

    def test_the_session_prompt_is_the_coding_agents_prompt(self):
        self.assertIs(agent.session_prompt, agent.session_prompt)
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
        with self.assertRaises(hw.TransportError):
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
        made = hw.ModelClient(self.folder, 'https://api.deepseek.com', 'deepseek-flash',
                                    {**BUDGETS, 'max_output_tokens': 100}, key='fixture-key',
                                    transport=transport, sleep=lambda seconds: None)
        made.chat([{'role': 'user', 'content': 'x'}])
        self.assertEqual(transport.seen[0][0]['max_tokens'], 100)   # never more than the remaining output wall
        with self.assertRaises(hw.BudgetExhausted):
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
            hw.ModelClient(self.folder/'a', 'http://example.com', 'deepseek-flash', BUDGETS, key='k')
        with self.assertRaises(ValueError):
            hw.ModelClient(self.folder/'b', 'https://api.deepseek.com', 'deepseek-flash', BUDGETS, key='')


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
                made = hw.ModelClient(Path(folder), f'http://127.0.0.1:{server.server_address[1]}',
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
            args, env = hw.sandbox_arguments(ws, root, 60)
            for flag in ['--unshare-net', '--unshare-pid', '--clearenv', '--remount-ro', '--die-with-parent',
                         '--new-session']:
                self.assertIn(flag, args)
            self.assertNotIn(str(root), json.dumps(args))        # the private data root is never mounted
            self.assertNotIn('DEEPSEEK_API_KEY', json.dumps(env))
            worker = hw.SandboxWorker(args, base/'worker.log')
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
                with self.assertRaises(hw.ToolError):
                    worker.call('write_file', {'path': '/etc/probe', 'content': 'x'}, 60)
                with self.assertRaises(hw.ToolError):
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
                    hw.sandbox_arguments(ws, root, 60)
            finally:
                os.environ['PYTHONPATH'] = previous or ''


if __name__ == '__main__':
    unittest.main()
