"""The hand-written ReAct control flow: a conversation with tool results, bounded context, stall handling."""
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from handwritten_support import BASH_OK, TOOLS, FakeClient, FakeWorker, Response, client_in, stream
from phmforge_bench import handwritten as hw, react


class ReactLoopTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.mkdtemp(prefix='phmforge-react-loop-')
        self.trace, self.events = Path(self.temp)/'trace', io.StringIO()
    def tearDown(self):
        shutil.rmtree(self.temp)

    def run_loop(self, replies, worker=None, tools=TOOLS, remaining=lambda: 1000.0):
        client, worker = FakeClient({'react': replies}), worker or FakeWorker({'bash': BASH_OK})
        outcome, record = react.solve(client, worker, tools, 'GOAL', self.trace, self.events, remaining)
        return client, worker, (outcome, record)

    def events_list(self):
        return [json.loads(line) for line in self.events.getvalue().splitlines()]

    def tool_messages(self, messages):
        return [message for message in messages if message['role'] == 'tool']

    def test_tool_results_return_to_the_model_as_tool_messages(self):
        client, worker, (outcome, record) = self.run_loop([
            {'tool': 'bash', 'arguments': {'command': 'ls'}}, {'content': 'done: kept the starter'}])
        self.assertEqual((outcome, record), ('response', {'turns': 2, 'final_message': 'done: kept the starter'}))
        self.assertEqual([(phase, step) for phase, step, _, _ in client.calls], [('react', 1), ('react', 2)])
        second = client.calls[1][2]
        self.assertEqual([message['role'] for message in second], ['system', 'user', 'assistant', 'tool'])
        self.assertEqual((second[0]['content'], second[1]['content']), (react.REACT_SYSTEM, 'GOAL'))
        assistant, tool = second[2], second[3]
        self.assertEqual(assistant['tool_calls'][0]['function']['name'], 'bash')
        self.assertEqual(tool['tool_call_id'], assistant['tool_calls'][0]['id'])
        self.assertTrue(tool['content'].startswith('$ ls\nexit code: 0\nok'), tool['content'])
        self.assertEqual(client.calls[1][3][0]['function']['name'], 'bash')        # the catalog goes with every turn
        self.assertEqual([event['type'] for event in self.events_list()], ['tool_call', 'tool_result'])
        for name in ['turn_01/assistant.json', 'turn_01/tool_00.json', 'turn_02/assistant.json']:
            self.assertTrue((self.trace/name).is_file(), name)

    def test_calls_of_one_turn_run_in_order_and_each_gets_its_own_answer(self):
        client, worker, _ = self.run_loop([
            {'tools': [{'name': 'bash', 'arguments': {'command': 'ls'}},
                       {'name': 'write_file', 'arguments': {'path': '/app/x.py', 'content': 'x'}},
                       {'name': 'bash', 'arguments': {'command': 'cat x.py'}}]},
            {'content': 'done'}],
            worker=FakeWorker({'bash': BASH_OK, 'write_file': {'path': '/app/x.py', 'bytes_written': 1}}))
        self.assertEqual([name for name, _ in worker.calls], ['bash', 'write_file', 'bash'])
        answers = self.tool_messages(client.calls[1][2])
        self.assertEqual([message['tool_call_id'] for message in answers], ['t01c0', 't01c1', 't01c2'])   # fixture ids repeat
        self.assertIn('"bytes_written"', answers[1]['content'])
        self.assertEqual([call['id'] for call in client.calls[1][2][2]['tool_calls']],
                         [message['tool_call_id'] for message in answers])

    def test_bad_calls_become_error_observations_and_the_loop_goes_on(self):
        client, worker, (outcome, _) = self.run_loop([
            {'tools': [{'name': 'nope'}, {'name': 'bash', 'raw': '{"command": "ls"'}]}, {'content': 'done'}])
        self.assertEqual((outcome, [name for name, _ in worker.calls]), ('response', ['nope']))   # the server refuses it
        answers = self.tool_messages(client.calls[1][2])
        self.assertEqual([('"isError": true' in message['content']) for message in answers], [True, True])
        self.assertIn('Unknown tool nope', answers[0]['content'])
        self.assertIn('message', json.loads(answers[1]['content']))           # the cut JSON is the message
        self.assertEqual([event['status'] for event in self.events_list() if event['type'] == 'tool_result'],
                         ['error', 'error'])

    def test_calls_beyond_the_turn_limit_are_reported_instead_of_run(self):
        calls = [{'name': 'bash'}]*(react.MAX_CALLS_PER_TURN+2)
        client, worker, _ = self.run_loop([{'tools': calls}, {'content': 'done'}])
        self.assertEqual(len(worker.calls), react.MAX_CALLS_PER_TURN)
        answers = self.tool_messages(client.calls[1][2])
        self.assertEqual(len(answers), len(calls))                       # the wire format needs an answer each
        self.assertEqual([message['content'].startswith('(not executed') for message in answers][-2:], [True, True])
        self.assertEqual(len([e for e in self.events_list() if e['type'] == 'tool_call']), react.MAX_CALLS_PER_TURN)

    def test_a_cut_off_or_empty_reply_is_nudged_and_then_the_run_is_stalled(self):
        client, worker, (outcome, record) = self.run_loop([{'finish': 'length'}]*3)
        self.assertEqual((outcome, record), ('stalled', {'turns': 3, 'final_message': ''}))
        self.assertEqual((len(client.calls), worker.calls), (3, []))
        self.assertEqual(client.calls[1][2][-1]['content'], react.NUDGE['length'])       # one nudge...
        nudges = [m['content'] for m in client.calls[2][2] if m['role'] == 'user'][1:]
        self.assertEqual(nudges, [react.NUDGE['length']]*2)                     # ...one per empty turn
        client, _, (outcome, _) = self.run_loop([{'content': '  '}, {'tool': 'bash'}, {'content': 'done'}])
        self.assertEqual((outcome, len(client.calls)), ('response', 3))                 # ...and one is often enough
        self.assertEqual([m['content'] for m in client.calls[1][2] if m['role'] == 'user'], ['GOAL', react.NUDGE['empty']])

    def test_a_reply_cut_after_its_tool_calls_still_runs_the_whole_calls(self):
        # the reasoning spent the output limit; the last call's arguments are cut mid-JSON
        client, worker, (outcome, _) = self.run_loop([
            {'tools': [{'name': 'bash', 'arguments': {'command': 'ls'}}, {'name': 'bash', 'raw': '{"command": "ls'}],
             'finish': 'length'},
            {'content': 'done'}])
        self.assertEqual((outcome, len(worker.calls)), ('response', 1))
        answers = self.tool_messages(client.calls[1][2])
        self.assertEqual(['"isError": true' in message['content'] for message in answers], [False, True])

    def test_old_tool_results_are_folded_first_to_hold_the_context(self):
        big, messages = 'x'*10000, [dict(role='system', content='s'), dict(role='user', content='g')]
        for n in range(40):
            messages += [dict(role='assistant', content='', tool_calls=[{'id': f'c{n}'}]), dict(role='tool', content=big)]
        folded = react.fold(messages)
        self.assertLessEqual(sum(len(message['content']) for message in folded), react.CONTEXT_CAP)
        self.assertEqual([m['content'] for m in folded[:2]], ['s', 'g'])                    # the framing stays
        self.assertEqual(len(self.tool_messages(folded)), 40)                                # every call keeps an answer
        states = ['omitted' if 'omitted' in m['content'] else 'full' for m in self.tool_messages(folded)]
        self.assertEqual((states.count('omitted'), states[:6], states[-1]), (5, ['omitted']*5+['full'], 'full'))
        self.assertIs(react.fold(folded), folded)                                           # idempotent
        self.assertEqual(len(self.tool_messages(react.fold(folded))), 40)

    def test_the_wall_budget_ends_the_loop(self):
        ticks = iter([1000.0]*3+[0.0, 0.0])
        client = FakeClient({'react': [{'tool': 'bash'}]*10})
        with self.assertRaises(hw.BudgetExhausted):
            react.solve(client, FakeWorker({'bash': BASH_OK}), TOOLS, 'GOAL', self.trace, self.events, lambda: next(ticks))
        self.assertEqual(len(client.calls), 1)

    def test_each_turn_is_one_ledger_request(self):
        folder = Path(tempfile.mkdtemp(prefix='phmforge-react-client-'))
        try:
            made, transport, _ = client_in(folder, [
                Response(stream(calls=[{'name': 'bash', 'arguments': {'command': 'ls'}}])), Response(stream('done'))])
            worker = FakeWorker({'bash': BASH_OK})
            outcome, record = react.solve(made, worker, TOOLS, 'GOAL', self.trace, self.events, lambda: 1000.0)
            self.assertEqual((outcome, record), ('response', {'turns': 2, 'final_message': 'done'}))
            first = json.loads((folder/'model_gateway/agent/001_receipt.json').read_text())
            second = json.loads((folder/'model_gateway/agent/002_receipt.json').read_text())
            self.assertEqual([(first['phase'], first['step']), (second['phase'], second['step'])], [('react', 1), ('react', 2)])
            sent = transport.seen[1][0]['messages']
            self.assertEqual([message['role'] for message in sent], ['system', 'user', 'assistant', 'tool'])
            self.assertEqual(sent[3]['tool_call_id'], sent[2]['tool_calls'][0]['id'])
            self.assertNotIn('reasoning_content', sent[2])            # DeepSeek takes no reasoning back
            self.assertEqual(made.state['requests'], 2)
            made.close()
        finally:
            shutil.rmtree(folder)


if __name__ == '__main__':
    unittest.main()
