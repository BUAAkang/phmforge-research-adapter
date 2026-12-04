"""The hand-written plan-and-execute control flow: plan, execute one step, replan."""
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from handwritten_support import TOOLS, BASH_OK, FakeClient, FakeWorker
from phmforge_bench import handwritten as hw, planexec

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
        client, worker, (outcome, record) = self.run_loop({
            'planner': [{'content': '{"steps": ["A", "B", "C"]}'}],
            'executor': [{'tool': 'bash', 'arguments': {'command': 'ls'}}, {'tool': 'bash'}],
            'replanner': [{'content': '{"steps": ["X", "Y"]}'},
                          {'content': '{"response": {"summary": "done", "limitations": "n=1"}}'}]})
        self.assertEqual((outcome, record), ('response', {'final_plan': ['X', 'Y'], 'response': {'summary': 'done', 'limitations': 'n=1'},
                                    'max_steps': 5, 'replan': True}))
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
        client, worker, (outcome, record) = self.run_loop({
            'planner': [{'content': '{"steps": ["A", "B"]}'}],
            'executor': [{'tool': 'bash'}, {'tool': 'bash'}]}, replan=False)
        self.assertEqual((outcome, record['final_plan']), ('plan_completed', ['A', 'B']))
        self.assertEqual([call[0] for call in client.calls], ['planner', 'executor', 'executor'])
        self.assertIn('Step 2: B', client.calls[2][2][1]['content'])
        self.assertEqual(len(worker.calls), 2)

    def test_the_step_cap_ends_the_run(self):
        client, _, (outcome, _) = self.run_loop({
            'planner': [{'content': '{"steps": ["A"]}'}],
            'executor': [{'tool': 'bash'}]*3,
            'replanner': [{'content': '{"steps": ["next"]}'}]*3}, max_steps=2)
        self.assertEqual(outcome, 'steps_exhausted')
        self.assertEqual([call[0] for call in client.calls].count('executor'), 2)

    def test_a_malformed_plan_gets_exactly_one_corrective_retry(self):
        client, _, (outcome, _) = self.run_loop({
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
        client, _, (outcome, _) = self.run_loop({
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

    def test_a_bash_call_with_broken_arguments_is_an_observation_not_a_crash(self):
        # regression: formatting a bash observation assumed the command had run and raised KeyError
        client, worker, (outcome, _) = self.run_loop({
            'planner': [{'content': '{"steps": ["A"]}'}],
            'executor': [{'tools': [{'name': 'bash', 'raw': '{"command": "ls"'}]}],
            'replanner': [{'content': '{"response": {"summary": "s"}}'}]})
        self.assertEqual((outcome, worker.calls), ('response', []))
        replanner = client.calls[2][2][1]['content']
        self.assertIn('"isError": true', replanner)                 # shown to the replanner as a failed call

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
        self.assertEqual(hw.clip('short', 10), 'short')
        cut = hw.clip('x'*100+'END', 20)
        self.assertIn('[truncated]', cut)
        self.assertLess(len(cut), 40)
        self.assertTrue(cut.endswith('END\n[truncated]'))

    def test_a_turn_without_a_tool_call_is_recorded_as_an_observation(self):
        client, worker, (outcome, _) = self.run_loop({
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
        with self.assertRaises(hw.BudgetExhausted):
            planexec.solve(client, worker, TOOLS, 'GOAL', 5, True, self.trace, self.events, lambda: next(ticks))
        self.assertEqual((len(worker.calls), [call[0] for call in client.calls]),
                         (1, ['planner', 'executor']))   # the budget ran out before the first replanner turn


