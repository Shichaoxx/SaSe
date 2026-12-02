import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


source = Path(__file__).resolve().parents[1] / "scripts/appworld-report.py"
spec = importlib.util.spec_from_file_location("appworld_report", source)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class AppWorldReportTests(unittest.TestCase):
    def test_terminal_evidence_and_raw_official_score(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder/"world").mkdir()
            official = dict(task_id="task", success=False, pass_count=1, num_tests=2)
            (folder/"world/score.json").write_text(json.dumps(official))
            row = dict(host="pi", timeout=False, limit_hit=False, upstream_failures=0, tool_failures=0,
                       host_exit=0, task_id="task", result={"result":official}, model_calls=1,
                       completed_by_api=False, trace=[dict(kind="model", call=1, upstream_status=200)])
            self.assertIs(report.inspect_trial(folder, row)["official"], False)
            self.assertIsNone(report.inspect_trial(folder, row)["final"])
            self.assertIs(report.inspect_trial(folder, dict(row, limit_hit=True))["final"], False)
            self.assertIs(report.inspect_trial(folder, dict(row, pi_terminal={"stop_reason":"stop"}))["final"], False)
            self.assertIsNone(report.inspect_trial(folder, dict(row, pi_terminal={"stop_reason":"error"}))["final"])
            self.assertIsNone(report.inspect_trial(folder, dict(row, host="hermes"))["final"])
            self.assertIs(report.inspect_trial(folder, dict(row, host="hermes", host_completion={"completed":True}))["final"], False)

    def test_immediate_worker_operation(self):
        first = dict(kind="tool",call=1,ok=True)
        valid = dict(kind="tool",call=2,ok=True)
        invalid = dict(kind="tool",call=2,ok=False)
        self.assertIs(report.accepted_next([first,valid]), True)
        self.assertIs(report.accepted_next([first,invalid]), False)
        self.assertIsNone(report.accepted_next([first,valid,invalid]))
        self.assertIsNone(report.accepted_next([first,dict(valid,call=3)]))

    def test_future_feedback_requires_another_reply_and_a_single_state(self):
        rounds = [(1, 'list', True, 'inspect'), (2, 'call', False, 'repair'),
                  (3, 'call', True, 'verify'), (3, 'call', False, 'repair'),
                  (4, 'call', True, 'verify')]
        tools = [dict(kind='tool', call=n, operation=op, ok=ok) for n, op, ok, _ in rounds]
        replies = [dict(kind='model', call=n, upstream_status=200) for n in (1, 2, 3, 4)]
        events = [dict(id=i, operation=op, ok=ok, feedback=state)
                  for i, (_, op, ok, state) in enumerate(rounds, 1)]
        retrieval = dict(events=events, decision=dict(first_round_feedback='inspect', feedback_ids=[1]))
        self.assertEqual(report.later_feedback(tools + replies, retrieval), ('inspect', {'repair'}))
        self.assertIsNone(report.later_feedback(tools[1:] + replies, retrieval))
        rejected = [dict(r, upstream_status=500) if r['call'] == 3 else r for r in replies]
        self.assertEqual(report.later_feedback(tools + rejected, retrieval), ('inspect', set()))
