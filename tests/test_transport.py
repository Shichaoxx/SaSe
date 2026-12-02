import io
import json
from pathlib import Path
import tempfile
import unittest

from sase.cli import MAX_FRAME, doctor, serve
from sase.core import CAPABILITIES, Core


class TransportTest(unittest.TestCase):
    def test_doctor_preserves_each_recorded_host_and_the_latest_capabilities(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "ledger.sqlite3")
            core = Core(path)
            try:
                for call, (name, version, visible) in enumerate([
                    ("pi", "1", True), ("hermes", "2", True), ("pi", "1", False), (None, None, False)
                ]):
                    caps = dict.fromkeys(CAPABILITIES, False)
                    caps["observeTools"] = visible
                    core.handle({"v": 1, "op": "decide", "workspace": "shared", "session": "s",
                                 "run": str(call), "branch": "main", "call_id": "c", "episode_id": "e",
                                 "as_of_seq": 0, "capabilities": caps,
                                 "host": {"name": name, "version": version} if name else None})
            finally:
                core.close()
            snapshot = doctor(path, "shared")
            self.assertEqual([(h["name"], h["version"], h["last_recorded_capabilities"]["observeTools"])
                              for h in snapshot["recorded_hosts"]], [("hermes", "2", True), ("pi", "1", False)])
            self.assertIsNone(snapshot["last_recorded_host"])
            self.assertEqual(snapshot["last_recorded_capabilities"], caps)
            self.assertEqual(doctor(path, "other")["recorded_hosts"], [])

    def test_invalid_frames_do_not_interrupt_following_request(self):
        core = Core(":memory:")
        self.addCleanup(core.close)
        valid = b'{"id":"next","op":"inspect","workspace":"w","v":1}\n'
        data = b"bad json\n" + b"[" * 2048 + b"]" * 2048 + b"\n" + b"x" * (MAX_FRAME + 1) + b"\n" + valid
        sink = io.StringIO()
        serve(core, io.BytesIO(data), sink)
        *errors, result = [json.loads(line) for line in sink.getvalue().splitlines()]
        self.assertEqual([r["error"] for r in errors], ["invalid_request"] * 3)
        self.assertEqual(result, {"id": "next", "ok": True, "result": {"decisions": []}})
