"""Real accounting clocks must survive AppWorld's simulated task time."""
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rsi.client import Ledger
from rsi.runner import Experiment


class RealClockTests(unittest.TestCase):
    def test_clock_helpers_ignore_simulated_python_time(self):
        from rsi.clock import epoch_time, monotonic
        before_monotonic = time.clock_gettime(time.CLOCK_MONOTONIC)
        before_epoch = time.clock_gettime(time.CLOCK_REALTIME)
        with patch("time.monotonic", return_value=9e15), patch("time.time", return_value=-9e15):
            measured_monotonic = monotonic()
            measured_epoch = epoch_time()
        after_monotonic = time.clock_gettime(time.CLOCK_MONOTONIC)
        after_epoch = time.clock_gettime(time.CLOCK_REALTIME)
        self.assertLessEqual(before_monotonic, measured_monotonic)
        self.assertLessEqual(measured_monotonic, after_monotonic)
        self.assertLessEqual(before_epoch, measured_epoch)
        self.assertLessEqual(measured_epoch, after_epoch)

    def test_ledger_creation_uses_real_epoch_during_task_time_freeze(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Ledger(Path(directory) / "ledger.sqlite3", 1, 1)
            before = time.clock_gettime(time.CLOCK_REALTIME)
            with patch("time.monotonic", return_value=9e15), patch("time.time", return_value=-9e15):
                request_id = ledger.reserve("synthetic", 0.01, {})
            after = time.clock_gettime(time.CLOCK_REALTIME)
            with ledger.connect() as database:
                created = database.execute("SELECT created FROM requests WHERE id=?", (request_id,)).fetchone()[0]
        self.assertLessEqual(before, created)
        self.assertLessEqual(created, after)

    def test_completion_does_not_mix_real_start_with_simulated_clock(self):
        from rsi.clock import monotonic
        calls = []
        experiment = object.__new__(Experiment)
        experiment.started = monotonic()
        experiment.protocol = {"max_run_seconds": 60, "method": "baseline"}
        experiment.dataset = "appworld"
        experiment.client = SimpleNamespace(complete=lambda *args, **kwargs: calls.append((args, kwargs)) or "OK")
        with patch("time.monotonic", return_value=9e15), patch("time.time", return_value=-9e15):
            self.assertEqual(experiment.completion(model="synthetic-model", messages=[]), "OK")
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
