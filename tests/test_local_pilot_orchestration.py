import importlib.util
import fcntl
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "local_pilot.py"
SPEC = importlib.util.spec_from_file_location("local_pilot_orchestration", SCRIPT)
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


class LocalPilotOrchestrationTests(unittest.TestCase):
    def test_registry_has_only_six_train_dev_arms_and_no_test_membership(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(pilot, "data_sources", return_value={"finer": {}, "appworld": {}}), \
                 patch.object(pilot, "selected_ids", side_effect=lambda protocol: {
                     "train": [protocol["dataset"] + "_train"],
                     "val": [protocol["dataset"] + "_dev"]}):
                registry = pilot.registry_for(Path(temporary) / "pilot")

        self.assertEqual(registry["arms"], {
            "finer": ["baseline", "ace", "mce"],
            "appworld": ["baseline", "ace", "mce"]})
        self.assertEqual(sum(map(len, registry["arms"].values())), 6)
        self.assertTrue(registry["no_test_membership_or_answers_registered"])
        self.assertNotIn("test", registry["task_ids"]["finer"])
        self.assertNotIn("test", registry["task_ids"]["appworld"])
        self.assertFalse(registry["final_test_allowed"])
        self.assertIn("max_response_bytes", registry["provider"])

    def test_exact_child_process_group_is_stopped_after_interrupt(self):
        proc = Mock(pid=123456)
        proc.poll.return_value = None
        with patch.object(pilot.os, "killpg") as kill:
            pilot.stop_child_group(proc)
        kill.assert_called_once_with(proc.pid, pilot.signal.SIGINT)
        proc.wait.assert_called_once_with(timeout=35)

    def test_concurrent_coordinator_is_rejected_before_model_operations(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            with (run_dir / "coordinator.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with patch.object(pilot, "_run_locked") as execute:
                    with self.assertRaisesRegex(RuntimeError, "Another pilot coordinator"):
                        pilot.run(run_dir)
                    execute.assert_not_called()

    def test_registration_refuses_to_replace_existing_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            existing = Path(temporary) / "pilot"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                pilot.register(existing)

    def test_incomplete_attempted_arm_is_never_replayed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "finer_baseline").mkdir()
            with self.assertRaisesRegex(RuntimeError, "no replay"):
                pilot.preflight_arms(root, {})

    def test_attempt_marker_without_workspace_blocks_replay(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            marker = root / "attempts" / "finer_baseline.json"
            marker.parent.mkdir()
            marker.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "cannot be replayed"):
                pilot.preflight_arms(root, {})


if __name__ == "__main__":
    unittest.main()
