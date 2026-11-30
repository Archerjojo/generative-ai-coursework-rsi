import tempfile
import unittest
from pathlib import Path
from rsi.io import atomic_json, read_json
from rsi.protocol import freeze_run, lock_run, verify_test_gate


class ProtocolTests(unittest.TestCase):
    def test_pilot_cannot_open_test_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock_run(root, {"protocol": {"stage": "pilot"}}, resume=False)
            atomic_json(root / "result.json", {"status": "complete", "artifact": {}})
            with self.assertRaises(ValueError): freeze_run(root)

    def test_changed_artifact_is_rejected_after_freezing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock_run(root, {"protocol": {"stage": "formal"}}, resume=False)
            atomic_json(root / "result.json", {"status": "complete", "artifact": {"rules": "before"}})
            freeze_run(root)
            verify_test_gate(root)
            atomic_json(root / "result.json", {"status": "complete", "artifact": {"rules": "after"}})
            with self.assertRaises(ValueError): verify_test_gate(root)

    def test_resume_requires_identical_data_and_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock_run(root, {"data": "abc", "protocol": {}}, resume=False)
            lock_run(root, {"data": "abc", "protocol": {}}, resume=True)
            with self.assertRaises(ValueError):
                lock_run(root, {"data": "changed", "protocol": {}}, resume=True)


if __name__ == "__main__": unittest.main()
