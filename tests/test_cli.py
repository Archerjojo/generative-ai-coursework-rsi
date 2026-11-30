"""The command-line result printer accepts immutable learner histories."""
import contextlib
import io
import json
import unittest
from types import MappingProxyType
from unittest.mock import patch

from rsi.cli import main


class CliTests(unittest.TestCase):
    def test_run_prints_json_with_immutable_history(self):
        result = {"status": "complete", "history": [MappingProxyType({"iteration": 1, "score": 0.5})]}
        output = io.StringIO()
        arguments = ["rsi", "run", "--protocol", "unused.json", "--workspace", "unused-workspace"]
        with patch("sys.argv", arguments), patch("rsi.cli.read_json", return_value={"method": "mce"}), \
                patch("rsi.runner.run_experiment", return_value=result) as run, contextlib.redirect_stdout(output):
            main()
        self.assertEqual(json.loads(output.getvalue()), {"status": "complete", "history": [{"iteration": 1, "score": 0.5}]})
        run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
