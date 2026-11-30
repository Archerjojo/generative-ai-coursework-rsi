"""Progress accounting must not turn incomplete provider usage into zero."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("experiment_status", Path(__file__).parents[1] / "scripts" / "experiment_status.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_uncertain_and_partial_usage_keep_known_subtotal_and_unknown_total():
    groups = module.ledger_groups([
        ("complete", "arm", json.dumps({"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7})),
        ("uncertain", "arm", None),
        ("complete", "arm", json.dumps({"prompt_tokens": 3})),
        ("complete", "zero", json.dumps(dict.fromkeys(module.TOKEN_KEYS, 0))),
    ])
    assert groups["arm"]["requests_with_unknown_tokens"] == 2
    assert groups["arm"]["all_request_tokens"] is None
    assert groups["arm"]["prompt_tokens"] is None
    assert groups["arm"]["known_request_token_subtotal"] == {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 7}
    assert groups["zero"]["all_request_tokens"] == dict.fromkeys(module.TOKEN_KEYS, 0)


@pytest.mark.parametrize("value", [True, -1, "3"])
def test_invalid_token_meter_is_rejected(value):
    with pytest.raises(ValueError, match="Invalid token count"):
        module.ledger_groups([("complete", "arm", json.dumps({"prompt_tokens": value}))])
