"""Operational transport replays are same-payload, visible, and bounded."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from rsi.client import ProviderError

spec = importlib.util.spec_from_file_location('diagnose_cli', Path(__file__).parents[1] / 'scripts/diagnose_cli.py')
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


@pytest.mark.parametrize('detail,expected_calls', [('Transport failure (ReadTimeout); reservation retained; no automatic retry', 2), ('HTTP 500; provider body omitted', 1)])
def test_retry_bound_and_whitelisted_diagnostics(tmp_path, monkeypatch, detail, expected_calls):
    calls = []
    def failed(self, *args, **kwargs):
        calls.append((args, kwargs))
        raise ProviderError(detail)
    monkeypatch.setattr(driver, 'original_complete', failed)
    monkeypatch.setattr(driver, 'DIAGNOSTICS_PATH', tmp_path / 'diagnostics.jsonl')
    with pytest.raises(ProviderError):
        driver.diagnostic_complete(SimpleNamespace(config=SimpleNamespace(max_attempts=2)), 'model', [{'role': 'user', 'content': 'task'}], purpose='unit-test')
    assert len(calls) == expected_calls
    assert calls[0] == calls[-1]
    logs = [json.loads(line) for line in driver.DIAGNOSTICS_PATH.read_text().splitlines()]
    assert len(logs) == expected_calls
    assert logs[-1]['same_payload_replay_follows'] is False


def test_successful_replay_returns_only_completed_response(tmp_path, monkeypatch):
    calls = []
    def flaky(self, *args, **kwargs):
        calls.append((args, kwargs))
        if len(calls) == 1:
            raise ProviderError('Transport failure (ReadTimeout); reservation retained; no automatic retry')
        return 'complete'
    monkeypatch.setattr(driver, 'original_complete', flaky)
    monkeypatch.setattr(driver, 'DIAGNOSTICS_PATH', tmp_path / 'diagnostics.jsonl')
    assert driver.diagnostic_complete(SimpleNamespace(config=SimpleNamespace(max_attempts=2)), model='m', messages=[], purpose='test') == 'complete'
    assert calls[0] == calls[1]
    assert json.loads(driver.DIAGNOSTICS_PATH.read_text())['same_payload_replay_follows'] is True
