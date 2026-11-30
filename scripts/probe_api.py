"""One authorized, capped relay probe. No bulk experiment at unknown prices."""
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import requests
from rsi.client import Ledger, load_credential
from rsi.io import atomic_json, digest

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs" / "relay_probe.json"
if OUTPUT.exists():
    raise SystemExit("Probe artifact already exists; no repeat request was sent")

payload = {"model": "gpt-5.6-sol", "messages": [{"role": "user", "content": "Reply exactly OK."}],
           "max_completion_tokens": 64, "stream": False}
ledger = Ledger(ROOT / "runs" / "budget.sqlite3", 10.0, 1000, "CNY")
request_id = ledger.reserve(digest(payload), 10.0,
    {"purpose": "one_authorized_relay_probe", "price_status": "unknown",
     "model": payload["model"], "reservation_reason": "block bulk calls until relay rate is known"})
import os
secret = load_credential(os.environ.get("RSI_CREDENTIAL_FILE", ".env.key"), 3)
session = requests.Session()
session.trust_env = False
started = time.monotonic()
try:
    response = session.post("https://vibeai.tech/v1/chat/completions",
        headers={"Authorization": "Bearer " + secret, "Content-Type": "application/json"},
        json=payload, timeout=(15, 45), allow_redirects=False)
except requests.RequestException as exc:
    ledger.fail(request_id)
    raise SystemExit("Transport error: " + type(exc).__name__) from None
record = {"requested_model": payload["model"], "endpoint": "https://vibeai.tech/v1/chat/completions",
          "http_status": response.status_code, "seconds": time.monotonic() - started,
          "max_completion_tokens": 64, "request_id": request_id,
          "billing": "unknown; entire CNY10 ceiling reserved conservatively, not claimed as actual spend"}
if response.status_code == 200:
    body = response.json()
    choice = body.get("choices", [{}])[0]
    record.update({"returned_model": body.get("model"), "provider_request_id": body.get("id"),
                   "usage": body.get("usage"), "finish_reason": choice.get("finish_reason"),
                   "answer": choice.get("message", {}).get("content")})
    if secret in str(record):
        ledger.fail(request_id)
        raise SystemExit("Response contained credential; not persisted")
    ledger.finish_unpriced(request_id, record)
else:
    ledger.fail(request_id, definitely_uncharged=response.status_code in {400,401,402,403,404,422,429})
atomic_json(OUTPUT, record)
print(__import__("json").dumps(record, ensure_ascii=False, indent=2))
