"""One bounded engineering check of decoding and train evidence; never final tests.

Old generations supply fixed training payloads and the exact parser incident.
Historical API train episodes are capacity samples only, never model requests.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rsi.io import atomic_json, canonical, read_json, digest
from rsi.local_client import LocalClientConfig, LocalUsageLedger
from rsi.local_runner import LocalExperiment, make_local_client
from rsi.runner import implementation_hashes
from rsi.ace import Playbook, _REFLECTOR, _CURATOR
from rsi.mce import _BASE_PROMPT, ContextArtifact

RUN = ROOT / "runs/local_remediation_v1"
MODEL = "/home/linjiasu/work/models/Qwen3-14B"
PROTOCOL = {"backend": "local_qwen3", "stage": "pilot", "dataset": "appworld",
    "method": "engineering_remediation", "seed": 42, "context_bytes": 12000,
    "protocol_revision": "local-remediation-v1", "role_contract": "frozen-context-v1",
    "training_feedback_protocol": "exact-core-paged-v1", "evidence_page_bytes": 4096,
    "max_evidence_reads_per_completion": 6, "max_evidence_reads_total": 60,
    "learning_dialogue_reserve_tokens": 4096, "max_run_seconds": 1800}


def fixed_inputs():
    pilot = ROOT / "runs/local_qwen3_pilot_v3"
    generations = [json.loads(line) for line in (pilot / "server/generations.jsonl").open()]
    incident = next(r for r in generations if r["request_id"] == "1ec03e7afa45495194fc4b64466cc5c0")
    base = next(r["payload"]["messages"][:2] for r in generations
                if r["payload"]["messages"][0]["content"].startswith("You are the MCE base-agent")
                and json.loads(r["payload"]["messages"][1]["content"]).get("task", "").startswith("appworld:"))
    raw = read_json(next((pilot / "appworld_mce/raw_training").glob("*.json")))
    prior = read_json(ROOT / "runs/formal_appworld_mce/learning/iteration_001/prior_rollout/train.json")
    wanted = {(v["id"], v["context_digest"]) for v in prior["rollouts"]}
    historical = []
    for p in sorted((ROOT / "runs/formal_appworld_mce/episodes/train").glob("*.json")):
        r = read_json(p)
        if (r["id"], r["context_digest"]) in wanted:
            historical.append({**r, "split": "train"})
    assert len(raw) == 3 and len(historical) == 6
    return incident, base, raw, historical


def engineering_experiment(rows, client, workspace, protocol=None):
    exp = LocalExperiment.__new__(LocalExperiment)
    exp.protocol = {**PROTOCOL, **(protocol or {})}
    exp.workspace, exp.dataset, exp.client = workspace, "appworld", client
    exp.model, exp.context_bytes = "Qwen3-14B-local", 12000
    exp.started, exp.phase, exp._events_lock = time.monotonic(), "training_evidence_validation", threading.Lock()
    exp.train_dicts = lambda: [{"id": v["id"], "split": "train"} for v in rows]
    return exp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "generate", "remaining"), required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    count = lambda messages: len(tokenizer.apply_chat_template(messages, tokenize=True,
                        add_generation_prompt=True, enable_thinking=False))
    incident, base, raw, historical = fixed_inputs()
    if args.stage == "prepare":
        RUN.mkdir(parents=True, exist_ok=False)
        cfg = LocalClientConfig(base_url="http://127.0.0.1:8765/v1", model="Qwen3-14B-local",
            model_path=MODEL, model_revision="40c069824f4251a91eefaf281ebe4c544efd3e18",
            ledger_file=str(RUN / "usage.sqlite3"), context_limit_tokens=32768,
            max_output_tokens=4096, max_requests=32, timeout_seconds=240,
            generation_protocol="suppress_think_tokens_v1", answer_parser="strict_nonthinking_v1",
            cache_namespace="qwen3-local-remediation-v1")
        atomic_json(RUN / "provider.json", asdict(cfg))
        dummy = SimpleNamespace(config=cfg, _input_tokens=count)
        checks = []
        for sample, rows in (("local3", raw), ("historical6_capacity_only", historical)):
            exp = engineering_experiment(rows, dummy, RUN / "capacity" / sample)
            views = [exp._training_view(row) for row in rows]
            envelope = json.loads(base[1]["content"])
            for name, files in (("empty", {}), ("representative12KB", {"rules.md": ("Verify app documentation and task constraints.\n" * 300)[:12000]})):
                payload = {**envelope, "training_rollouts": views, "prior_best_files": files}
                for point, tail in (("first", []), ("after_write", [
                        {"role":"assistant", "content":canonical({"action":"write","path":"rules.md","content":"Verify documented parameters before API calls."})},
                        {"role":"user", "content":'{"written":"rules.md"}'}])):
                    messages = [base[0], {"role":"user", "content":canonical(payload)}, *tail]
                    with patch("rsi.runner.Experiment.completion", return_value="{}") as captured:
                        exp.completion(model=cfg.model, messages=messages)
                    final = captured.call_args.kwargs["messages"]
                    tokens = count(final)
                    checks.append({"sample":sample, "context":name,"point":point,
                        "input_tokens":tokens,"output_reserve":4096,"dialogue_reserve":4096,
                        "required":tokens+8192,"available":32768,"fits":tokens+8192<=32768})
        atomic_json(RUN / "capacity.json", {"checks":checks,"no_generation":True,
            "historical_samples_capacity_only":True,"all_fit":all(c["fits"] for c in checks)})
        registry = {"phase":"local-remediation-v1", "created_at":datetime.now(timezone.utc).isoformat(),
            "purpose":"engineering validation only; no new performance comparison",
            "protocol":PROTOCOL,"provider":asdict(cfg),"source_hashes":implementation_hashes(),
            "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "max_requests":32,"max_seconds":1800,"max_automatic_revisions":0,
            "final_test_allowed":False,"formal_run_allowed":False,
            "training_ids":[v["id"] for v in raw],"old_pilot_immutable":True,
            "cases":["exact_incident_payload_with_new_decoding", "each_train_reflector_curator",
                     "mce_base_three_exact_cores", "actual_evidence_read_protocol"],
            "acceptance":"normal EOS, no think tags, valid role schemas, exact supervision and code, all capacity checks fit; positive gains not required"}
        atomic_json(RUN / "registry.json", registry)
        print(canonical({"stage":"prepared","capacity_checks":len(checks),"all_fit":all(c["fits"] for c in checks),"max_required":max(c["required"] for c in checks)}))
        return 0
    registry = read_json(RUN / "registry.json")
    if registry["source_hashes"] != implementation_hashes():
        raise RuntimeError("Registered sources changed")
    remaining = args.stage == "remaining"
    if not remaining and (RUN / "started.json").exists():
        raise RuntimeError("No automatic replay of this fixed validation")
    if remaining:
        if (RUN / "remaining_started.json").exists():
            raise RuntimeError("Remaining cases already attempted")
        previous = read_json(RUN / "results.json")
        if previous["ledger"]["requests"] != 2 or previous["cases"][-1]["error_class"] != "AssertionError":
            raise RuntimeError("Unexpected prior diagnostic state")
        atomic_json(RUN / "remaining_started.json", {
            "purpose":"Run only already-declared independent ACE/MCE cases; never repeat failed evidence probe",
            "original_failed_results":previous,"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    if not read_json(RUN / "capacity.json")["all_fit"]:
        raise RuntimeError("Capacity acceptance failed")
    if not remaining:
        atomic_json(RUN / "started.json", {"at":datetime.now(timezone.utc).isoformat()})
    client = make_local_client(RUN / "provider.json", PROTOCOL)
    exp = engineering_experiment(raw, client, RUN / "learning")
    exp.workspace.mkdir(parents=True, exist_ok=remaining)
    views = [exp._training_view(row) for row in raw]
    results = read_json(RUN / "results.json")["cases"] if remaining else []
    def save():
        atomic_json(RUN / "results.json", {"cases":results, "ledger":client.ledger.summary(),
            "all_pass":bool(results) and all(c["passed"] for c in results),
            "final_test_accessed":False,"formal_ready":False,"performance_scores_produced":False})
    try:
        # Only the decoding constraint differs from this exact historical payload.
        from rsi.appworld_env import extract_react_code
        if not remaining:
            answer = client.complete(client.config.model, incident["payload"]["messages"], purpose="remediation:exact_incident")
            code, _ = extract_react_code(answer)
            import ast
            assert code and ast.parse(code).body
            atomic_json(RUN / "incident_new_output.json", {"response":answer,"usage":client.last_metadata})
            results.append({"case":"exact_incident","passed":True}); save()
        # A deliberate read is a protocol test, not an ordinary benchmark prompt.
        record = views[0]["_training_evidence"]["record_id"]
        read_prompt = [
            {"role":"system", "content":"You are the ACE Reflector. This is an evidence-interface check. First read the requested observation with the exact tool action. After receiving the page return JSON {\"verified\":true}."},
            {"role":"user", "content":canonical({"training_rollout":views[0], "required_first_action":{
                "tool":"read_training_evidence","record_id":record,"field":"observation","step":0,"offset":0,"length":256}})}]
        if not remaining:
            before = exp._evidence_reads_used if hasattr(exp, "_evidence_reads_used") else 0
            answer = exp.completion(model=exp.model,messages=read_prompt)
            assert json.loads(answer).get("verified") is True and exp._evidence_reads_used > before
            results.append({"case":"actual_model_read_tool","passed":True}); save()
        for row, view in zip(raw, views):
            messages = [{"role":"system","content":_REFLECTOR},
                        {"role":"user","content":canonical({"task":"appworld: offline context learning.", "training_rollout":view,"playbook":Playbook().to_dict()})}]
            reflection = json.loads(exp.completion(model=exp.model,messages=messages))
            assert isinstance(reflection.get("analysis"), str) and isinstance(reflection.get("lessons"), list)
            Playbook().apply_feedback(reflection.get("bullet_feedback",[]))
            answer = exp.completion(model=exp.model,messages=[{"role":"system","content":_CURATOR},
                {"role":"user","content":canonical({"task":"appworld: offline context learning.","training_rollout":view,
                    "reflection":reflection,"playbook":Playbook().to_dict()})}])
            operations = json.loads(answer)["operations"]
            playbook = Playbook().apply_delta(operations)
            atomic_json(RUN / ("ace_"+row["id"]+".json"), {"reflection":reflection,"curation":json.loads(answer),"playbook":playbook.to_dict()})
            results.append({"case":"ace_reflect_curate:"+row["id"],"passed":True}); save()
        payload = json.loads(base[1]["content"])
        payload["training_rollouts"] = views
        payload["prior_best_files"] = {}
        text = exp.completion(model=exp.model,messages=[{"role":"system","content":_BASE_PROMPT},
            {"role":"user","content":canonical(payload)}])
        value = json.loads(text)
        files = value.get("files")
        if files is None and value.get("action") == "write":
            files = {value["path"]:value["content"]}
            # Require a real finish within two workspace actions for this probe.
            text2 = exp.completion(model=exp.model,messages=[{"role":"system","content":_BASE_PROMPT},
                {"role":"user","content":canonical(payload)}, {"role":"assistant","content":text},
                {"role":"user","content":canonical({"written":value["path"],"remaining_workspace_actions":1})}])
            final = json.loads(text2)
            assert final.get("action") == "finish" or "files" in final
            files = final.get("files",files)
        assert isinstance(files,dict) and files
        candidate = ContextArtifact(files,12000)
        candidate.render("test procedure")
        atomic_json(RUN / "mce_base.json", {"files":files,"response":value})
        results.append({"case":"mce_base_exact_training_cores","passed":True}); save()
    except Exception as exc:
        results.append({"case":"stopped","passed":False,"error_class":type(exc).__name__,"error":str(exc)[:300]})
        save()
        raise
    print(canonical({"completed_cases":len(results),"requests":client.ledger.summary(),"formal_ready":False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
