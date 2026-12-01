"""FiNER runner for RV-ACE (stages 1-2 in experiments/rv_ace/README.md).

Run from the repository root with the project's Python; data/finer must exist
(its files are checked against data/finer/manifest.json on load).

  init          pre-register plan.json: arms, gate parameters, test_ext IDs (0 model calls)
  selfcheck     determinism check: identical prompts twice with fresh caches (train only)
  learn         train one RV arm (rv_ace first; rv_random needs rv_ace complete)
  status        training-side summary and the stage-1 go/no-go check (no test data)
  register-old  bind a frozen artefact of the original formal study for re-evaluation
  freeze        freeze the five RV arms and write the all-arm test barrier
  evaluate      evaluate one frozen arm on test (100 items) or test_ext
  analyze       paired bootstrap tables -> analysis.json / analysis.md
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Iterable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from rsi.io import atomic_json, digest, read_json  # noqa: E402

DATA = ROOT / "data" / "finer"
RESULTS = ROOT / "results" / "finer"
RV_ARMS = ("rv_ace", "rv_no_regression", "rv_no_retry", "rv_no_filter", "rv_random")
OLD_ARMS = ("baseline", "ace", "mce", "ace_no_reflection", "ace_rewrite", "mce_fixed_skill")
SPLITS = ("test", "test_ext")
# 预先登记的门控参数；正式运行前固定，不按测试结果调整
BASE_RV = {"regression_k": 8, "regression_mode": "exact", "verify_retries": 1,
           "admission": "replay", "admission_rate": None, "anti_memorization_ngram": 8,
           "number_filter": True, "max_replay_calls": 6000, "seed": 20261201}
ARM_OVERRIDES = {
    "rv_ace": {},
    "rv_no_regression": {"regression_k": 0},
    "rv_no_retry": {"verify_retries": 0},
    "rv_no_filter": {"anti_memorization_ngram": 0, "number_filter": False},
    "rv_random": {"admission": "random"},  # admission_rate = rv_ace 的实际接受率
}
# 与原正式 ACE 协议相比只放宽预算上限（重试会增加 Curator 调用），不改任何行为参数
PROTOCOL_CHANGES = {"protocol_revision": "rv-ace-finer-v1", "max_learning_calls": 480,
                    "max_evidence_reads_total": 120, "max_run_seconds": 86400}
ACCEPTANCE_BAND = [0.10, 0.90]
TASK_SPEC = "finer: offline context learning. Only training feedback is available."
ANALYSIS = {
    "primary": [["ace", "rv_ace"], ["rv_random", "rv_ace"]],
    "ablations": [["rv_no_regression", "rv_ace"], ["rv_no_retry", "rv_ace"], ["rv_no_filter", "rv_ace"]],
    "context": [["baseline", "rv_ace"], ["mce", "rv_ace"], ["baseline", "ace"], ["baseline", "mce"],
                ["ace", "mce"], ["ace", "ace_no_reflection"], ["ace", "ace_rewrite"],
                ["mce", "mce_fixed_skill"]],
    "pair_order": "[reference, candidate]; delta = candidate - reference, percentage points",
    "splits": ["test", "test_ext", "combined"],
    "bootstrap": {"unit": "item", "repeats": 10000, "seed": 20261123,
                  "interval": "95% percentile, linear interpolation"},
    "missing_item_rule": "an item whose evaluation raised an error scores 0; counts are reported",
    "old_arm_rule": ("old arms are re-evaluated in this study with the same server and client settings; "
                     "agreement with the published per-item test scores is reported"),
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def question_fingerprint(query: str) -> str:
    """Same identity as scripts/prepare_finer.py: whitespace-collapsed question."""
    return hashlib.sha256(" ".join(query.split()).encode("utf-8")).hexdigest()


def rv_hashes() -> dict[str, str]:
    return {path.name: sha256_file(path) for path in sorted(HERE.glob("*.py"))}


def load_plan(study: Path) -> dict[str, Any]:
    plan = read_json(study / "plan.json")
    if read_json(study / "plan_digest.json") != {"digest": digest(plan)}:
        raise SystemExit("plan.json differs from its registered digest")
    return plan


AMENDMENT_SCHEMA = "rv-ace-finer-amendment-v1"
DEFAULT_AMENDMENT_REASON = (
    "rv_no_filter could not finish: one regression replay returned an unusable solver response, and "
    "two Curator proposals exceeded the per-bullet 8,000-byte limit after the playbook collapsed to a "
    "single 7,933-byte rule. Both aborted the item, and a failed record is never retried on resume.")


def load_amendment(study: Path, plan: dict[str, Any]) -> dict[str, Any] | None:
    """The recorded amendment, when the code has moved past the pre-registration."""
    path = study / "amendment.json"
    if not path.exists():
        return None
    amendment = read_json(path)
    if (amendment.get("schema") != AMENDMENT_SCHEMA
            or amendment.get("plan_digest") != digest(plan)
            or amendment.get("after", {}).get("rv_ace.py") != sha256_file(HERE / "rv_ace.py")):
        raise SystemExit("amendment.json does not authorise the current plan and code")
    return amendment


def code_version(plan: dict[str, Any], amendment: dict[str, Any] | None) -> str | None:
    """None for the pre-registered code, else the amendment id."""
    if sha256_file(HERE / "rv_ace.py") == plan["rv_hashes"]["rv_ace.py"]:
        return None
    if amendment is not None:
        return amendment["id"]
    raise SystemExit("rv_ace.py changed since pre-registration; record `amend` first")


def derive_test_ext(shuffled_train: list, shuffled_val: list, train_limit: int, val_limit: int,
                    blocked_fingerprints: Iterable[str], test_fingerprints: Iterable[str]):
    """Unused items after the formal seeded-shuffle selection, minus anything seen.

    ``blocked_fingerprints`` covers the formal train/val items and every item an
    earlier pilot or smoke run used; ``test_fingerprints`` removes duplicates of
    the official test split. Duplicates inside test_ext keep the first copy.
    """
    blocked, test, kept = set(blocked_fingerprints), set(test_fingerprints), set()
    ids, excluded = [], Counter()
    for source, items in (("train", shuffled_train[train_limit:]), ("val", shuffled_val[val_limit:])):
        for example in sorted(items, key=lambda e: int(e.id)):
            fingerprint = question_fingerprint(example.query)
            if fingerprint in blocked:
                excluded[f"{source}:seen_in_learning_or_pilot"] += 1
            elif fingerprint in test:
                excluded[f"{source}:duplicates_test"] += 1
            elif fingerprint in kept:
                excluded[f"{source}:duplicate_within_test_ext"] += 1
            else:
                kept.add(fingerprint)
                ids.append(f"{source}:{example.id}")
    return ids, dict(excluded)


def _test_fingerprints() -> set[str]:
    # 只读取 test 的 question 字段做去重，不输出也不保存任何测试答案
    manifest = read_json(DATA / "manifest.json")
    content = (DATA / "test.jsonl").read_bytes()
    if hashlib.sha256(content).hexdigest() != manifest["files"]["test.jsonl"]["sha256"]:
        raise SystemExit("FiNER test file differs from the manifest")
    return {question_fingerprint(json.loads(line)["question"])
            for line in content.decode("utf-8").splitlines() if line.strip()}


def _published_old_arms() -> dict[str, dict[str, Any]]:
    rows = {}
    with (RESULTS / "scores.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["dataset"] == "finer" and row["split"] == "test":
                rows[row["method"]] = {
                    "artifact_digest": row["selected_artifact_digest"],
                    "published_test_score": float(row["supplemental_score"]),
                    "published_fallback_count": int(row["fallback_count"]),
                    "published_validation_score": float(row["validation_selection_score"])}
    if set(rows) != set(OLD_ARMS):
        raise SystemExit("results/finer/scores.csv does not list the six published arms")
    return rows


def _implementation_hashes() -> dict[str, str]:
    from rsi.runner import implementation_hashes
    return implementation_hashes()


def make_provider(study: Path, ws: Path, base_url: str | None, ledger_name: str) -> Path:
    provider = dict(read_json(study / "provider_template.json"))
    provider["ledger_file"] = str((ws / ledger_name).resolve())
    if base_url:
        provider["base_url"] = base_url
    path = ws / ("provider_" + ledger_name.removesuffix(".sqlite3") + ".json")
    atomic_json(path, provider)
    return path


def render_artifact(artifact: dict[str, Any], context_bytes: int) -> Callable[[str], str]:
    kind = artifact["kind"]
    if kind == "empty":
        return lambda _: ""
    if kind == "ace":
        from rsi.ace import Playbook
        text = Playbook.from_dict(artifact["playbook"]).render()
        return lambda _: text
    if kind == "mce":
        from rsi.mce import ContextArtifact
        context = ContextArtifact(artifact["files"])
        return lambda query: context.render(query, max_bytes=context_bytes)
    raise SystemExit(f"Unknown artifact kind {kind!r}")


# ---------------------------------------------------------------- init

def cmd_init(study: Path, provider_template: Path, max_requests: int | None) -> None:
    from rsi.finer import load_examples
    study = study.resolve()
    if (study / "plan.json").exists():
        raise SystemExit("plan.json already exists; a pre-registration is never replaced")
    formal = read_json(RESULTS / "protocol_finer.json")
    seed = formal["seed"]
    train, val = load_examples(DATA, "train"), load_examples(DATA, "val")
    random.Random(seed).shuffle(train)
    random.Random(seed + 1).shuffle(val)
    formal_train, formal_val = train[:formal["train_limit"]], val[:formal["val_limit"]]
    # 早期 API 阶段的 pilot/smoke 按源顺序取前 40/20 题，同样视为“看过”
    pilot = [*load_examples(DATA, "train", 40), *load_examples(DATA, "val", 20)]
    blocked = [question_fingerprint(e.query) for e in (*formal_train, *formal_val, *pilot)]
    test_ext, excluded = derive_test_ext(train, val, formal["train_limit"], formal["val_limit"],
                                         blocked, _test_fingerprints())
    template = read_json(provider_template)
    if max_requests is not None:
        template["max_requests"] = max_requests
    template.pop("ledger_file", None)
    manifest = read_json(DATA / "manifest.json")
    plan = {
        "schema": "rv-ace-finer-plan-v1",
        "created_utc": now(),
        "formal_protocol": formal,
        "protocol": {**formal, **PROTOCOL_CHANGES, "method": "rv_ace"},
        "rv_base_config": BASE_RV,
        "arm_overrides": ARM_OVERRIDES,
        "acceptance_band": ACCEPTANCE_BAND,
        "train_ids": [e.id for e in formal_train],
        "val_ids": [e.id for e in formal_val],
        "test_ids": [str(i) for i in range(manifest["files"]["test.jsonl"]["count"])],
        "test_ext_ids": test_ext,
        "test_ext_exclusions": excluded,
        "finer_manifest_sha256": sha256_file(DATA / "manifest.json"),
        "provider": {k: v for k, v in template.items() if k != "base_url"},
        "old_arms": _published_old_arms(),
        "analysis": ANALYSIS,
        "implementation_hashes": _implementation_hashes(),
        "rv_hashes": rv_hashes(),
    }
    study.mkdir(parents=True, exist_ok=True)
    atomic_json(study / "provider_template.json", template)
    atomic_json(study / "plan.json", plan)
    atomic_json(study / "plan_digest.json", {"digest": digest(plan)})
    print(json.dumps({"plan": str(study / "plan.json"), "plan_digest": digest(plan),
                      "train": len(plan["train_ids"]), "val": len(plan["val_ids"]),
                      "test": len(plan["test_ids"]), "test_ext": len(test_ext),
                      "test_ext_exclusions": excluded}, indent=2))


# ---------------------------------------------------------------- selfcheck

def cmd_selfcheck(study: Path, base_url: str | None, count: int, tag: str) -> None:
    from rsi.ace import Playbook
    from rsi.local_runner import LocalExperiment, make_local_client
    from rsi.runner import Experiment
    plan = load_plan(study)
    published = Playbook.from_dict(read_json(RESULTS / "artifacts" / "ace" / "playbook.json")["playbook"])
    root = study / "selfcheck" / (tag + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    runs = []
    for rep in (1, 2):
        ws = root / f"rep{rep}"
        ws.mkdir(parents=True)
        protocol = {**plan["protocol"], "method": "selfcheck"}
        client = make_local_client(make_provider(study, ws, base_url, "usage.sqlite3"), protocol)
        exp = LocalExperiment(protocol, client, ws)
        rows = []
        for label, playbook in (("empty", Playbook()), ("published_ace", published)):
            text = playbook.render()
            for example in exp.train_dicts()[:count]:
                rollout = Experiment.generate(exp, example, lambda _, text=text: text)
                rows.append({"playbook": label, "id": example["id"], "score": rollout["score"],
                             "raw_sha256": hashlib.sha256(rollout["raw"].encode("utf-8")).hexdigest(),
                             "cache_hit": bool(client.last_metadata.get("cache_hit"))})
        runs.append(rows)
    same = [a["raw_sha256"] == b["raw_sha256"] and a["score"] == b["score"] for a, b in zip(*runs)]
    report = {"utc": now(), "tag": tag, "base_url": base_url, "items": count, "pairs": len(same),
              "identical_pairs": sum(same), "cache_hits": sum(r["cache_hit"] for rows in runs for r in rows),
              "pass": all(same) and not any(r["cache_hit"] for rows in runs for r in rows),
              "runs": runs}
    atomic_json(study / f"selfcheck_finer_{tag}.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=2))
    if not report["pass"]:
        raise SystemExit("Determinism self-check FAILED: replay attribution is not valid on this server")


def selfcheck_summary(study: Path) -> dict[str, Any] | None:
    """Per-server pass flags plus whether different servers produced identical outputs."""
    reports = {path.stem.removeprefix("selfcheck_finer_"): read_json(path)
               for path in sorted(study.glob("selfcheck_finer_*.json"))}
    if not reports:
        return None
    outputs = {tag: [(r["playbook"], r["id"], r["raw_sha256"]) for r in report["runs"][0]]
               for tag, report in reports.items()}
    first = next(iter(outputs.values()))
    return {"pass": {tag: report["pass"] for tag, report in reports.items()},
            "identical_across_servers": all(rows == first for rows in outputs.values())
            if len(outputs) > 1 else None}


# ---------------------------------------------------------------- amendment

def cmd_amend(study: Path, reason: str) -> None:
    """Record a code amendment. plan.json itself is never replaced."""
    plan = load_plan(study)
    if (study / "all_frozen.json").exists():
        raise SystemExit("The test barrier is already written; the code cannot change now")
    after = {"rv_ace.py": sha256_file(HERE / "rv_ace.py"),
             "run_finer.py": sha256_file(HERE / "run_finer.py")}
    changed = sorted(name for name, value in after.items() if plan["rv_hashes"].get(name) != value)
    if not changed:
        print(json.dumps({"amendment": None, "reason": "the code still matches the pre-registration"}))
        return
    record = {
        "schema": AMENDMENT_SCHEMA, "id": "amendment-1", "created_utc": now(),
        "plan_digest": digest(plan), "changed_files": changed, "reason": reason,
        "before": {name: plan["rv_hashes"].get(name) for name in after}, "after": after,
        "rule_change": ("A transaction that cannot be verified is not committed: an unusable replay "
                        "response, or a Curator proposal that exhausts its bounded attempts, becomes "
                        "rejected_unverified and the playbook is rolled back."),
        "unchanged_behaviour": ("Only two exception paths changed, and both previously ended the item "
                                "with status=failed. An arm whose records are all complete never "
                                "entered them, so its decisions and artefact are unchanged; `audit` "
                                "checks this mechanically."),
        "repair": ("learn --retry-failed re-executes only the records with status=failed or stopped; "
                   "learn --fresh moves the arm aside and retrains it under the amended code"),
    }
    path = study / "amendment.json"
    if path.exists():
        existing = read_json(path)
        if ({k: v for k, v in existing.items() if k != "created_utc"}
                != {k: v for k, v in record.items() if k != "created_utc"}):
            raise SystemExit("Another amendment is already recorded; amendments are never replaced")
    else:
        atomic_json(path, record)
    print(json.dumps(read_json(path), indent=2))


# ---------------------------------------------------------------- repair helpers

def retire_arm(study: Path, ws: Path, arm: str) -> None:
    """Move an existing arm aside. Nothing is deleted."""
    if not ws.exists():
        return
    if study.resolve() not in ws.resolve().parents:
        raise SystemExit("Refusing to move an arm directory that is not inside the study")
    retired = study / "arms_retired" / f"{arm}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    if retired.exists():
        raise SystemExit(f"{retired} already exists; wait a second and retry")
    retired.parent.mkdir(parents=True, exist_ok=True)
    ws.rename(retired)
    print(json.dumps({"arm": arm, "retired_to": str(retired)}), flush=True)


def adopt_amendment(ws: Path, plan: dict[str, Any], amendment: dict[str, Any],
                    identity: dict[str, Any]) -> dict[str, Any]:
    """Let an arm finish under the amended code, recording exactly what changed.

    Only the code hash and the amendment log may differ from the locked
    identity; if the plan, protocol, config or data moved, the repair is
    refused rather than papered over.
    """
    path = ws / "experiment.json"
    if not path.exists():
        raise SystemExit("--retry-failed needs an existing arm to repair")
    stored = read_json(path)

    def stable(value: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in value.items() if k not in {"rv_ace_sha256", "amendments"}}

    if stable(stored) != stable(identity):
        raise SystemExit("The locked identity differs from this plan/config/data; refusing to repair")
    if [m for m in stored.get("amendments", []) if m.get("id") == amendment["id"]]:
        return stored
    if stored.get("rv_ace_sha256") != plan["rv_hashes"]["rv_ace.py"]:
        raise SystemExit("This arm is not on the pre-registered code; refusing to amend it")
    migrated = dict(stored, rv_ace_sha256=amendment["after"]["rv_ace.py"],
                    amendments=[*stored.get("amendments", []), {
                        "id": amendment["id"], "utc": now(),
                        "rv_ace_sha256_before": stored["rv_ace_sha256"],
                        "rv_ace_sha256_after": amendment["after"]["rv_ace.py"],
                        "scope": "records with status=failed or stopped"}])
    atomic_json(path, migrated)
    print(json.dumps({"amended_identity": str(path), "amendment": amendment["id"]}), flush=True)
    return migrated


def rename_failed_records(learning: Path, amendment_id: str) -> list[dict[str, Any]]:
    """Move failed records aside so ACE executes those items again.

    A cheap repair is only sound if a failed record never changed the playbook:
    every later record must still expect the same digest. Anything else is
    refused, and the old record is kept next to the item as evidence.
    """
    from rsi.ace import Playbook
    materialised: list[tuple[Path, dict[str, Any]]] = []
    for epoch in sorted(learning.glob("epoch_*")):
        for item in sorted(epoch.glob("item_*")):
            if (item / "record.json").exists():
                materialised.append((item, read_json(item / "record.json")))
    rows = []
    for position, (item, record) in enumerate(materialised):
        if record.get("status") not in {"failed", "stopped"}:
            continue
        before = record["before_digest"]
        if Playbook.from_dict(record["playbook"]).digest != before:
            raise SystemExit(f"{item}: a failed record moved the playbook; the repair is unsafe")
        if position + 1 < len(materialised):
            if materialised[position + 1][1]["before_digest"] != before:
                raise SystemExit(f"{item}: a later record expects another playbook; the repair is unsafe")
        backup = item / f"record.superseded_{amendment_id}.json"
        if backup.exists():
            raise SystemExit(f"{item}: this failed record was already superseded")
        rows.append({"item": f"{item.parent.name}/{item.name}", "status": record["status"],
                     "error": record.get("error"), "before_digest": before,
                     "record_sha256": sha256_file(item / "record.json")})
        (item / "record.json").rename(backup)
    if rows:
        log = learning.parent / "retry_failed.json"
        history = read_json(log)["runs"] if log.exists() else []
        atomic_json(log, {"runs": [*history, {
            "utc": now(), "amendment": amendment_id, "records": rows,
            "rv_ace_sha256": sha256_file(HERE / "rv_ace.py")}]})
    return rows


# ---------------------------------------------------------------- learn

def cmd_learn(study: Path, arm: str, base_url: str | None, resume: bool, *,
              retry_failed: bool = False, fresh: bool = False) -> None:
    from rsi.ace import ACEConfig, ACEStop
    from rsi.client import BudgetExceeded
    from rsi.local_runner import LocalExperiment, make_local_client
    from rsi.protocol import lock_run
    from rsi.runner import Experiment
    from rv_ace import RVACELearner, RVConfig, summarize_decisions

    plan = load_plan(study)
    amendment = load_amendment(study, plan)
    if (study / "all_frozen.json").exists():
        raise SystemExit("The test barrier is already written; no further learning is allowed")
    if _implementation_hashes() != plan["implementation_hashes"]:
        raise SystemExit("src/rsi changed since pre-registration")
    version = code_version(plan, amendment)
    if retry_failed and fresh:
        raise SystemExit("--retry-failed and --fresh are different repairs; pick one")
    overrides = dict(plan["arm_overrides"][arm])
    if arm == "rv_random":
        reference = study / "arms" / "rv_ace" / "result.json"
        if not reference.exists() or read_json(reference).get("status") != "complete":
            raise SystemExit("rv_random needs a complete rv_ace run first")
        rate = read_json(reference)["rv_summary"]["acceptance_rate"]
        if rate is None:
            raise SystemExit("rv_ace produced no gated proposals; rv_random is undefined")
        overrides["admission_rate"] = rate
    rv_config = RVConfig(**{**plan["rv_base_config"], **overrides})
    protocol = {**plan["protocol"], "method": arm}
    ws = study / "arms" / arm
    if fresh:
        retire_arm(study, ws, arm)
    ws.mkdir(parents=True, exist_ok=True)
    client = make_local_client(make_provider(study, ws, base_url, "usage.sqlite3"), protocol)
    exp = LocalExperiment(protocol, client, ws)
    train_ids, val_ids = [v["id"] for v in exp.train_dicts()], [v.id for v in exp.val]
    if train_ids != plan["train_ids"] or val_ids != plan["val_ids"]:
        raise SystemExit("Loaded learning data differs from the pre-registration")
    identity = {"schema_version": 1, "kind": "rv-ace-finer-arm", "plan_digest": digest(plan), "arm": arm,
                "protocol": protocol, "rv_config": asdict(rv_config),
                "provider": {k: v for k, v in asdict(client.config).items() if k != "base_url"},
                "source": exp.source, "implementation_hashes": plan["implementation_hashes"],
                "rv_ace_sha256": sha256_file(HERE / "rv_ace.py"),
                "train_ids": train_ids, "val_ids": val_ids}
    if retry_failed:
        if version is None:
            raise SystemExit("--retry-failed needs a recorded amendment")
        resume = True
        identity = adopt_amendment(ws, plan, amendment, identity)
    lock_run(ws, identity, resume=resume)
    if (ws / "result.json").exists() and read_json(ws / "result.json").get("status") == "complete":
        print(json.dumps({"arm": arm, "status": "already complete"}))
        return

    def guarded(function):
        def call(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except BudgetExceeded as exc:
                raise ACEStop(str(exc)) from None
        return call

    complete = guarded(lambda **kwargs: exp.completion(**kwargs))
    generate = guarded(lambda example, playbook: exp.generate(example, lambda _: playbook.render()))
    validate = guarded(lambda playbook: exp.evaluate(lambda _: playbook.render(), "val")["score"])

    @guarded
    def replay(example, playbook):
        # 走基础 Experiment.generate：同一求解器提示词，但不登记训练证据
        text = playbook.render()
        rollout = Experiment.generate(exp, dict(example), lambda _: text)
        return {"score": rollout["score"], "prediction": rollout["prediction"],
                "format_error": rollout["format_error"]}

    learner = RVACELearner(
        ACEConfig(model=exp.model, epochs=protocol["ace_epochs"], patience=protocol["patience"],
                  max_llm_calls=protocol["max_learning_calls"], max_playbook_bytes=exp.context_bytes,
                  capacity_policy=protocol["capacity_policy"]),
        complete, generate, validate, ws / "learning", rv_config=rv_config, replay=replay)
    if retry_failed:
        repaired = rename_failed_records(ws / "learning", amendment["id"])
        print(json.dumps({"arm": arm, "retry_failed": repaired}, indent=2), flush=True)
    started = time.monotonic()
    try:
        learned = learner.run(exp.train_dicts(), task_spec=TASK_SPEC, resume=resume)
    except ACEError as exc:
        atomic_json(ws / "interrupted.json", {"utc": now(), "error_class": type(exc).__name__,
                                              "message": str(exc), "ledger": client.ledger.summary()})
        if retry_failed and str(exc) == "Checkpoint playbook chain differs":
            raise SystemExit(
                f"{arm}: a repaired item committed a different playbook, so the records after it no "
                "longer follow. Re-run this arm with --fresh (README, 补充：个别题目失败后的修复).") from None
        raise
    except Exception as exc:
        atomic_json(ws / "interrupted.json", {"utc": now(), "error_class": type(exc).__name__,
                                              "ledger": client.ledger.summary()})
        raise
    good = learned.stop_reason in {"epoch_limit", "validation_patience"} and all(
        row.get("status") == "complete" and row.get("item_failures", 0) == 0 for row in learned.history)
    result = {"artifact": {"kind": "ace", "playbook": learned.playbook.to_dict()},
              "score": learned.score, "best_epoch": learned.best_epoch, "stop_reason": learned.stop_reason,
              "status": "complete" if good else "interrupted", "history": list(learned.history),
              "capacity_policy": protocol["capacity_policy"],
              "item_capacity_rejections": sum(r.get("item_capacity_rejections", 0) for r in learned.history),
              "rv_config": asdict(rv_config), "rv_summary": summarize_decisions(ws / "learning"),
              "code_version": version, "amendment": (amendment or {}).get("id"),
              "bullets": len(learned.playbook.bullets),
              "rendered_bytes": len(learned.playbook.render().encode("utf-8")),
              "llm_calls": learned.llm_calls, "generator_calls": learned.generator_calls,
              "learning_seconds": time.monotonic() - started, "ledger_snapshot": client.ledger.summary(),
              "final_test_completed": False}
    atomic_json(ws / "result.json", result)
    print(json.dumps({k: result[k] for k in ("status", "score", "best_epoch", "stop_reason", "bullets",
                                             "rendered_bytes", "rv_summary")}, indent=2))
    if not good:
        raise SystemExit(f"{arm} ended with status=interrupted ({learned.stop_reason}); do not freeze")


# ---------------------------------------------------------------- audit

def _item_records(learning: Path) -> list[tuple[str, dict[str, Any]]]:
    rows = []
    for epoch in sorted(learning.glob("epoch_*")):
        for item in sorted(epoch.glob("item_*")):
            if (item / "record.json").exists():
                rows.append((f"{epoch.name}/{item.name}", read_json(item / "record.json")))
    return rows


def cmd_audit(study: Path) -> None:
    """Show which arms the amendment could have touched, and why that is sound.

    The amended branches are entered only from exceptions that upstream ACE
    turns into ``status=failed``. An arm without such records therefore never
    reached them, so its decisions and artefact must be identical; the audit
    reports the evidence for that instead of asserting it. It also re-checks
    that every record chains to the previous playbook and that every decision
    committed exactly the playbook the record holds.
    """
    from rsi.ace import Playbook
    from rv_ace import UNAVAILABLE_REASONS
    plan = load_plan(study)
    amendment = load_amendment(study, plan)
    rows, problems = [], []
    for arm in RV_ARMS:
        ws, learning = study / "arms" / arm, study / "arms" / arm / "learning"
        if not (ws / "experiment.json").exists():
            rows.append({"arm": arm, "state": "not_started"})
            continue
        identity = read_json(ws / "experiment.json")
        result = read_json(ws / "result.json") if (ws / "result.json").exists() else None
        records = _item_records(learning) if learning.exists() else []
        failed = [name for name, record in records if record.get("status") in {"failed", "stopped"}]
        superseded = sorted(str(path.relative_to(learning))
                            for path in learning.glob("epoch_*/item_*/record.superseded_*.json"))
        expect, chain_ok = None, True
        decisions: dict[str, int] = {}
        unverified = []
        for name, record in records:
            if expect is not None and record.get("before_digest") != expect:
                chain_ok = False
                problems.append(f"{arm}/{name}: playbook chain broken before this record")
            committed = Playbook.from_dict(record["playbook"])
            expect = committed.digest
            path = learning / name / "rv_decision.json"
            if not path.exists():
                problems.append(f"{arm}/{name}: no rv_decision.json")
                continue
            decision = read_json(path)
            kind = decision.get("decision")
            decisions[kind] = decisions.get(kind, 0) + 1
            if decision.get("committed_digest") != committed.digest:
                problems.append(f"{arm}/{name}: committed playbook differs from the record")
            if record.get("status") in {"failed", "stopped"}:
                problems.append(f"{arm}/{name}: status={record['status']} (the item never completed)")
            if kind == "rejected_unverified":
                reason = decision.get("unverified_reason")
                if reason not in UNAVAILABLE_REASONS:
                    problems.append(f"{arm}/{name}: unverified without a recorded reason")
                unverified.append({"item": name, "reason": reason})
        versions = sorted({m["id"] for m in identity.get("amendments", [])})
        # 与预登记规则同路的证据：没有失败记录、没有被替换过的记录、没有采纳修订，
        # 也没有只有修订版才会产生的判定。
        same_path = not failed and not superseded and not versions and not decisions.get("rejected_unverified")
        rows.append({"arm": arm, "state": (result or {}).get("status"),
                     "items_with_records": len(records), "failed_records": len(failed),
                     "superseded_records": len(superseded), "amended_runs": versions,
                     "on_pre_registered_code": identity.get("rv_ace_sha256") == plan["rv_hashes"]["rv_ace.py"],
                     "playbook_chain_consistent": chain_ok, "decisions": decisions,
                     "unverified": unverified,
                     "same_rule_path_as_pre_registered": same_path})
    report = {"utc": now(), "plan_digest": digest(plan), "amendment": (amendment or {}).get("id"),
              "current_rv_ace_sha256": sha256_file(HERE / "rv_ace.py"), "arms": rows,
              "problems": problems, "pass": not problems}
    atomic_json(study / "audit.json", report)
    print(json.dumps(report, indent=2))
    if problems:
        raise SystemExit("Audit FAILED: see problems above")


# ---------------------------------------------------------------- status

def cmd_status(study: Path) -> None:
    from rv_ace import summarize_decisions
    plan = load_plan(study)
    arms = {}
    for arm in RV_ARMS:
        ws = study / "arms" / arm
        if not (ws / "experiment.json").exists():
            arms[arm] = {"state": "not_started"}
            continue
        result = read_json(ws / "result.json") if (ws / "result.json").exists() else None
        identity = read_json(ws / "experiment.json")
        summary = (result or {}).get("rv_summary") or (
            summarize_decisions(ws / "learning") if (ws / "learning").exists() else None)
        arms[arm] = {"state": result["status"] if result else "running_or_interrupted",
                     "code_version": [m["id"] for m in identity.get("amendments", [])] or "pre-registered",
                     "val_score": (result or {}).get("score"), "best_epoch": (result or {}).get("best_epoch"),
                     "bullets": (result or {}).get("bullets"),
                     "rendered_bytes": (result or {}).get("rendered_bytes"),
                     "admission_rate": (result or {}).get("rv_config", {}).get("admission_rate"),
                     "rv_summary": summary}
    gate = None
    if arms["rv_ace"].get("state") == "complete":
        rate = arms["rv_ace"]["rv_summary"]["acceptance_rate"]
        low, high = plan["acceptance_band"]
        gate = {"acceptance_rate": rate, "band": [low, high],
                "pass": rate is not None and low <= rate <= high}
    report = {"utc": now(), "arms": arms, "stage1_gate": gate, "selfcheck": selfcheck_summary(study),
              "test_barrier_written": (study / "all_frozen.json").exists()}
    atomic_json(study / "status.json", report)
    print(json.dumps(report, indent=2))


# ---------------------------------------------------------------- freeze & old arms

def cmd_register_old(study: Path, name: str, old_workspace: Path) -> None:
    from rsi.protocol import freeze_run, lock_run
    plan = load_plan(study)
    old_ws = old_workspace.resolve()
    result = read_json(old_ws / "result.json")
    if result.get("status") != "complete":
        raise SystemExit(f"{old_ws} is not a complete selection")
    artifact = result["artifact"]
    expected = plan["old_arms"][name]["artifact_digest"]
    if digest(artifact) != expected:
        raise SystemExit(f"{name}: artifact digest {digest(artifact)} != published {expected}")
    old_identity = read_json(old_ws / "experiment.json") if (old_ws / "experiment.json").exists() else None
    protocol = {**plan["formal_protocol"], "method": name}
    ws = study / "old" / name
    ws.mkdir(parents=True, exist_ok=True)
    identity = {"schema_version": 1, "kind": "rv-ace-finer-old-arm", "plan_digest": digest(plan),
                "name": name, "protocol": protocol, "old_workspace": str(old_ws),
                "old_identity_digest": digest(old_identity) if old_identity else None,
                "old_protocol_matches_formal": (old_identity or {}).get("protocol") == protocol,
                "old_result_digest": digest(result), "artifact_digest": expected}
    lock_run(ws, identity, resume=(ws / "experiment.json").exists())
    new_result = {"status": "complete", "artifact": artifact,
                  "origin": "frozen artefact of the original formal FiNER study",
                  "best_epoch": result.get("best_epoch"), "best_iteration": result.get("best_iteration"),
                  "validation_score": result.get("score")}
    if (ws / "result.json").exists():
        if read_json(ws / "result.json") != new_result:
            raise SystemExit("A different result is already registered for this old arm")
    else:
        atomic_json(ws / "result.json", new_result)
    freeze_run(ws)
    published = old_ws / "evaluation_test.json"
    if published.exists():
        rows = read_json(published).get("per_example_scores", [])
        atomic_json(ws / "published_evaluation_test.json", {
            "source": str(published), "sha256": sha256_file(published), "per_example_scores": rows})
    print(json.dumps({"name": name, "artifact_digest": expected,
                      "best_epoch": new_result["best_epoch"], "best_iteration": new_result["best_iteration"],
                      "old_protocol_matches_formal": identity["old_protocol_matches_formal"],
                      "published_per_item_scores": published.exists()}, indent=2))


def cmd_freeze(study: Path) -> None:
    from rsi.protocol import freeze_run
    plan = load_plan(study)
    frozen = {}
    for arm in RV_ARMS:
        ws = study / "arms" / arm
        if not (ws / "result.json").exists() or read_json(ws / "result.json").get("status") != "complete":
            raise SystemExit(f"Cannot freeze: {arm} is not complete")
        if read_json(ws / "experiment.json")["plan_digest"] != digest(plan):
            raise SystemExit(f"{arm} was not trained under this plan")
        frozen[arm] = digest(freeze_run(ws))
    target = study / "all_frozen.json"
    if target.exists():
        existing = read_json(target)
        if existing["frozen_digests"] != frozen or existing["plan_digest"] != digest(plan):
            raise SystemExit("An existing all-arm barrier differs; refusing to replace it")
    else:
        atomic_json(target, {"plan_digest": digest(plan), "frozen_digests": frozen,
                             "test_used_for_selection": False, "frozen_utc": now()})
    print(json.dumps(read_json(target), indent=2))


def require_barrier(study: Path, plan: dict[str, Any]) -> None:
    from rsi.protocol import verify_test_gate
    target = study / "all_frozen.json"
    if not target.exists():
        raise SystemExit("Test evaluation is blocked until `freeze` has written all_frozen.json")
    gate = read_json(target)
    if gate["plan_digest"] != digest(plan):
        raise SystemExit("all_frozen.json belongs to another plan")
    for arm, value in gate["frozen_digests"].items():
        ws = study / "arms" / arm
        verify_test_gate(ws)
        if digest(read_json(ws / "frozen.json")) != value:
            raise SystemExit(f"Frozen digest mismatch for {arm}")


def arm_workspace(study: Path, name: str) -> Path:
    if name in RV_ARMS:
        return study / "arms" / name
    if name in OLD_ARMS:
        return study / "old" / name
    raise SystemExit(f"Unknown arm {name!r}")


def split_examples(plan: dict[str, Any], split: str) -> list:
    from rsi.finer import FinerExample, load_examples
    if split == "test":
        examples = load_examples(DATA, "test", allow_test=True)
        if [e.id for e in examples] != plan["test_ids"]:
            raise SystemExit("Test membership differs from the pre-registration")
        return examples
    by_source = {source: {e.id: e for e in load_examples(DATA, source)} for source in ("train", "val")}
    examples = []
    for key in plan["test_ext_ids"]:
        source, identifier = key.split(":", 1)
        original = by_source[source][identifier]
        examples.append(FinerExample(key, original.query, original.label, "test", original.context))
    return examples


# ---------------------------------------------------------------- evaluate

def cmd_evaluate(study: Path, name: str, split: str, base_url: str | None) -> None:
    from rsi.client import BudgetExceeded
    from rsi.finer import evaluate as finer_evaluate
    from rsi.local_runner import LocalExperiment, make_local_client
    from rsi.protocol import verify_test_gate
    plan = load_plan(study)
    require_barrier(study, plan)
    ws = arm_workspace(study, name)
    verify_test_gate(ws)
    out = ws / f"evaluation_{split}.json"
    if out.exists():
        print(json.dumps({"arm": name, "split": split, "status": "already evaluated"}))
        return
    identity, result = read_json(ws / "experiment.json"), read_json(ws / "result.json")
    protocol = identity["protocol"]
    client = make_local_client(make_provider(study, ws, base_url, "eval_usage.sqlite3"), protocol)
    exp = LocalExperiment(protocol, client, ws)
    exp.phase = split
    render = render_artifact(result["artifact"], exp.context_bytes)
    rows = []
    examples = split_examples(plan, split)
    for index, example in enumerate(examples, 1):
        try:
            report = finer_evaluate([example], render, exp.completion, exp.model,
                                    split="test", allow_test=True, record_scores=True)
            row = dict(report["per_example_scores"][0])
        except BudgetExceeded:
            raise
        except Exception as exc:  # 逐题记录失败类别，按预登记规则计 0 分
            row = {"id": example.id, "score": 0.0, "format_error": False, "error": type(exc).__name__}
        rows.append(row)
        if index % 20 == 0 or index == len(examples):
            print(json.dumps({"arm": name, "split": split, "done": index, "total": len(examples)}), flush=True)
    failures = sum("error" in row for row in rows)
    summary = {"arm": name, "split": split, "count": len(rows),
               "score": sum(row["score"] for row in rows) / len(rows),
               "correct": sum(row["score"] == 1.0 for row in rows),
               "format_errors": sum(bool(row.get("format_error")) for row in rows),
               "failures": failures, "per_example_scores": rows,
               "identity_digest": digest(identity), "artifact_digest": digest(result["artifact"]),
               "base_url": base_url or read_json(study / "provider_template.json")["base_url"],
               "ledger_snapshot": client.ledger.summary(), "completed_utc": now()}
    atomic_json(out, summary)
    print(json.dumps({k: summary[k] for k in ("arm", "split", "count", "score", "failures")}, indent=2))


# ---------------------------------------------------------------- analyze

def _load_scores(study: Path, name: str, split: str):
    path = arm_workspace(study, name) / f"evaluation_{split}.json"
    if not path.exists():
        return None, None
    saved = read_json(path)
    result = read_json(arm_workspace(study, name) / "result.json")
    if saved["artifact_digest"] != digest(result["artifact"]):
        raise SystemExit(f"{path} does not match the frozen artefact")
    return {row["id"]: float(row["score"]) for row in saved["per_example_scores"]}, saved


def cmd_analyze(study: Path) -> None:
    from rv_stats import finer_interval
    plan = load_plan(study)
    require_barrier(study, plan)
    expected_ids = {"test": plan["test_ids"], "test_ext": plan["test_ext_ids"]}
    scores: dict[str, dict[str, dict[str, float]]] = {"test": {}, "test_ext": {}, "combined": {}}
    accuracy: dict[str, dict[str, Any]] = {}
    for name in (*RV_ARMS, *OLD_ARMS):
        for split in SPLITS:
            values, saved = _load_scores(study, name, split)
            if values is None:
                continue
            if list(values) != expected_ids[split]:
                raise SystemExit(f"{name}/{split}: evaluated items differ from the plan")
            scores[split][name] = values
            accuracy.setdefault(name, {})[split] = {"accuracy": saved["score"], "count": saved["count"],
                                                    "failures": saved["failures"]}
        if name in scores["test"] and name in scores["test_ext"]:
            merged = {f"test:{k}": v for k, v in scores["test"][name].items()}
            merged.update(scores["test_ext"][name])
            scores["combined"][name] = merged
            accuracy[name]["combined"] = {"accuracy": sum(merged.values()) / len(merged), "count": len(merged)}
    comparisons = []
    boot = plan["analysis"]["bootstrap"]
    for group in ("primary", "ablations", "context"):
        for reference, candidate in plan["analysis"][group]:
            for split in plan["analysis"]["splits"]:
                if reference in scores[split] and candidate in scores[split]:
                    interval = finer_interval(scores[split][reference], scores[split][candidate],
                                              repeats=boot["repeats"], seed=boot["seed"])
                    comparisons.append({"group": group, "reference": reference, "candidate": candidate,
                                        "split": split, **interval})
    agreement = {}
    for name in OLD_ARMS:
        published = arm_workspace(study, name) / "published_evaluation_test.json"
        if name in scores["test"]:
            row = {"published_accuracy": plan["old_arms"][name]["published_test_score"],
                   "reevaluated_accuracy": accuracy[name]["test"]["accuracy"]}
            if published.exists():
                old = {r["id"]: r.get("score") for r in read_json(published)["per_example_scores"]}
                shared = [k for k in scores["test"][name] if old.get(k) is not None]
                row.update(items_compared=len(shared),
                           items_identical=sum(float(old[k]) == scores["test"][name][k] for k in shared))
            agreement[name] = row
    training = {}
    for arm in RV_ARMS:
        path = study / "arms" / arm / "result.json"
        if path.exists():
            result = read_json(path)
            training[arm] = {key: result.get(key) for key in (
                "score", "best_epoch", "bullets", "rendered_bytes", "llm_calls", "generator_calls",
                "item_capacity_rejections", "learning_seconds", "rv_summary")}
            training[arm]["admission_rate"] = result["rv_config"].get("admission_rate")
    selfcheck = selfcheck_summary(study)
    analysis = {"utc": now(), "plan_digest": digest(plan), "accuracy": accuracy,
                "comparisons": comparisons, "old_arm_agreement": agreement, "training": training,
                "selfcheck": selfcheck}
    atomic_json(study / "analysis.json", analysis)
    (study / "analysis.md").write_text(_markdown(analysis), encoding="utf-8")
    print((study / "analysis.md").read_text(encoding="utf-8"))


def _pct(value) -> str:
    return "—" if value is None else f"{value * 100:.1f}"


def _markdown(analysis: dict[str, Any]) -> str:
    lines = ["# RV-ACE FiNER analysis", "", f"Generated: `{analysis['utc']}`  plan `{analysis['plan_digest'][:16]}`", "",
             "## Accuracy (%)", "", "| Arm | test (100) | test_ext | combined | eval failures |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for name, row in analysis["accuracy"].items():
        cells = [_pct(row[s]["accuracy"]) if s in row else "—" for s in ("test", "test_ext", "combined")]
        failures = sum(row.get(s, {}).get("failures", 0) for s in SPLITS)
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {failures} |")
    lines += ["", "## Paired differences (candidate − reference, pp, 95% bootstrap CI)", "",
              "| Group | Reference | Candidate | Split | Δ | 95% CI | +/− items |",
              "| --- | --- | --- | --- | ---: | --- | --- |"]
    for row in analysis["comparisons"]:
        lines.append(f"| {row['group']} | {row['reference']} | {row['candidate']} | {row['split']} | "
                     f"{row['delta_pp']:+.1f} | [{row['ci_low_pp']:+.1f}, {row['ci_high_pp']:+.1f}] | "
                     f"+{row['improved']}/−{row['regressed']} |")
    lines += ["", "## Training-side summary (RV arms)", "",
              "| Arm | val | epoch | bullets | bytes | gated | accepted | rate | retries | unverified | replay calls |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, row in analysis["training"].items():
        summary = row.get("rv_summary") or {}
        unverified = sum((summary.get("unverified") or {}).values())
        lines.append(f"| {arm} | {_pct(row['score'])} | {row['best_epoch']} | "
                     f"{row['bullets']} | {row['rendered_bytes']} | {summary.get('gated_proposals')} | "
                     f"{summary.get('decisions', {}).get('accepted')} | {_pct(summary.get('acceptance_rate'))} | "
                     f"{summary.get('retries_used')} | {unverified} | {summary.get('replay_calls')} |")
    if analysis["old_arm_agreement"]:
        lines += ["", "## Re-evaluated old arms vs published test scores", "",
                  "| Arm | published | re-evaluated | identical items |", "| --- | ---: | ---: | --- |"]
        for name, row in analysis["old_arm_agreement"].items():
            same = (f"{row['items_identical']}/{row['items_compared']}" if "items_compared" in row else "—")
            lines.append(f"| {name} | {row['published_accuracy'] * 100:.1f} | "
                         f"{row['reevaluated_accuracy'] * 100:.1f} | {same} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("init")
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--provider-template", type=Path, required=True)
    p.add_argument("--max-requests", type=int)
    p = sub.add_parser("selfcheck")
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--base-url")
    p.add_argument("--items", type=int, default=5)
    p.add_argument("--tag", default="gpu0", help="label of the server, e.g. gpu0 or gpu1")
    p = sub.add_parser("learn")
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--arm", choices=RV_ARMS, required=True)
    p.add_argument("--base-url")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--retry-failed", action="store_true",
                   help="re-execute only the records that failed, under a recorded amendment")
    p.add_argument("--fresh", action="store_true",
                   help="move the arm aside and retrain it from scratch")
    p = sub.add_parser("amend")
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--reason", default=DEFAULT_AMENDMENT_REASON)
    p = sub.add_parser("audit")
    p.add_argument("--study", type=Path, required=True)
    p = sub.add_parser("status")
    p.add_argument("--study", type=Path, required=True)
    p = sub.add_parser("register-old")
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--name", choices=OLD_ARMS, required=True)
    p.add_argument("--workspace", type=Path, required=True,
                   help="original formal study arm directory containing result.json")
    p = sub.add_parser("freeze")
    p.add_argument("--study", type=Path, required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--arm", choices=(*RV_ARMS, *OLD_ARMS), required=True)
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--base-url")
    p = sub.add_parser("analyze")
    p.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    study = args.study.resolve()
    if args.command == "init":
        cmd_init(study, args.provider_template, args.max_requests)
    elif args.command == "selfcheck":
        cmd_selfcheck(study, args.base_url, args.items, args.tag)
    elif args.command == "learn":
        cmd_learn(study, args.arm, args.base_url, args.resume,
                  retry_failed=args.retry_failed, fresh=args.fresh)
    elif args.command == "amend":
        cmd_amend(study, args.reason)
    elif args.command == "audit":
        cmd_audit(study)
    elif args.command == "status":
        cmd_status(study)
    elif args.command == "register-old":
        cmd_register_old(study, args.name, args.workspace)
    elif args.command == "freeze":
        cmd_freeze(study)
    elif args.command == "evaluate":
        cmd_evaluate(study, args.arm, args.split, args.base_url)
    else:
        cmd_analyze(study)


if __name__ == "__main__":
    main()
