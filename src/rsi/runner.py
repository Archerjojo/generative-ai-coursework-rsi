"""Shared experimental runner; learners see train traces and validation scalars."""
from __future__ import annotations

from dataclasses import asdict, replace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable
import hashlib
import threading

from .client import BudgetExceeded, ChatClient, ClientConfig, Ledger, UsageLedger
from .io import atomic_json, digest, read_json
from .protocol import lock_run, verify_test_gate
from .clock import epoch_time, monotonic

ROOT = Path(__file__).resolve().parents[2]


def implementation_hashes() -> dict[str, str]:
    paths = list((ROOT / "src" / "rsi").glob("*.py"))
    paths.extend((ROOT / "src" / "rsi" / "prompts").rglob("*.txt"))
    paths.extend((ROOT / "src" / "rsi" / "prompts").rglob("sources.json"))
    paths.extend((ROOT / "vendor" / "ace-appworld" / "experiments" / "prompts").glob("*.txt"))
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def make_client(provider_path: Path, protocol: dict[str, Any]) -> ChatClient:
    raw = read_json(provider_path)
    if not raw.get("allow_unpriced_calls",False) and any(raw.get(key) is None for key in ("input_price_per_million", "output_price_per_million")):
        raise ValueError("Relay prices are unknown. One probe succeeded; batch experiments remain blocked by the CNY10 limit")
    config = ClientConfig(**raw)
    config = replace(config, cache_namespace=f"{protocol['dataset']}:replicate-{protocol['seed']}")
    # All datasets/methods share one ledger. No per-run budget reset.
    ledger = UsageLedger(ROOT / "runs" / "relay_usage.sqlite3", config.max_requests, config.currency) if config.allow_unpriced_calls else Ledger(ROOT / "runs" / "budget.sqlite3", config.budget, config.max_requests, config.currency)
    return ChatClient(config, ledger)


class Experiment:
    def __init__(self, protocol: dict[str, Any], client: ChatClient, workspace: Path):
        self.protocol, self.client, self.workspace = protocol, client, workspace
        self.model = client.config.model
        self.dataset = protocol["dataset"]
        self.context_bytes = protocol["context_bytes"]
        self.started = monotonic()
        self._events_lock = threading.Lock()
        self.phase = "learning_and_validation"
        if self.dataset == "finer":
            from .finer import load_examples
            if protocol.get("sample_order", "source") == "seeded_shuffle":
                import random
                self.train = load_examples(ROOT / "data" / "finer", "train")
                self.val = load_examples(ROOT / "data" / "finer", "val")
                random.Random(protocol["seed"]).shuffle(self.train)
                random.Random(protocol["seed"] + 1).shuffle(self.val)
                self.train = self.train[:protocol.get("train_limit")]
                self.val = self.val[:protocol.get("val_limit")]
            elif protocol.get("sample_order", "source") == "source":
                self.train = load_examples(ROOT / "data" / "finer", "train", protocol.get("train_limit"))
                self.val = load_examples(ROOT / "data" / "finer", "val", protocol.get("val_limit"))
            else:
                raise ValueError("Unsupported FiNER sample order")
            self.source = read_json(ROOT / "data" / "finer" / "manifest.json")
        elif self.dataset == "appworld":
            from .appworld_env import DEFAULT_ROOT, list_task_ids, select_scenarios
            self.train = [{"id": v, "split": "train"} for v in select_scenarios(list_task_ids(DEFAULT_ROOT, "train"), protocol["train_scenarios"], protocol["seed"])]
            self.val = [{"id": v, "split": "val"} for v in select_scenarios(list_task_ids(DEFAULT_ROOT, "dev"), protocol["val_scenarios"], protocol["seed"])]
            self.source = read_json(DEFAULT_ROOT / "DATA_SOURCE.json")
        else:
            raise ValueError("Unsupported dataset")

    def completion(self, *, model: str, messages: list[dict[str, str]]) -> str:
        if monotonic() - self.started > self.protocol.get("max_run_seconds", 3600):
            raise BudgetExceeded("Run wall-clock limit reached")
        purpose = f"{self.dataset}:{self.protocol['method']}:{self.workspace.name}:{self.phase}" if hasattr(self, "workspace") else f"{self.dataset}:{self.protocol['method']}"
        call_started = monotonic()
        answer = self.client.complete(model, messages, purpose=purpose)
        if hasattr(self, "workspace"):
            metadata = getattr(self.client, "last_metadata", {})
            event = {"epoch_time": epoch_time(), "purpose": purpose,
                     "phase": self.phase, "elapsed_seconds": monotonic() - call_started,
                     "cache_hit": metadata.get("cache_hit", False), "usage": metadata.get("usage", {}),
                     "seconds": metadata.get("seconds"), "actual_model": metadata.get("actual_model"),
                     "request_digest": digest({"model": model, "messages": messages})}
            with self._events_lock:
                path = self.workspace / "completion_events.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
                from .io import canonical
                with path.open("a") as stream:
                    stream.write(canonical(event) + "\n")
        return answer

    def _save_metrics(self, render: Callable[[str], str], split: str, summary: dict[str, Any], examples=None) -> dict[str, Any]:
        if hasattr(self, "workspace"):
            if examples is None:
                examples = self.train if split == "train" else self.val
            # Query-specific contexts are hashed without exposing any labels.
            if self.dataset == "finer":
                context_id = digest([render(item.query) for item in examples])
            else:
                context_id = digest(summary.get("context_digests", []))
            public = {key: value for key, value in summary.items() if key != "rollouts"}
            atomic_json(self.workspace / "metrics" / split / (context_id + ".json"), public)
        return summary

    def _appworld_rollout(self, example: dict[str, Any], render: Callable[[str], str], split: str) -> dict[str, Any]:
        from .appworld_env import AppWorldEnv, DEFAULT_ROOT
        official_split = "dev" if split == "val" else split
        with AppWorldEnv(DEFAULT_ROOT, "rsi-" + digest(str(self.workspace))[:12], official_split,
                         max_steps=self.protocol["max_steps"], seed=self.protocol["environment_seed"],
                         timeout_seconds=self.protocol["environment_timeout_seconds"],
                         prompt_variant=self.protocol["prompt_variant"]) as env:
            view = env.reset(example["id"])
            query = view["instruction"]
            context = render(query)
            episode = self.workspace / "episodes" / split / (digest({"id": example["id"], "context": context, "protocol": self.protocol}) + ".json")
            if episode.exists():
                return read_json(episode)
            if context:
                env.reset(example["id"], context)
            initial_messages = [dict(message) for message in env.messages]
            trace = []
            while not env.done:
                answer = self.completion(model=self.model, messages=env.trimmed_messages)
                trace.append(env.step(answer))
            result = env.score(include_feedback=split == "train")
            result["context_digest"] = digest(context)
            result["steps"] = env.steps
            if split == "train":
                result.update({"id": example["id"], "query": query, "score": float(result["success"]), "trajectory": trace})
                if self.protocol.get("training_feedback_protocol") == "upstream-conversation-v1":
                    result["solver_initial_messages"] = initial_messages
                if self.protocol["with_training_ground_truth"]:
                    result["reference_solution"] = env.training_reference()
            atomic_json(episode, result)
            return result

    def generate(self, example: dict[str, Any], render: Callable[[str], str]) -> dict[str, Any]:
        if example.get("split", "train") != "train":
            raise PermissionError("Only training examples can generate learning feedback")
        if self.dataset == "finer":
            from .finer import FinerExample, generate_rollout
            return generate_rollout(FinerExample(**example), render, self.completion, self.model)
        from .training_view import compact_training_rollout
        return compact_training_rollout(self._appworld_rollout(example, render, "train"),
                                        max_bytes=self.protocol.get("training_view_bytes", 65_536))

    def evaluate(self, render: Callable[[str], str], split: str, *, allow_test: bool = False) -> dict[str, Any]:
        if split not in {"train", "val", "test", "test_normal", "test_challenge"}:
            raise ValueError("Unsupported evaluation split")
        if split.startswith("test"):
            if not allow_test:
                raise PermissionError("Final evaluation requires a frozen formal experiment")
            verify_test_gate(self.workspace)
        examples = self.train if split == "train" else self.val
        if self.dataset == "finer":
            from .finer import evaluate, load_examples
            if split not in {"train", "val", "test"}:
                raise ValueError("FiNER has train, val and test splits")
            if split == "test":
                examples = load_examples(ROOT / "data" / "finer", "test", allow_test=True)
            workers = self.protocol.get("eval_workers",1)
            if not 1 <= workers <= 4:
                raise ValueError("At most four FiNER evaluation workers")
            if workers == 1:
                return self._save_metrics(render, split, evaluate(examples, render, self.completion, self.model, split=split, allow_test=allow_test, record_scores=True), examples)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                reports = list(pool.map(lambda example: evaluate([example],render,self.completion,self.model,split=split,allow_test=allow_test,record_scores=True), examples))
            total = sum(row["count"] for row in reports)
            summary = {"split":split,"count":total,"correct":sum(row["correct"] for row in reports),
                       "score_sum":sum(row["score_sum"] for row in reports),"format_errors":sum(row["format_errors"] for row in reports)}
            summary["score"] = summary["score_sum"]/total if total else 0
            summary["per_example_scores"] = [item for report in reports for item in report["per_example_scores"]]
            if split == "train": summary["rollouts"] = [rollout for row in reports for rollout in row["rollouts"]]
            return self._save_metrics(render, split, summary, examples)
        from .appworld_env import DEFAULT_ROOT, list_task_ids, aggregate_scores
        if split == "test":
            raise ValueError("Choose AppWorld test_normal or test_challenge explicitly")
        if split.startswith("test"):
            task_ids = list_task_ids(DEFAULT_ROOT, split)
            count = self.protocol.get("test_scenarios_per_split")
            if count is not None:
                from .appworld_env import select_scenarios
                task_ids = select_scenarios(task_ids, count, self.protocol["test_seed"])
                locked = read_json(self.workspace / "experiment.json").get("test_ids", {}).get(split)
                if locked != task_ids:
                    raise ValueError("AppWorld test IDs differ from the predeclared manifest")
            examples = [{"id": v, "split": split} for v in task_ids]
        trackers, rollouts, per_task_scores, context_digests = {}, [], [], []
        for example in examples:
            result = self._appworld_rollout(example, render, split)
            trackers[example["id"]] = result["tracker"]
            per_task_scores.append({"id": example["id"], "score": float(result["success"]), "steps": result["steps"]})
            context_digests.append(result["context_digest"])
            if split == "train":
                from .training_view import compact_training_rollout
                rollouts.append(compact_training_rollout(result,
                                max_bytes=self.protocol.get("training_view_bytes", 65_536)))
        aggregate = aggregate_scores(trackers)
        # The official key is task_goal_completion, in percent.
        primary = aggregate["task_goal_completion"] / 100
        output = {"split": split, "count": len(examples), "score": primary, "metrics": aggregate,
                  "per_example_scores": per_task_scores, "context_digests": context_digests,
                  "evaluation_scope": "predeclared_scenario_subset" if split.startswith("test") and self.protocol.get("test_scenarios_per_split") is not None else "selected_training_or_validation"}
        if split == "train":
            output["rollouts"] = rollouts
        return self._save_metrics(render, split, output)

    def train_dicts(self) -> list[dict[str, Any]]:
        return [asdict(v) if self.dataset == "finer" else v for v in self.train]


def run_experiment(protocol: dict[str, Any], provider_path: Path, workspace: Path, *, resume: bool = False) -> dict[str, Any]:
    client = make_client(provider_path, protocol)
    experiment = Experiment(protocol, client, workspace)
    # Provenance includes provider settings/prices, not the contents of any key.
    provider = asdict(client.config)
    identity = {"schema_version": 1, "implementation": "controlled-reimplementation-v2",
                "protocol": protocol, "provider": provider, "source": experiment.source,
                "implementation_hashes": implementation_hashes(),
                "train_ids": [v["id"] for v in experiment.train_dicts()],
                "val_ids": [v.id if experiment.dataset == "finer" else v["id"] for v in experiment.val]}
    if experiment.dataset == "appworld" and protocol.get("test_scenarios_per_split") is not None:
        from .appworld_env import DEFAULT_ROOT, list_task_ids, select_scenarios
        identity["test_ids"] = {split: select_scenarios(list_task_ids(DEFAULT_ROOT, split),
                                  protocol["test_scenarios_per_split"], protocol["test_seed"])
                                for split in ("test_normal", "test_challenge")}
    lock_run(workspace, identity, resume=resume)
    if (workspace / "result.json").exists():
        previous = read_json(workspace / "result.json")
        if previous.get("status") == "complete":
            return previous
    method = protocol["method"]
    started = monotonic()
    try:
        if method == "baseline":
            score = experiment.evaluate(lambda _: "", "val")["score"]
            result = {"artifact": {"kind": "empty"}, "score": score, "status": "complete", "stop_reason": "baseline_evaluated"}
        elif method in {"ace", "ace_no_reflection", "ace_rewrite"}:
            from .ace import ACEConfig, ACELearner, ACEStop
            def complete(**kwargs):
                try: return experiment.completion(**kwargs)
                except BudgetExceeded as exc: raise ACEStop(str(exc)) from None
            def generate(example, playbook):
                try: return experiment.generate(example, lambda _: playbook.render())
                except BudgetExceeded as exc: raise ACEStop(str(exc)) from None
            def validate(playbook):
                try: return experiment.evaluate(lambda _: playbook.render(), "val")["score"]
                except BudgetExceeded as exc: raise ACEStop(str(exc)) from None
            learned = ACELearner(ACEConfig(model=experiment.model, epochs=protocol["ace_epochs"],
                patience=protocol["patience"], max_llm_calls=protocol["max_learning_calls"],
                max_playbook_bytes=experiment.context_bytes,
                without_reflection=method == "ace_no_reflection", whole_rewrite=method == "ace_rewrite"),
                complete, generate, validate, workspace / "learning").run(experiment.train_dicts(),
                task_spec=f"{experiment.dataset}: offline context learning. Only training feedback is available.", resume=resume)
            good = learned.stop_reason in {"epoch_limit", "validation_patience"}
            if any(row.get("status") != "complete" or row.get("item_failures", 0) > 0 for row in learned.history):
                good = False
            result = {"artifact": {"kind": "ace", "playbook": learned.playbook.to_dict()},
                "score": learned.score, "best_epoch": learned.best_epoch, "stop_reason": learned.stop_reason,
                "status": "complete" if good else "interrupted", "history": list(learned.history)}
        elif method in {"mce", "mce_fixed_skill"}:
            from .mce import MCEConfig, MCELearner, MCEStop, EvaluationResult
            def complete(**kwargs):
                try: return experiment.completion(**kwargs)
                except BudgetExceeded as exc: raise MCEStop(str(exc)) from None
            def evaluate(context, split):
                try:
                    metrics = experiment.evaluate(lambda query: context.render(query, max_bytes=experiment.context_bytes), split)
                except BudgetExceeded as exc: raise MCEStop(str(exc)) from None
                return EvaluationResult(metrics["score"], metrics.get("rollouts", ()))
            learned = MCELearner(MCEConfig(meta_model=experiment.model, base_model=experiment.model,
                iterations=protocol["mce_iterations"], patience=protocol["patience"],
                max_llm_calls=protocol["max_learning_calls"], max_artifact_bytes=experiment.context_bytes,
                evolve_skills=method != "mce_fixed_skill"), complete, evaluate, workspace / "learning").run(
                f"{experiment.dataset}: improve the learning procedure using only training feedback and aggregate validation scores.", resume=resume)
            good = learned.stop_reason in {"iteration_limit", "validation_patience"}
            if any(row.get("status") in {"failed", "stopped"} for row in learned.history):
                good = False
            result = {"artifact": {"kind": "mce", "files": dict(learned.context.files), "skill": learned.skill},
                "score": learned.score, "best_iteration": learned.best_iteration, "stop_reason": learned.stop_reason,
                "status": "complete" if good else "interrupted", "history": list(learned.history)}
        else:
            raise ValueError("Unsupported method")
    except Exception as exc:
        # Preserve an actionable error class without persisting provider bodies.
        atomic_json(workspace / "interrupted.json", {"error_class": type(exc).__name__, "elapsed_seconds": monotonic()-started,
                    "ledger": client.ledger.summary()})
        raise
    result.update({"learning_seconds": monotonic()-started, "ledger_snapshot": client.ledger.summary(),
                   "final_test_completed": False, "original_model_reproduction": False})
    atomic_json(workspace / "result.json", result)
    return result


def evaluate_saved(workspace: Path, split: str) -> dict[str, Any]:
    identity = read_json(workspace / "experiment.json")
    result = read_json(workspace / "result.json")
    if split.startswith("test"):
        verify_test_gate(workspace)
    if implementation_hashes() != identity["implementation_hashes"]:
        raise ValueError("Implementation changed since learning; use the locked implementation for evaluation")
    saved_path = workspace / ("evaluation_" + split + ".json")
    if saved_path.exists():
        saved = read_json(saved_path)
        if saved.get("identity_digest") != digest(identity) or saved.get("artifact_digest") != digest(result["artifact"]):
            raise ValueError("Saved evaluation does not match the locked identity/artifact")
        return saved
    cfg = ClientConfig(**identity["provider"])
    ledger = UsageLedger(ROOT / "runs" / "relay_usage.sqlite3", cfg.max_requests, cfg.currency) if cfg.allow_unpriced_calls else Ledger(ROOT / "runs" / "budget.sqlite3", cfg.budget, cfg.max_requests, cfg.currency)
    client = ChatClient(cfg, ledger)
    experiment = Experiment(identity["protocol"], client, workspace)
    experiment.phase = split
    if experiment.source != identity["source"]:
        raise ValueError("Data provenance changed since learning")
    artifact = result["artifact"]
    if artifact["kind"] == "empty": render = lambda _: ""
    elif artifact["kind"] == "ace":
        from .ace import Playbook
        playbook = Playbook.from_dict(artifact["playbook"])
        render = lambda _: playbook.render()
    else:
        from .mce import ContextArtifact
        context = ContextArtifact(artifact["files"])
        render = lambda query: context.render(query, max_bytes=experiment.context_bytes)
    summary = experiment.evaluate(render, split, allow_test=split.startswith("test"))
    # Train traces remain in the learning workspace, not the public summary.
    summary.pop("rollouts", None)
    summary["identity_digest"] = digest(identity)
    summary["artifact_digest"] = digest(result["artifact"])
    summary["ledger_snapshot"] = client.ledger.summary()
    atomic_json(saved_path, summary)
    return summary
