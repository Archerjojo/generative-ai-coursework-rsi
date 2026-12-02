"""RV-ACE: replay-verified incremental context evolution.

An ACE transaction P -> P' (Reflector + Curator output for one training item)
is committed only if deterministic replays on TRAINING items confirm it:

1. anti-memorization filter (no model call): changed bullets may not copy an
   n-word span of the source query, nor (optionally) its instance numbers;
2. source replay: the item that produced the update must improve
   (s' > s when s < 1; s' == 1 when s == 1);
3. regression replay: up to k previously solved training items must not get
   worse ("exact": compared under P and P'; "after_only": compared with the most
   recent observation, used where a replay is a whole multi-step episode).

A failed check may trigger at most one Curator retry that receives the
verification result. A rejected transaction is rolled back atomically,
including feedback counters, exactly like ACE's capacity rejection.

A transaction that cannot be verified is not committed either. If a replay
returns no usable measurement (the solver looped until the output cap, or the
answer parser rejected the response), or the Curator exhausts its bounded
attempts with an invalid proposal, the item is recorded as
``rejected_unverified`` and the playbook is rolled back. Upstream ACE treats
both as a failed item, which blocks freezing an otherwise finished arm;
treating them as "no update" keeps the single rule that only verified updates
are ever committed. The unusable replay is cached, so a resumed run takes the
same decision without repeating the call.

The control arm ``admission="random"`` skips filter and replays and commits each
content-changing transaction with a fixed probability (the acceptance rate that
the replay arm actually reached), separating "better updates" from "fewer
updates".

Validation still exposes only one scalar per epoch, and no test data is read.
The learners subclass the frozen classes in ``src/rsi`` without modifying them,
so ``rsi.runner.implementation_hashes()`` of the registered study is unchanged.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random
import re
from typing import Any, Callable, Mapping, Sequence
import unicodedata

from rsi.ace import (_CURATOR, ACEConfig, ACEError, ACELearner, ACEStop, Bullet, Playbook,
                     _digest, _json, _load, _save)
from rsi.ace_appworld import AppWorldAddOnlyLearner
from rsi.client import ProviderError

FORMAT_VERSION = 2
EPS = 1e-9
RETRY_STAGE = "rv_curator"
# 门控对 Curator 提案作出的最终判定
GATED_DECISIONS = ("accepted", "rejected_verification", "rejected_unverified", "rejected_random")
OTHER_DECISIONS = ("no_content_change", "rejected_capacity")
REJECTION_KINDS = ("rejected_verification", "rejected_unverified", "rejected_random")
# 没有可用测量的两种情形：回放不可用，或 Curator 在限定次数内没写出合法提案
UNAVAILABLE_REASONS = ("replay_unavailable", "curator_output_invalid")

Replay = Callable[[Mapping[str, Any], Playbook], Mapping[str, Any]]


class ReplayUnavailable(RuntimeError):
    """A replay produced no usable measurement, so no candidate can be verified."""

    def __init__(self, error_class: str) -> None:
        super().__init__("Replay response is not usable")
        self.error_class = error_class


@dataclass(frozen=True)
class RVConfig:
    """All gate parameters; fixed before any formal run (see README)."""

    regression_k: int = 8
    regression_mode: str = "exact"
    verify_retries: int = 1
    admission: str = "replay"
    admission_rate: float | None = None
    anti_memorization_ngram: int = 8
    number_filter: bool = True
    max_replay_calls: int = 5_000
    seed: int = 20261201

    def __post_init__(self) -> None:
        if type(self.regression_k) is not int or self.regression_k < 0:
            raise ACEError("regression_k must be a nonnegative integer")
        if self.regression_mode not in {"exact", "after_only"}:
            raise ACEError("regression_mode must be exact or after_only")
        if self.verify_retries not in {0, 1}:
            raise ACEError("At most one verification retry is allowed")
        if self.admission not in {"replay", "random"}:
            raise ACEError("admission must be replay or random")
        if self.admission == "random":
            rate = self.admission_rate
            if (isinstance(rate, bool) or not isinstance(rate, (int, float))
                    or not math.isfinite(rate) or not 0 <= rate <= 1):
                raise ACEError("Random admission needs a rate in [0, 1]")
        elif self.admission_rate is not None:
            raise ACEError("admission_rate is only meaningful for random admission")
        if type(self.anti_memorization_ngram) is not int or (
                self.anti_memorization_ngram != 0 and self.anti_memorization_ngram < 3):
            raise ACEError("anti_memorization_ngram must be 0 (off) or at least 3")
        if type(self.number_filter) is not bool:
            raise ACEError("number_filter must be a boolean")
        if type(self.max_replay_calls) is not int or self.max_replay_calls < 1:
            raise ACEError("max_replay_calls must be positive")
        if type(self.seed) is not int:
            raise ACEError("seed must be an integer")


# ---------------------------------------------------------------- text checks

def _words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"[^\W_]+", normalized)


_NUMBER = re.compile(r"(?<![\d.,])\d+(?:[.,]\d+)*")


def instance_numbers(text: str) -> set[str]:
    """Numeric tokens specific enough to identify an instance.

    Thousands separators are dropped. A token counts if it has a decimal point
    or at least three digits, so step counts like "1" or "10" (as in 10-K) do
    not trigger the filter while values such as "150.0", "2.5" or "2019" do.
    """
    found = set()
    for token in _NUMBER.findall(unicodedata.normalize("NFKC", text)):
        value = token.replace(",", "")
        if "." in value or sum(ch.isdigit() for ch in value) >= 3:
            found.add(value)
    return found


def changed_bullets(before: Playbook, after: Playbook) -> list[Bullet]:
    """Bullets of ``after`` that are new or whose section/content changed."""
    old = {bullet.id: (bullet.section, bullet.content) for bullet in before.bullets}
    return [bullet for bullet in after.bullets if old.get(bullet.id) != (bullet.section, bullet.content)]


def content_changed(before: Playbook, after: Playbook) -> bool:
    """True when knowledge changed; counter-only changes are ACE bookkeeping."""
    def key(playbook):
        return [(bullet.id, bullet.section, bullet.content) for bullet in playbook.bullets]
    return key(before) != key(after)


def memorization_violations(bullets: Sequence[Bullet], query: str, *, ngram: int,
                            numbers: bool) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []
    query_words = _words(query)
    grams = ({tuple(query_words[i:i + ngram]) for i in range(len(query_words) - ngram + 1)}
             if ngram else set())
    query_numbers = instance_numbers(query) if numbers else set()
    for bullet in bullets:
        words = _words(bullet.content)
        if grams:
            hit = next((words[i:i + ngram] for i in range(len(words) - ngram + 1)
                        if tuple(words[i:i + ngram]) in grams), None)
            if hit is not None:
                violations.append({"bullet_id": bullet.id, "kind": "ngram", "value": " ".join(hit)})
        if query_numbers:
            for value in sorted(instance_numbers(bullet.content) & query_numbers):
                violations.append({"bullet_id": bullet.id, "kind": "number", "value": value})
    return violations


def verification_feedback(check: Mapping[str, Any], source_key: str) -> dict[str, Any]:
    """Train-only summary handed to the single Curator retry."""
    explanations = {
        "memorization_filter": ("The candidate copied wording or instance-specific numbers from this "
                                "training query into the playbook. Rules must generalize: restate the "
                                "lesson without this instance's wording or values."),
        "source_not_improved": ("Replaying this training item with the candidate playbook did not "
                                "improve the solver's score on it."),
        "regression": ("The candidate playbook made previously solved training items worse."),
    }
    reason = check["reason"]
    feedback: dict[str, Any] = {
        "candidate_committed": False,
        "reason": reason,
        "explanation": explanations[reason],
        "source_score_before": check["observations_before"][source_key],
    }
    if "source_score_after" in check:
        feedback["source_score_after"] = check["source_score_after"]
        prediction = check.get("source_detail_after", {}).get("prediction")
        if isinstance(prediction, str):
            feedback["source_prediction_after"] = prediction[:400]
    if check.get("memorization_violations"):
        feedback["violating_bullet_ids"] = sorted({v["bullet_id"] for v in check["memorization_violations"]})
    if "regression_ids" in check:
        feedback["regression_items_checked"] = len(check["regression_ids"])
        feedback["regression_items_worse"] = len(check.get("regressed_ids", []))
    feedback["instruction"] = (
        "The previous candidate was rejected and NOT applied. Start again from the supplied playbook "
        "and return a revised operations list that would help the solver answer this training item "
        "correctly without degrading other training items. Use only general, reusable rules. "
        "An empty operations list is allowed if no general rule can achieve this.")
    return feedback


# ---------------------------------------------------------------- the gate

class ReplayGateMixin:
    """Wraps ``_update`` of an ACE learner with the replay-verification gate."""

    rv_config: RVConfig

    def _rv_setup(self, rv_config: RVConfig, replay: Replay) -> None:
        if not isinstance(rv_config, RVConfig) or not callable(replay):
            raise ACEError("RV-ACE needs an RVConfig and a replay(example, playbook) function")
        self.rv_config, self.replay = rv_config, replay
        self._rv_calls: int | None = None
        self._rv_examples: dict[str, Mapping[str, Any]] = {}
        self._rv_order: dict[str, int] = {}
        self._rv_current: tuple[Path, dict[str, Any], Mapping[str, Any]] | None = None

    def _rv_provenance(self) -> str:
        return " RV-ACE replay gate " + _json(asdict(self.rv_config))

    @staticmethod
    def _rv_key(example: Mapping[str, Any]) -> str:
        value = example.get("id")
        return str(value) if value is not None else _digest(dict(example))[:16]

    def run(self, train_examples, task_spec, resume=False):
        examples = list(train_examples)
        keys = [self._rv_key(example) for example in examples if isinstance(example, Mapping)]
        if len(set(keys)) != len(keys):
            raise ACEError("Replay verification needs unique training example IDs")
        self._rv_examples = {key: example for key, example in zip(keys, examples)}
        self._rv_order = {key: index for index, key in enumerate(keys)}
        # 不在这里写任何文件：ADD-only 学习器要求工作区在 run() 开始时为空
        return super().run(examples, task_spec, resume=resume)

    def _rollout(self, directory, example, playbook):
        rollout = super()._rollout(directory, example, playbook)
        self._rv_current = (Path(directory), dict(example), rollout)
        return rollout

    # -- replays ---------------------------------------------------------
    def _rv_replay(self, example: Mapping[str, Any], playbook: Playbook) -> dict[str, Any]:
        key = self._rv_key(example)
        example_digest = _digest(dict(example))
        path = self.workspace / "rv_replay" / f"{_digest(key)[:16]}_{playbook.digest}.json"
        if path.exists():
            cache = _load(path)
            if cache["example_digest"] != example_digest or cache["playbook_digest"] != playbook.digest:
                raise ACEError("Cached replay input differs; use a new run workspace")
            if cache.get("unusable"):
                # 同一个确定性请求重发一次只会得到同样的不可用响应，所以缓存它
                raise ReplayUnavailable(cache["unusable"]["error_class"])
            return cache["result"]
        counter = self.workspace / "rv_calls.json"
        if self._rv_calls is None:
            self._rv_calls = _load(counter)["replay_calls"] if counter.exists() else 0
        if self._rv_calls >= self.rv_config.max_replay_calls:
            raise ACEStop("Replay call budget reached")
        self._rv_calls += 1
        _save(counter, {"replay_calls": self._rv_calls})
        try:
            result = self.replay(example, playbook)
        except ProviderError as exc:
            # 求解器没能给出可用回复（写满输出上限、解析失败、传输失败）：没有测量值
            _save(path, {"format_version": FORMAT_VERSION, "example_key": key,
                         "example_digest": example_digest, "playbook_digest": playbook.digest,
                         "unusable": {"error_class": type(exc).__name__}})
            raise ReplayUnavailable(type(exc).__name__) from None
        if not isinstance(result, Mapping):
            raise ACEError("Replay must return a mapping")
        score = result.get("score")
        if (isinstance(score, bool) or not isinstance(score, (int, float))
                or not math.isfinite(score) or not 0 <= score <= 1):
            raise ACEError("Replay must return a finite score in [0, 1]")
        result = {**dict(result), "score": float(score)}
        _save(path, {"format_version": FORMAT_VERSION, "example_key": key,
                     "example_digest": example_digest, "playbook_digest": playbook.digest,
                     "result": result})
        return result

    def _rv_last_scores(self, current: Path) -> dict[str, float]:
        """Most recent committed observation per training item, rebuilt from disk.

        Rebuilding from the item records (instead of keeping memory state) makes
        resumed runs take exactly the same decisions as uninterrupted ones.
        """
        scores: dict[str, float] = {}
        for epoch_dir in sorted(self.workspace.glob("epoch_*")):
            for item_dir in sorted(epoch_dir.glob("item_*")):
                if item_dir == current:
                    return scores
                record_path, decision_path = item_dir / "record.json", item_dir / "rv_decision.json"
                if not record_path.exists() or not decision_path.exists():
                    continue
                if _load(record_path).get("status") not in {"complete", "rejected_capacity"}:
                    continue
                scores.update(_load(decision_path)["observations"])
        return scores

    @staticmethod
    def _rv_label(directory: Path) -> str:
        return f"{directory.parent.name}/{directory.name}"

    def _rv_regression_sample(self, directory: Path, source: str, last: Mapping[str, float]) -> list[str]:
        pool = [key for key in self._rv_order
                if key != source and last.get(key, 0.0) >= 1 - EPS]
        size = min(self.rv_config.regression_k, len(pool))
        chosen = random.Random(f"{self.rv_config.seed}|regression|{self._rv_label(directory)}").sample(pool, size)
        return sorted(chosen, key=self._rv_order.__getitem__)

    # -- the check ---------------------------------------------------------
    @staticmethod
    def _rv_unverifiable(check: dict[str, Any], stage: str, exc: ReplayUnavailable) -> dict[str, Any]:
        """No usable measurement: the candidate stays unverified and is not committed."""
        check.update(reason="replay_unavailable",
                     unverified={"stage": stage, "error_class": exc.error_class})
        # 拒绝后 playbook 仍是 P，P' 下的测量值不能当作已提交观测
        check["observations_after"] = {}
        return check

    def _rv_check(self, directory: Path, example: Mapping[str, Any], rollout: Mapping[str, Any],
                  before: Playbook, candidate: Playbook, source_score: float,
                  last: Mapping[str, float], attempt: int) -> dict[str, Any]:
        cfg, key = self.rv_config, self._rv_key(example)
        check: dict[str, Any] = {"attempt": attempt, "proposal_digest": candidate.digest,
                                 "passed": False, "reason": None,
                                 "observations_before": {key: source_score}, "observations_after": {}}
        query = rollout.get("query") or example.get("query") or ""
        if not isinstance(query, str):
            raise ACEError("Training query must be text")
        violations = memorization_violations(changed_bullets(before, candidate), query,
                                             ngram=cfg.anti_memorization_ngram, numbers=cfg.number_filter)
        check["memorization_violations"] = violations
        if violations:
            check["reason"] = "memorization_filter"
            return check
        try:
            after = self._rv_replay(example, candidate)
        except ReplayUnavailable as exc:
            return self._rv_unverifiable(check, "source_after", exc)
        check["source_score_after"] = after["score"]
        check["source_detail_after"] = {name: value for name, value in after.items() if name != "score"}
        check["observations_after"][key] = after["score"]
        if source_score < 1 - EPS:
            improved = after["score"] > source_score + EPS
        else:
            improved = after["score"] >= 1 - EPS
        if not improved:
            check["reason"] = "source_not_improved"
            return check
        sample = self._rv_regression_sample(directory, key, last)
        rows, worse = [], []
        for item in sample:
            other = self._rv_examples[item]
            try:
                if cfg.regression_mode == "exact":
                    reference = self._rv_replay(other, before)["score"]
                    check["observations_before"][item] = reference
                else:
                    reference = last[item]
                score = self._rv_replay(other, candidate)["score"]
            except ReplayUnavailable as exc:
                return self._rv_unverifiable(check, f"regression:{item}", exc)
            check["observations_after"][item] = score
            rows.append({"id": item, "reference": reference, "after": score})
            if score < reference - EPS:
                worse.append(item)
        check.update(regression_ids=sample, regression=rows, regressed_ids=worse)
        if worse:
            check["reason"] = "regression"
            return check
        check["passed"] = True
        return check

    def _rv_retry(self, directory, task, rollout, reflection, playbook, check, source_key):
        raise ACEError("This learner has no verification retry")

    def _rv_finish(self, directory: Path, decision: dict[str, Any], committed: Playbook, *,
                   kind: str, observations: Mapping[str, float],
                   reason: str | None = None) -> Playbook:
        decision.update(decision=kind, committed_digest=committed.digest, observations=dict(observations))
        if reason is not None:
            decision["unverified_reason"] = reason
        if kind in REJECTION_KINDS:
            # ACE 在提案无效时根本没写 update_outcome.json，所以这里不能假定它存在
            path = directory / "update_outcome.json"
            proposal = _load(path) if path.exists() else {}
            _save(path, {
                "format_version": 1, "policy": self.config.capacity_policy, "outcome": kind,
                "before_digest": decision["before_digest"], "after_digest": committed.digest,
                "proposal_digest": proposal.get("after_digest"), "rv_decision": "rv_decision.json"})
        _save(directory / "rv_decision.json", decision)
        return committed

    def _update(self, directory, task, rollout, reflection, playbook):
        directory = Path(directory)
        if self._rv_current is None or self._rv_current[0] != directory:
            raise ACEError("Replay gate lost track of the current training example")
        _, example, _ = self._rv_current
        cfg, key = self.rv_config, self._rv_key(example)
        rollout_score = rollout.get("score")
        numeric = not isinstance(rollout_score, bool) and isinstance(rollout_score, (int, float))
        decision: dict[str, Any] = {
            "format_version": FORMAT_VERSION, "example_key": key, "admission": cfg.admission,
            "before_digest": playbook.digest, "source_score_before": None,
            "rollout_score": rollout_score if numeric else None,
            "replay_matches_rollout": None, "attempts": []}
        try:
            before = self._rv_replay(example, playbook)
        except ReplayUnavailable as exc:
            # 连当前 playbook 在这道题上的分数都测不到，就没有可验证的东西：不改 playbook，也不调 Curator
            decision["unverified"] = {"stage": "source_before", "error_class": exc.error_class}
            return self._rv_finish(directory, decision, playbook, kind="rejected_unverified",
                                   observations={}, reason="replay_unavailable")
        source_score = before["score"]
        reference = before.get("rollout_score", source_score)
        decision["source_score_before"] = source_score
        decision["replay_matches_rollout"] = (
            abs(float(rollout_score) - float(reference)) < EPS) if numeric else None
        try:
            proposal = super()._update(directory, task, rollout, reflection, playbook)
        except ACEError as exc:
            # Curator 在限定次数内没写出合法提案（例如单条规则超过 8,000 字节）：
            # 与容量拒收一样整笔回滚，而不是让整道题失败
            if not str(exc).startswith("Invalid model output exhausted"):
                raise
            decision["curator_outcome"] = "invalid_output"
            decision["unverified"] = {"stage": "curator", "error_class": "ACEError"}
            return self._rv_finish(directory, decision, playbook, kind="rejected_unverified",
                                   observations={key: source_score}, reason="curator_output_invalid")
        outcome = _load(directory / "update_outcome.json")["outcome"]
        decision["curator_outcome"] = outcome
        if outcome == "rejected_capacity":
            return self._rv_finish(directory, decision, playbook, kind="rejected_capacity",
                                   observations={key: source_score})
        if not content_changed(playbook, proposal):
            return self._rv_finish(directory, decision, proposal, kind="no_content_change",
                                   observations={key: source_score})
        if cfg.admission == "random":
            draw = random.Random(f"{cfg.seed}|admission|{self._rv_label(directory)}").random()
            accepted = draw < cfg.admission_rate
            decision["attempts"].append({"attempt": 1, "proposal_digest": proposal.digest,
                                         "random_draw": draw, "passed": accepted})
            return self._rv_finish(directory, decision, proposal if accepted else playbook,
                                   kind="accepted" if accepted else "rejected_random",
                                   observations={key: source_score})
        last = self._rv_last_scores(directory)
        last[key] = source_score
        candidate = proposal
        observations_before: dict[str, float] = {}
        for attempt in range(1, cfg.verify_retries + 2):
            check = self._rv_check(directory, example, rollout, playbook, candidate,
                                   source_score, last, attempt)
            decision["attempts"].append(check)
            observations_before.update(check["observations_before"])
            if check["passed"]:
                return self._rv_finish(directory, decision, candidate, kind="accepted",
                                       observations=check["observations_after"])
            if check["reason"] == "replay_unavailable":
                # 重试只会再次得到同样不可用的回复，所以直接按“无法验证”结束
                decision["unverified"] = check["unverified"]
                return self._rv_finish(directory, decision, playbook, kind="rejected_unverified",
                                       observations=observations_before,
                                       reason="replay_unavailable")
            if attempt > cfg.verify_retries:
                break
            candidate = self._rv_retry(directory, task, rollout, reflection, playbook, check, key)
            if candidate is None:
                decision["retry_outcome"] = "invalid_output"
                break
            if not content_changed(playbook, candidate):
                decision["retry_outcome"] = "no_content_change"
                break
        return self._rv_finish(directory, decision, playbook, kind="rejected_verification",
                               observations=observations_before)


class RVACELearner(ReplayGateMixin, ACELearner):
    """FiNER: local-delta ACE (add/update/remove) behind the replay gate."""

    def __init__(self, config: ACEConfig, complete, generate, validate, workspace, *,
                 rv_config: RVConfig, replay: Replay):
        if config.whole_rewrite:
            raise ACEError("RV-ACE gates local deltas; whole rewrite is not supported")
        super().__init__(config, complete, generate, validate, workspace)
        self._rv_setup(rv_config, replay)

    def _manifest_provenance(self) -> str:
        return super()._manifest_provenance() + self._rv_provenance()

    def _rv_retry(self, directory, task, rollout, reflection, playbook, check, source_key):
        tagged = self._tagged_playbook(playbook, rollout, reflection)

        def parse(value):
            return self._check_playbook(tagged.apply_delta(value["operations"],
                                                           max_operations=self.config.max_operations))

        payload = {"task": rollout.get("query") or task, "training_rollout": rollout,
                   "reflection": reflection, "playbook": tagged.to_dict(),
                   "playbook_constraints": self._playbook_constraints(tagged),
                   "verification_feedback": verification_feedback(check, source_key)}
        try:
            return self._structured(directory, RETRY_STAGE, _CURATOR, payload,
                                    self.config.max_curator_attempts, parse)
        except ACEStop:
            raise
        except ACEError as exc:
            # 只有“重试输出无效/超容量”算作重试失败；缓存不一致等错误必须继续抛出
            if str(exc).startswith("Invalid model output exhausted"):
                return None
            raise


class RVAddOnlyLearner(ReplayGateMixin, AppWorldAddOnlyLearner):
    """AppWorld: pinned upstream ADD-only roles behind the replay gate, no retry.

    The retry would need a feedback message outside the verbatim upstream
    prompts, so it is disabled to keep the AppWorld arm's prompts unchanged.
    """

    def __init__(self, config: ACEConfig, complete, generate, validate, workspace, *,
                 rv_config: RVConfig, replay: Replay):
        if rv_config.verify_retries != 0:
            raise ACEError("AppWorld RV-ACE keeps upstream prompts verbatim: verify_retries must be 0")
        super().__init__(config, complete, generate, validate, workspace)
        self._rv_setup(rv_config, replay)

    def _manifest_provenance(self) -> str:
        return super()._manifest_provenance() + self._rv_provenance()


# ---------------------------------------------------------------- reporting

def summarize_decisions(workspace: str | Path) -> dict[str, Any]:
    """Counts over committed item records; the acceptance rate drives rv_random."""
    workspace = Path(workspace)
    decisions: Counter = Counter()
    first_reasons: Counter = Counter()
    final_reasons: Counter = Counter()
    retries = accepted_on_retry = mismatches = items = 0
    retry_outcomes: Counter = Counter()
    unverified: Counter = Counter()
    for epoch_dir in sorted(workspace.glob("epoch_*")):
        for item_dir in sorted(epoch_dir.glob("item_*")):
            record_path, decision_path = item_dir / "record.json", item_dir / "rv_decision.json"
            if not record_path.exists() or not decision_path.exists():
                continue
            if _load(record_path).get("status") not in {"complete", "rejected_capacity"}:
                continue
            items += 1
            decision = _load(decision_path)
            kind = decision["decision"]
            decisions[kind] += 1
            if decision.get("replay_matches_rollout") is False:
                mismatches += 1
            attempts = [a for a in decision.get("attempts", []) if "reason" in a]
            if attempts:
                first_reasons[attempts[0]["reason"] or "passed"] += 1
                final_reasons[attempts[-1]["reason"] or "passed"] += 1
            if len(attempts) > 1:
                retries += 1
                accepted_on_retry += kind == "accepted"
            if decision.get("retry_outcome"):
                retry_outcomes[decision["retry_outcome"]] += 1
            if decision.get("unverified_reason"):
                unverified[decision["unverified_reason"]] += 1
    gated = sum(decisions[kind] for kind in GATED_DECISIONS)
    calls_path = workspace / "rv_calls.json"
    return {
        "items_with_decisions": items,
        "decisions": {kind: decisions[kind] for kind in (*GATED_DECISIONS, *OTHER_DECISIONS)},
        "gated_proposals": gated,
        "acceptance_rate": decisions["accepted"] / gated if gated else None,
        "first_attempt_outcomes": dict(first_reasons),
        "final_attempt_outcomes": dict(final_reasons),
        "retries_used": retries,
        "accepted_on_retry": accepted_on_retry,
        "retry_failures": dict(retry_outcomes),
        "unverified": dict(unverified),
        "replay_rollout_mismatches": mismatches,
        "replay_calls": _load(calls_path)["replay_calls"] if calls_path.exists() else 0,
    }
