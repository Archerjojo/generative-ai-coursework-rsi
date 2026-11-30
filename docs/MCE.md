# Offline MCE implementation

> Current local study (2026-11-25): `runs/local_qwen3_formal_v3` uses pinned Qwen3-14B BF16 for Meta, Base and the downstream solver. Generic module defaults below do not describe the registered study. Local settings are two iterations, strict improvement, incumbent-preserving ties, a 12000-byte artifact ceiling, and train-only exact-core observation paging. See [HANDOFF](../HANDOFF.md) and [LOCAL_FORMAL_PLAN](LOCAL_FORMAL_PLAN.md).
>
> Skill and context remain separately paired; only context reaches the solver. Meta sees aggregate train/validation history and prior artifacts; Base receives permitted training rollouts. `mce_fixed_skill` retains the first skill while continuing context engineering. Bounded file actions and restricted retrieval differ from the original full agent toolkit. Generic resume support below does not authorize replay of the current formal run. Local API charges are zero; electricity and hardware are unestimated.

This module implements the bi-level feedback loop from [MCE v2, Algorithm 1 and §3](https://arxiv.org/abs/2601.21557v2).
It is a controlled reimplementation, not the official Claude Agent SDK runtime. Learning is exercised through the shared completion adapter; live completion state is in STATUS.md, and final benchmark evidence comes only from saved frozen evaluations.

## Interfaces

```python
from rsi.mce import ContextArtifact, EvaluationResult, MCEConfig, MCELearner

def complete(*, model: str, messages: list[dict[str, str]]) -> str:
    # Adapter: make one bounded API call and return assistant text.
    ...

def evaluate(context: ContextArtifact, split: str) -> EvaluationResult:
    # split is only "train" or "val". There is no test callback in the learner.
    # The common solver injects context.render(question).
    # Only training returns model-visible observations / allowed answers.
    return EvaluationResult(score=0.0, rollouts=[])

learner = MCELearner(MCEConfig(), complete, evaluate, "runs/finer/mce/run-001")
result = learner.run(task_spec="Dataset-independent task and feedback description")
# result.context / .skill / .score / .best_iteration / .history / .llm_calls
```

`Completion` and `TaskEvaluator` are protocols; adapters can wrap any shared client and task environment. The completion callback returns plain assistant text, whose JSON is parsed by MCE. Both callbacks are synchronous. Callers must enforce per-request and per-task timeouts, monetary/token budgets, task limits and provider retries. Raise `MCEStop` to terminate evolution on budget exhaustion; the best completed pair is retained. There are no internal API retries.

The configuration controls `meta_model`, `base_model`, `iterations`, `patience`, `max_base_steps`, `max_llm_calls`, artifact and prompt byte ceilings, and minimum validation improvement. IDs default to `minimax/minimax-m2.1`, matching the paper's agent model. The historical API study used the relay identifier `gpt-5.6-sol`. The current local formal v3 overrides both engineering models and the downstream solver with pinned `Qwen3-14B-local`; this substitution is recorded in the independent registry and is a controlled reimplementation deviation. The task solver is provided by the evaluator and remains independent from these engineering agents. A shared client should log exact provider route, model version, reasoning settings, tokens, cost and cached calls separately, without credentials.

## What evolves

Each meta-agent call receives the full completed candidate history (including failures and rejected artifacts), skills, aggregate training/validation scores, and the prior best context. It proposes a reusable context-engineering skill. The base-agent then receives that skill, prior-best artifact files, and training rollouts produced by that prior-best context. It edits an in-memory workspace using bounded `list`, `read`, `write`, `delete` and `finish` JSON actions, or returns a full file bundle. The next call receives tool feedback. It can create rules, knowledge files and a query-dependent retrieval function, while the task solver and tool interfaces remain fixed.

Candidate training and validation evaluation follow engineering. All finished candidates enter history, even when rejected. Only strictly higher validation score (plus configured minimum improvement) replaces the best artifact; ties retain the existing pair. A configurable patience counter includes failures and rejected candidates. If nothing improves over the empty-context baseline, the baseline is returned with `skill=None`. There is no promise of monotonically improving held-out test performance.

`evolve_skills=False` is the fixed-skill ablation: the first meta-generated skill is retained while base-agent context engineering continues. This is not the skill-less ablation.

## Information and execution boundaries

- The learner accepts task descriptions and evaluator-returned training rollouts, not dataset paths. The trusted evaluator must enforce dataset separation and provide only permitted training feedback. Do not include test task contents, test answers or validation answers in `task_spec` or training rollouts.
- Validation result trajectories are discarded before prompts or checkpoint persistence. Only the scalar validation score is exposed to engineering agents.
- Agents receive artifact strings and cannot call arbitrary filesystem, Bash, network, environment or credential tools. This differs from the paper's general coding toolkit and is a deliberate constrained implementation variant.
- Artifact paths are relative, bounded and cannot contain traversal or hidden components. Resource files are `.md`, `.txt`, `.json`; the only code filename is `retrieve_context.py`.
- Optional code defines exactly `retrieve_context(query, files)` in a restricted AST subset. Imports, I/O, introspection, arbitrary calls and private names are rejected. Validated code runs in a fresh isolated Python subprocess with a clean environment, 1 CPU second, 256 MiB address space, no file output and a 3-second wall timeout. It receives only query/resource strings. This is a restricted evaluator, not a general-purpose OS sandbox; do not expand the allowed syntax/capabilities casually.
- Candidate failure retains the prior best. Raw provider/evaluator exception messages are not persisted, because they can contain credentials; only exception classes are recorded.

## Checkpoints and recovery

Each run has a manifest binding task-spec hash, complete configuration and provenance. Baseline and iteration directories retain paired `SKILL.md`, materialized `context/` files, a canonical `bundle.json`, aggregate metrics, and cached model responses. The final `best/bundle.json` contains the selected skill and matching context/retriever; never combine a later skill with an older best context. JSON writes use atomic replacement. JSON bundles, rather than materialized inspection files, are authoritative.

A generated candidate is bundled before evaluation. If training or validation fails, the candidate bundle and skill remain inspectable with `status="failed"` (or `"stopped"` for a budget stop), an exception class, and any completed aggregate metrics; it cannot replace the previously validated best. A missing validation score is not a zero score or a completed evaluation.

`run(task_spec, resume=True)` replays completed records and cached stages without repeating completed model or evaluation calls. Changed configuration/task descriptions require a new workspace. A partially completed iteration resumes through response/evaluation caches, although a process killed after a provider billed a request but before its response was saved still needs the shared client's request cache for billing-safe recovery. Attempted calls are persisted before dispatch, including failures. Existing stopped/failed records are retained on resume; do not silently retry them. No two learners should write the same run directory concurrently.

The run directory contains training feedback and should remain inside the experiment workspace. Callback accounting includes training rollouts, candidate training evaluations, candidate validation evaluations and the initial baseline validation. The learner itself cannot guarantee equal API cost across methods; the runner must enforce and report a shared experimental budget.

`result.stop_reason == "budget_or_adapter_stop"` identifies a budget/adapter interruption and must be reported as interrupted learning, even though a valid prior best is returned. `iteration_limit` means the configured loop limit was reached, while `validation_patience` means the predeclared no-improvement rule fired; inspect candidate statuses for failures before claiming a fully successful protocol. A budget stop during initial baseline validation propagates `MCEStop` because no validated fallback exists yet.

## Offline checks

From the project directory:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p test_mce.py -v
```

These tests check prior-best rollouts, warm starts, rejected-candidate history, best skill/artifact pairing, validation information isolation, failure rollback, fixed-skill ablation, bounded file actions, checkpoints, no-repeat recovery and retrieval containment. They use deterministic fake models and synthetic feedback; they are mechanism checks, not research results.

The default five meta iterations, eight base-agent steps, byte limits and early stopping are project engineering choices. A meta iteration is not automatically an epoch. The paper's five-epoch experimental setting must not be inferred from this configuration.
