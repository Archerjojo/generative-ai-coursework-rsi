# Offline ACE implementation

> Current local study (2026-11-25): `runs/local_qwen3_formal_v3` uses pinned Qwen3-14B BF16 for Generator, Reflector and Curator, not a paid relay. FiNER Generator is one JSON classification call; AppWorld Generator uses the common official ReAct executor. Generic model defaults in the examples below are not the registered run configuration. See [HANDOFF](../HANDOFF.md) and [LOCAL_FORMAL_PLAN](LOCAL_FORMAL_PLAN.md).
>
> The local profile explicitly sets `capacity_policy=reject_update`. Only after two structurally valid Curator candidates fail solely on total rendered UTF-8 byte capacity does it retain the entire prior Playbook, including counters, and record `rejected_capacity`. This is a rejected update, not accepted learning. Both candidates, byte sizes and atomic outcome are audited. All other errors remain failures; the generic default stays `strict`. No text truncation, operation splitting or manual knowledge edits occur. The amendment did not rerun a complete new pilot. Generic resume support below does not authorize replay of the current formal run.

This is a controlled implementation of [ACE v3, §3](https://arxiv.org/abs/2510.04618v3): an external Generator produces training trajectories, a Reflector generalizes lessons, and a Curator proposes local delta updates. The shared runner supports learning through a completion adapter; live completion state is recorded in STATUS.md, and only saved frozen evaluations qualify as final benchmark results.

## Interfaces

```python
from rsi.ace import ACEConfig, ACELearner, Playbook

def complete(*, model: str, messages: list[dict[str, str]]) -> str:
    # One bounded request, returning plain assistant text.
    ...

def generate(example: dict, playbook: Playbook) -> dict:
    # Common task solver uses playbook.render() as its context.
    # Return permitted TRAINING trajectory, result and feedback only.
    # Optional: bullet_feedback=[{"id": "b000001", "label": "helpful"}]
    ...

def validate(playbook: Playbook) -> float:
    # Execute held-out validation tasks independently; return one scalar only.
    ...

result = ACELearner(
    ACEConfig(model="deepseek/deepseek-chat-v3.1"),
    complete, generate, validate, "runs/finer/ace/run-001",
).run(train_examples, task_spec="Task and permitted training feedback")
# result.playbook / .score / .best_epoch / .history / .stop_reason
# result.llm_calls counts Reflector+Curator attempts, including failures.
# result.generator_calls counts external generate invocations, not validation calls.
```

All three roles must use `ACEConfig.model`; Reflector and Curator enforce this argument, while the caller must use that same model inside `generate`. The single-model shared runner adapter is responsible for this contract. Model substitutions such as `gpt-5.6-sol` must be recorded by the runner as controlled reimplementations, not a reproduction of DeepSeek V3.1 original scores. The module never reads a credential or imports the provider client.

Callbacks are synchronous and must enforce API/task timeouts and the shared monetary/token budget. Convert shared budget exceptions into `ACEStop`; the learner then returns the best completed validated playbook without further callbacks. There are no internal provider retries. Invalid JSON/schema outputs receive bounded correction attempts (default two, maximum three); this differs from repeated provider/network calls. The shared ledger accounts for all actual paid requests, including Generator, validation and retried task executions.

## Learning and checkpoints

An immutable `Bullet` has `id`, `section`, `content`, `helpful`, `harmful`, `neutral`. `Playbook.bullets` is a tuple, `render()` produces solver context, and `to_dict()` / `from_dict()` preserve counters and the monotone ID allocator. Each training episode updates immediately; the following example sees the current edited playbook. Epochs continue from the latest playbook, while a separate validation-selected best playbook is retained for final evaluation.

Reflector output schema:

```json
{"analysis":"cause and successful strategy", "lessons":["general lesson"],
 "bullet_feedback":[{"id":"b000001","label":"helpful"}]}
```

Curator output schema:

```json
{"operations":[
  {"op":"add","section":"rules","content":"new reusable guidance"},
  {"op":"update","id":"b000001","content":"corrected guidance"},
  {"op":"remove","id":"b000002"}
]}
```

The merger applies operations transactionally, assigns IDs, preserves untouched bullets/counters, and deduplicates normalized identical content within a normalized section. Reflector labels override Generator labels for the same ID, and a bullet is counted once per episode. Unknown IDs, malformed edits and size overflow reject the whole update; failure keeps the previous playbook. Generator tags are optional; the runner should request them in the solver prompt when feasible. Labels without sufficient evidence should be omitted rather than inferred merely from task success.

Deduplication uses Unicode normalization, case folding and whitespace normalization. **This is a deliberate difference from the paper's embedding-based semantic deduplication**, not a claim to fully reproduce it. The bounded reflector uses training feedback to reflect but does not autonomously rerun candidate task solutions. No arbitrary code execution, file or network tool is exposed to these roles.

Initial empty-context validation establishes the baseline best. Validation runs after every completed epoch, and only strictly improved aggregate score replaces best. Ties keep the prior best; patience includes epochs without improvement. A partial epoch interrupted by budget or repeated failures does not become best without validation. The final result can legitimately select the empty baseline (`best_epoch=0`).

Each example saves its Generator rollout, bounded Reflector/Curator calls and an atomic post-update record. A run manifest binds task description, training data hash and configuration. Per-example checkpoints permit `run(..., resume=True)` to replay successful items and cached stages without repeating completed paid callbacks; changed data/config/task requires a new workspace. A process killed between provider billing and local cache persistence still requires the shared client's request cache to avoid duplicate billing. Exceptions persist only their class, since provider messages can contain secrets. One learner owns a run directory; concurrent writes are unsupported.

`result.stop_reason == "budget_or_adapter_stop"` means interrupted learning with the previous validated best returned, not completion of the formal learning protocol. Other reasons are `epoch_limit`, `validation_patience`, `consecutive_failures`, `validation_failed`; the latter two are failures requiring diagnosis. A budget stop during initial baseline validation propagates `ACEStop`, since no validated fallback exists yet. Reaching a configured loop limit or patience is a stop condition, not evidence that task performance improved.

Validation callback accepts no examples from this learner and must return a finite scalar; validation trajectories and answers cannot enter the model prompts through this API. Final test data has no API here. The trusted task adapters remain responsible for not inserting held-out data into `train_examples`, `task_spec` or training rollouts.

## Ablations and verification

- `without_reflection=True` skips the Reflector and passes raw training feedback directly to the Curator; Generator bullet feedback is still usable.
- `whole_rewrite=True` replaces the local delta with a complete `{"bullets":[{"id":"optional-existing-id","section":"...","content":"..."}]}` response. Omitted prior entries disappear; explicitly retained existing IDs preserve counters. This removes incremental updates while keeping structured bullets and the same external task solver.
- Both flags can be combined; their values appear in the manifest.

Project engineering limits include maximum epochs, patience, Generator/engineering call counts, prompt/playbook sizes and consecutive item failures. Defaults are not a fixed original-paper protocol, and epoch counts are not equal-cost guarantees across ACE and MCE.

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p test_ace.py -v
```

Tests use deterministic fake completions and synthetic outcomes to check local updates, counters, duplicate handling, rollback, three-role data flow, immediate learning, best selection, bounded retries, ablations, budgets, validation isolation and interrupted-example recovery. These checks verify mechanisms rather than task performance.
