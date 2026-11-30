# AppWorld adapter

`src/rsi/appworld_env.py` runs the actual AppWorld Python REPL and official evaluator. It makes no model calls. The common ReAct executor is shared by the baseline, ACE, and MCE; the caller supplies the learned context and the model response.

## Source and environment

The ACE fork is pinned to commit `9f3e92155345a9159f3a8b25abc334eeca05b545` from [ace-agent/ace-appworld](https://github.com/ace-agent/ace-appworld/tree/9f3e92155345a9159f3a8b25abc334eeca05b545). This is the submodule referenced by the ACE repository. `vendor/ace-appworld/RSI_SOURCE.json` records the version, four Git LFS object hashes, and local credential sanitation. Two upstream literal API-key assignments were removed; this project never uses those values or the upstream LLM clients.

Run from the project directory:

```bash
bash scripts/setup_appworld.sh --direct
```

The optional `--direct` disables proxy variables for the installer process only. The script creates `.venv-appworld`, installs the fork from source, expands its verified LFS bundles, downloads the official benchmark data, and runs a no-API integration check. It does not remove existing data. Set `APPWORLD_PYTHON`, `APPWORLD_VENV`, or `APPWORLD_ROOT` to override the defaults. Python 3.11 or newer is required; the system's default Python 3.10 is insufficient.

Pydantic is pinned to **2.10.6** because the upstream schema monkeypatch fails on Pydantic 2.14.4. IPython 8.32.0 and Click <8.2 are used with the older runner and Typer. Jinja2 is installed explicitly for the official prompt. No GPU, Docker daemon, user credential, or paid API call is needed for this environment setup. Exact installed versions are recorded at `.appworld/installed-requirements.txt`.

Data comes from the [official AppWorld S3 archive](https://s3.us-west-2.amazonaws.com/appworld.dev/data-0.1.0.bundle): 34,280,074 bytes compressed and about 193 MiB expanded. Its SHA-256 is `fd9f9608c2ec71ed0ac25c3633a738b9129a318a129e31230425b9188e508250`; the local download's digest and source are recorded in `.appworld/DATA_SOURCE.json`. Full source, environment, and data currently occupy under 1 GiB. The archive includes all benchmark splits; downloading it does not authorize exposing test references to a learner.

Official split membership has 90 train, 57 dev, 168 test-normal, and 417 test-challenge tasks. Only split ID lists were inspected for these counts. `select_scenarios()` samples whole scenario groups; selecting an arbitrary task prefix gives an incomplete scenario and makes SGC hard to interpret.

## Calling interface

Use the prepared Python environment, with the project's `src` on `PYTHONPATH` or the project installed as an editable package:

```python
from rsi.appworld_env import AppWorldEnv, list_task_ids, aggregate_scores

root = ".appworld"
task_id = list_task_ids(root, "train")[0]
with AppWorldEnv(root, "react-train", split="train", max_steps=40) as env:
    task = env.reset(task_id, playbook="")
    while not env.done:
        # The caller handles model selection, credentials, caching, and cost.
        assistant_text = model_call(env.trimmed_messages)
        transition = env.step(assistant_text)
    scored = env.score(include_feedback=True)
    metrics = aggregate_scores({task_id: scored["tracker"]})
```

`reset(task_id, playbook="")` restores pristine databases and REPL state. It checks the task belongs to the declared split and returns `{task_id, instruction, messages}`. `step(assistant_text)` executes the first fenced Python block, following the official `ignore_multiple_calls=True` convention, and returns `{code, assistant_text, observation, done, steps}`. An unterminated final Python fence is accepted as in the upstream agent. Responses without Python produce the official empty-code observation. `env.messages` contains full trajectory messages; `env.trimmed_messages` removes old observations before old action pairs, retaining the prompt and last five history messages. The maximum number of actions defaults to 40, execution timeout to 100 seconds, and environment seed to 123.

`score(include_feedback=False)` calls the official evaluator and returns `{task_id, success, tracker}`. The pinned fork returns `(tracker, report)` despite a `TestTracker` return annotation; the adapter handles that API. A score's tracker is **evaluator data**, used only for metrics and evidence, and must not be passed to a solver or optimizer on dev/test. `include_feedback=True` additionally returns the detailed report and is permitted only on train. `training_reference()` is an explicit train-only method for ACE's with-GT configuration; the no-GT configuration must never call it. Reset and step never return a reference solution, required-API oracle, or grader report.

`aggregate_scores({task_id: tracker_dict, ...})` uses the official `Metric.compute_metrics` and returns percentages `task_goal_completion` and `scenario_goal_completion`. TGC requires all tests of a task to pass; SGC requires every task in its scenario to pass. Do not average per-task SGC. A task marked complete is not necessarily correct. The runner must aggregate all task trackers locally and expose only aggregate dev metrics to optimization code.

AppWorld modifies process-wide clock and database caches. Run **one active AppWorld environment per process**; use separate processes for parallel tasks. `close()`/the context manager release its resources. The local execution uses AppWorld's original safety checks and null-patching; it is the benchmark runner, not a hardened sandbox for arbitrary hostile code.

## ReAct and ACE fidelity

The adapter uses the pinned official prompt files, role format, code extraction convention, REPL, completion API, task state, and grading implementation. The upstream model client is replaced by this project's common client. The upstream `base_react.initialize()` reads `ground_truth.required_apis` while building template parameters; this adapter never reads or exposes that oracle field.

The default `prompt_variant="matched"` uses the same original `react.txt` demonstrations in all comparison arms, appending only the learned playbook. This controls demonstration changes when comparing context methods. `prompt_variant="upstream"` instead uses ACE's longer `appworld_react_generator_prompt.txt` for nonempty playbooks and the original ReAct prompt for an empty baseline. This reproduces the upstream prompt distinction, but creates a demonstration confound and must be reported. The adapter's bounded-history implementation follows the upstream trimming policy; initial prompt/context size remains the experiment client's budget responsibility. Thus this is a controlled ReAct implementation on the official environment, not an assertion that every original launch setting is identical.

## Verified behavior and limits

On 2026-11-23, source/data setup, dependency consistency, real REPL persistence, reset isolation, and official scoring passed without model requests. The smoke check uses **training task `82e2fac_1`**: harmless arithmetic leaves it unsolved and receives TGC/SGC 0; executing its official training reference and `solution(apis, requester)` completes the task and receives TGC/SGC 100. This is an environment sanity check, **not a model result or benchmark evaluation**. The persistent result is `.appworld/ADAPTER_SMOKE.json`; rerun it with:

```bash
PYTHONPATH=src .venv-appworld/bin/python -m rsi.appworld_env --smoke \
  --output .appworld/ADAPTER_SMOKE.json
```

No model-generated AppWorld task has been run by this setup. No test task or test answer was used in this integration check. Changing the provider/model, dataset subset, training budget, prompts, or warmup changes the experimental setting; original ACE table scores are only comparable after those conditions are aligned.
