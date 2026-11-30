# Formal protocol review — revision 2, selection in progress

Current registry digest: `1b397eb60297c1ee7fd13492ad0e24be01092e7b766771031a9607e18b1af160`, registered 2026-11-23 15:26:44.459154 UTC. This review reflects revision 2 of `configs/formal_finer.json`, `configs/formal_appworld.json` and the inspected runner. Amendment `docs/PRETEST_REVISION_2.md` supersedes v1 digest `027de1b0dadaa1a32adcce06579cd570658cab9589457502d96f4942851bb5a0`; archived v1 failures are historical evidence, not completed v2 learning. The scientific IDs, rounds, selection and test policy were retained. This scope also supersedes the earlier larger three-round/five-test-scenario proposal.

At 15:32:20 UTC both v2 baseline selections were complete (FiNER 0.85; AppWorld dev TGC 1.0), both ACE arms were active, and six arms remained queued. Current source hashes matched the registry; all four launched identities matched their protocols and normalized provider settings. No frozen identity or final evaluation was present. See `docs/RECOVERY_AUDIT.md` for timestamped execution/cache evidence. No model requests or credential reads were made for this review. AppWorld test selection used official ID lists only, without task instructions, reference solutions or scores. The user now requests project and experiments only; paper writing, identity information and page count are historical assignment background, not active delivery requirements.

## Development evidence and its limits

FiNER's eight-example validation smoke produced Base 7/8, ACE 7/8 with the empty playbook selected, and MCE 7/8 then 8/8 over two iterations. The second MCE skill differs from the first and reads the first iteration's history. These observations verify the real pipeline; they do not establish a reliable generalization advantage. The validation sample is tiny, selected scores are biased upward by selection, and actual request counts differ across methods.

The earlier AppWorld smoke workspace `runs/appworld_smoke_v2_baseline` completed one three-task dev scenario with 3/3 success; its name's v2 refers to the smoke retry, not registry revision 2. Its usage record has 19 actual solver requests, averaging 6.33 requests per task. One scenario is a weak predictor of a different sample's steps or success. Both that smoke and the current six-task formal dev baseline have perfect scores, creating a selection ceiling: strict best-so-far selection can correctly retain empty baseline context. The formal train/dev sample is predetermined and larger; it must not be replaced because the observed method ranking is disappointing.

The assignment requires a baseline, improvement, comparisons and ablations; the reviewed brief does not require exhaustive official test coverage. The adopted project still includes both datasets. A fixed AppWorld subset is acceptable for a transparently scoped study, but must be labeled a **sampled evaluation**, never the official full-benchmark score. Negative or zero gains are valid findings.

## Registered design retained in revision 2

| Setting | FiNER | AppWorld |
| --- | --- | --- |
| Development data | 40 effective train / 20 val | 2 train scenarios / 2 dev scenarios, 6 tasks each |
| Data selection | Shuffle effective train with seed 42; shuffle val with seed 43; take stated counts | `select_scenarios(..., count=2, seed=42)` separately on train/dev |
| ACE epochs | 2 | 1 |
| MCE iterations | 2 | 2 |
| Validation patience | 2 | 2 |
| Learning seed | 42, one run per arm | 42, one run per arm |
| Engineering-call guard per arm | 200 | 60 |
| Learned context cap | 24,000 bytes | 24,000 bytes |
| Training feedback view | Existing labels/predictions; unchanged | At most 65,536 serialized UTF-8 bytes per rollout for both ACE and MCE |
| Final test | All 100 fixed test rows | 3 normal + 3 challenge scenarios, 9 + 9 tasks |
| Test-subset selection | No subsampling | ID lists only; seed 20261123, explicit IDs below |
| Other evaluation settings | At most 4 evaluation workers | Matched ReAct prompt, environment seed 123, maximum 40 actions, API environment timeout 100 seconds |
| Maximum run time | 14,400 seconds | 14,400 seconds |

FiNER arms: **Base, ACE, MCE, ACE without Reflector, ACE whole rewrite, MCE fixed skill**. AppWorld arms: **ReAct, ReAct+ACE, ReAct+MCE, ReAct+MCE fixed skill**. Both ACE ablations are limited to FiNER; their AppWorld effects are not measured. Fixed-skill MCE generates its first skill once, reuses it in iteration two, and still engineers/validates contexts. With only two iterations, it tests one opportunity for subsequent skill evolution and cannot support strong asymptotic claims.

Patience 2 does not create additional rounds. AppWorld ACE has only one epoch and therefore cannot stop early by patience 2. Each arm starts from empty context and gets its own saved learning history; pilot artifacts are not warm starts. Shared exact-request caching is retained and reported. The six/four arms are not independent model replications, and equal round counts are not equal compute.

All solver and engineering roles use the same relay-returned model ID `gpt-5.6-sol` at `https://vibeai.tech/v1`. Its upstream weights have not been independently verified. The model, provider, decoding settings, tool limits and training-ground-truth policy remain fixed across relevant arms. This differs from the original DeepSeek V3.1 solver and the MCE MiniMax M2.1 engineering agents. The current provider configuration does not supply a model seed, so seed 42 fixes data/protocol choices, not deterministic provider generations.

FiNER's source has 195 effective training rows after five train–val question overlaps were excluded; three within-training duplicates remain in the complete effective source. The actual 40-row selection is recorded below. Candidate prompts retain all 139 official labels. This small-data protocol differs from the original 200-row MCE study and the complete ACE benchmark. It cannot be directly compared to their headline scores.

## Exact selected IDs

Hashes in this section are SHA-256 of the ordered task/example IDs joined by newlines **with one trailing newline**. This convention is for auditing; the runner additionally hashes the complete experiment identity when freezing. Save explicit IDs in each run identity, not just the sampling seed.

FiNER train, 40 rows, shuffle seed 42:

```text
165 42 2 178 143 12 80 13 123 70 3 188 30 199 171 15 161 36 134 45
5 54 104 81 65 74 37 126 150 179 162 67 127 152 32 53 196 145 10 61
```

Train hash: `a74a16ed9433791fdd7ffe132b1742ba8f54eba422be461b41328c85390f5ed7`.

FiNER val, 20 rows, shuffle seed 43:

```text
35 67 30 32 0 14 51 71 62 87 25 40 26 42 92 1 75 27 74 9
```

Val hash: `e55b81bd12b75f4ee3d344a65366e957bd67e73ff3cc12bd96e66d26afe6d78a`.

FiNER IDs are split-local; a repeated numeric ID in train and val does not imply identical questions. The existing content-hash audit, rather than numeric-ID comparison, establishes the exclusion policy.

| AppWorld official split | Selected scenario IDs in order; each includes tasks `_1`, `_2`, `_3` | Tasks | Ordered task-ID hash |
| --- | --- | --- | --- |
| train | `afc0fce`, `76f2c72` | 6 | `af5b018b724fa7b7464dc834b35540e42d810f1230b9c362560f1df7c3381c42` |
| dev | `6c2c621`, `6bdbc26` | 6 | `9c0357061218bee739e2f544056e2e92d853b3e3a982cb1004b2619a9e683ecb` |
| test_normal | `3d9a636`, `32616b5`, `552869a` | 9 | `4bf08bc11ac35a739b8e956997ad3cc4ec9aea6ed3b5d255ae706862a5755c8b` |
| test_challenge | `b71318e`, `3f3c139`, `9aae7da` | 9 | `d76e115644a30e871200050010ccf5a684ed458dbc09a397159bcf61bd9bd4f0` |

The AppWorld official splits contain 30 train, 19 dev, 56 normal-test and 139 challenge-test scenarios; every audited official scenario has three tasks. Final coverage is therefore 3/56 normal scenarios and 3/139 challenge scenarios. Each split's SGC changes in 33.3 percentage-point increments. Report the two splits separately. Any equally weighted split mean must be labeled explicitly and is not a full-dataset micro-TGC.

## Implemented evaluation and audit support

The former subset/outcome gaps have been addressed in the inspected runner:

- Formal AppWorld run identities record the selected normal/challenge task-ID lists. Final evaluation reconstructs its selection from official IDs, compares it with the predeclared identity list and rejects disagreement. Selection groups entire scenarios; split membership is checked by the environment. The inspected locked IDs/counts yield exactly three complete scenarios per test split.
- Final-test entry requires a frozen formal identity and completed learning result. Identity, result and artifact digests are checked, as are current implementation hashes and data-source provenance. A cached final evaluation is returned only when its identity/artifact match. Tests do not modify contexts or select checkpoints.
- The cross-arm barrier is implemented by `scripts/run_study.py`: validate registered source/protocol/arms; complete all ten selections; freeze all ten; then start the fourteen final evaluations. A failed selection or freeze blocks all tests. Individual CLI gates enforce the frozen completed run, while the coordinator enforces the whole-study ordering. No frozen identity or final evaluation had been observed at the timestamped snapshot above.
- FiNER summaries now persist `per_example_scores` rows containing `{id, score, format_error}`. AppWorld persists `{id, score, steps}`; scenario IDs can be derived by removing the last underscore suffix. Aggregate metrics remain available. Metrics are stored under the run's `metrics/<split>/` directories, and final `evaluation_<split>.json` includes identity and artifact digests.
- Learner boundaries remain narrow: ACE validation returns only a finite scalar; MCE receives a scalar plus training rollouts only for train. Validation/test per-item outcomes belong to the evaluator/reporting boundary and are not optimizer feedback. No query, label, reference solution, raw answer or grader detail is needed in the score rows used for statistics.
- Revision 2 applies `compact_training_rollout` only at the AppWorld training boundary, identically for ACE and MCE. Its 65,536-byte limit counts the learner's serialized JSON UTF-8 representation. It removes trackers and duplicated assistant text, marks all clipped fields and preserves trajectory-step positions. Raw episodes and official scoring remain separate; FiNER's labels/predictions interface is unchanged. This lossy transformation may affect learning and is a disclosed implementation deviation, not a paper-exact feedback interface. Saved v2 ACE training records demonstrate the integrated path has executed; they do not establish a completed arm.
- `completion_events.jsonl` records successful completion events with purpose/run name, cache status, usage, latency, returned model and request digest. Metadata is thread-local for parallel FiNER evaluations. The SQLite ledger remains the authority for actual requests, failures and tokens. Events do not record every failed attempt, and cached-event usage describes the cached response rather than newly incurred usage. Exclude cache hits from actual-request/token totals.

Per-role billing tags and statistical analysis are not established merely by these recorders. Current purpose tags identify dataset/method/workspace; learner histories distinguish reflection, curation, meta/base stages at the logical-call level. Do not present exact billed tokens per role without reliable linkage. Successful-completion events do not persist the client's output-overage/reassessment flags; use ledger metadata and the registered policy to audit those cases. Hash final evaluation/analysis artifacts and verify exact aligned IDs/counts before producing tables or intervals. AppWorld episode reuse can avoid an entire rollout without emitting new completion events; event count alone is not algorithmic workload.

## Request budget audit

The user cancelled the former monetary limit. Prices remain unverified, so actual monetary cost is `null`, never zero. The cumulative request guard was explicitly increased from 300 to **2500**; `runs/limit_transition_20261123.json` records the transition with the existing **102 requests retained**. The shared SQLite history must not be cleared or reset. The 2500 count is an operational bound for this batch, not a guarantee that the full schedule finishes or an estimate of currency cost.

The **current revision 2** provider configuration permits at most two HTTP attempts for selected retryable statuses, uses a **60-second connect/TLS timeout and 180-second read timeout**, and **requests** `max_completion_tokens=4096`. In explicitly unpriced accounting it may accept complete measured output-only overages up to **16,384 reported completion tokens and 131,072 UTF-8 assistant-content bytes**. The byte bound is checked after receiving assistant content; it is not an HTTP-body/download bound. Neither the requested cap nor local acceptance bounds guarantees upstream generation size or billing. Transport failures do not automatically retry. Run limits, schema correction, MCE tool steps and AppWorld action limits remain bounded; failed/uncertain requests consume capacity even without usable responses.

Historically, v1 used 15-second connect/TLS timeout and initially 60-second read timeout (180 for recovery), with strict output-reservation rejection. A completed 5179-token response to a 4096-token request triggered its hold; a separate `max_tokens=64` probe returned 403 completion tokens. These retained incidents establish that relay cap compliance is unverified. Revision 2's explicit policy and reconciliation are recorded in `docs/PRETEST_REVISION_2.md` and `runs/diagnostics/revision2_reconciliation_20261123T152644Z.json`: 548 request rows and 29 uncertain rows were retained, and request/response rows were not rewritten.

Cache keys bind endpoint, payload and dataset/replicate namespace, not operational timeout or local acceptance policy. Every cached response is checked against the current policy. Eligible historical output-only incidents can be prospectively reassessed in usage-only mode without changing original metadata; tightened or disabled acceptance cannot inherit prior authorization. Source/provider identity changes are disclosed in the new run identities. Identical successful payload reuse does not create a new replicate or new actual-request cost.

### FiNER workload

Let `n=40`, `v=20`, `E=2`, `K=2`, and at most `B=8` base-agent engineering steps per MCE iteration. Before cache savings, schema repairs and provider retries:

- Base: `v` selection calls.
- ACE: `v + E(3n+v)`; the three training calls are Generator, Reflector and Curator.
- ACE without Reflector: `v + E(2n+v)`.
- ACE whole rewrite: ACE's call count, with potentially different prompt/output sizes.
- MCE: `v + K(2n+v+1+B)`; each iteration includes prior-best training, candidate training, validation, one meta call and bounded base steps.
- Fixed-skill MCE: the same, minus the second meta call.

| FiNER arm | Learning/selection logical completions | Final test | Total |
| --- | ---: | ---: | ---: |
| Base | 20 | 100 | 120 |
| ACE | 300 | 100 | 400 |
| MCE | 238 | 100 | 338 |
| ACE without Reflector | 220 | 100 | 320 |
| ACE whole rewrite | 300 | 100 | 400 |
| MCE fixed skill | 237 | 100 | 337 |
| **Six-arm total** | **1315** | **600** | **1915** |

These planning counts assume valid first-attempt ACE schemas and up to eight MCE base steps. Shared baseline predictions, repeated prior-best contexts and initially identical MCE/fixed-skill iterations can produce substantial cache savings. They are not 1915 guaranteed newly billed requests.

`max_learning_calls=200` caps engineering calls per FiNER arm, not all task solver/validation/test calls. Nominal ACE needs 160 engineering calls; two attempts per Reflector and Curator could require 320. The 200 guard deliberately prevents that extreme and may mark a run interrupted rather than finishing every item. With the current engineering caps, the six-arm FiNER workload can reach approximately 2075 calls before provider retries if all permitted repairs are used and all rounds still complete; that figure is also cache-free. An interrupted arm must not be silently treated as completed learning or bypass the formal freeze gate.

### AppWorld workload

Solver requests depend on trajectory length. Let `s` denote the average solver completions per task rollout; the hard action bound is 40. With 6 train/6 dev tasks, one ACE epoch and two MCE iterations:

| AppWorld arm | Learning task rollouts | Final task rollouts | Engineering completions |
| --- | ---: | ---: | ---: |
| ReAct | 6 | 18 | 0 |
| ReAct+ACE | `6+(6+6)=18` | 18 | 12 |
| ReAct+MCE | `6+2(6+6+6)=42` | 18 | at most 18 |
| ReAct+MCE fixed skill | 42 | 18 | at most 17 |
| **Four-arm total** | **108** | **72** | **at most 47** |

The following is the **historical v1 planning calculation**, made when the ledger held 102 prior requests. The logical schedule is unchanged, but this is not current remaining-capacity arithmetic: failed v1 work remains in the cumulative ledger and v2 can reuse exact successful payloads. Before cache savings and retries, that original calculation was:

```text
102 prior + 1915 FiNER + 47 AppWorld engineering + 180 × s AppWorld solver
= 2064 + 180 × s cumulative requests.
```

| Assumed average AppWorld solver steps | Historical cumulative planning total |
| ---: | ---: |
| 2 | 2424 |
| 3 | 2604 |
| 4 | 2784 |
| 6.33, the one-scenario baseline smoke average | approximately 3204 |
| 8 | 3504 |

In that historical calculation, without cache savings or retries, 2500 accommodated only about **2.42 average steps**. It was not a conservative completion guarantee. At the 40-step bound the original cache-free planning total was **9264**, before schema/provider retries. Current remaining capacity must instead be measured against the preserved live ledger and unfinished workload; neither historical number resets or subtracts away v1 overhead. The smoke average is evidence for risk, not a prediction that formal tasks must behave the same way.

Exact-request caches should reduce the actual count: common empty-context validation, MCE prior-best re-evaluations, shared first MCE/fixed-skill iterations, identical selected artifacts, and completed AppWorld episodes may be reused. That makes the 2500 bounded batch potentially practical, but the amount depends on learned contexts, selected checkpoints, API failures and trajectory lengths. Do not assert sufficiency before observing actual learning usage.

Keep 2500 as the explicit bounded batch and audit the remaining ledger capacity before starting optional remaining learning arms and before freezing. Reserve a documented final-evaluation allowance using observed train/dev steps with a margin; a statistical forecast is not the 40-step worst-case reserve. FiNER alone needs up to 600 additional uncached final completions, and AppWorld's four final arms need 72 trajectories. Cache reuse may lower those figures. If capacity is inadequate, record the limitation and any prospective limit/scope revision before test exposure. Never use preliminary test outcomes to decide which arm, scenario, budget or checkpoint to retain. Hitting the guard is an honest interruption, not permission to label missing tests successful.

Report actual requests/tokens and cache hits alongside logical task/engineering workload, learning time and test-time cost. Separate end-to-end wall time from provider latency, and learned-context bytes/files/bullets from solver action counts. Equal epochs/iterations do not match ACE and MCE optimization budgets.

## Registered statistical analysis before final tests

1. Report official mean FiNER per-example score, format errors, and the number of fully correct examples. FiNER scores may be fractional; do not replace their mean by `correct/count`. For AppWorld report TGC, SGC, raw completed-task/scenario counts and per-scenario outcomes separately on normal/challenge. Show effect differences in percentage points and exact evaluation denominators.
2. FiNER: align method rows by ID and use a paired bootstrap of score differences, 10,000 draws, analysis seed 20261123, percentile 95% intervals. The fixed test has 100 unique questions under the existing audit. The interval is conditional on one learned artifact and one set of model outputs.
3. AppWorld: use paired **scenario-cluster** bootstrap, keeping each scenario's three tasks together and stratifying normal/challenge. Recompute TGC/SGC per sample. With only three clusters per split, intervals are extremely weak, may be unstable or degenerate, and must be labeled descriptive/exploratory. Present per-scenario counts so this limitation is visible. Do not pretend 18 related tasks are 18 independent scenario observations.
4. Registry revision 2 fixes **MCE minus baseline** as the primary contrast. Treat its bootstrap interval and the secondary ACE/baseline, MCE/ACE and ablation comparisons as descriptive; no family-wise inferential multiplicity claim is registered. Do not select a more favorable primary comparison after seeing scores.
5. One learning seed is a scope limitation. It does not establish stability or learning-run variance. Bootstrap over fixed outcomes does not replace repeated learning runs. Shared cached answers are reuse, not independent model samples. Additional replicates would need predeclared seeds and independent cache namespaces.

The saved-result analyzer is `scripts/analyze_results.py`. Its synthetic software checks cover ID alignment, duplicate/missing IDs, zero differences for identical pairs, whole-scenario resampling, phase/cache accounting and interrupted-attempt overhead. These fixtures are software checks and never become benchmark observations. Real result files, analysis outputs and frozen identity/artifact provenance remain necessary; passing tests alone does not complete the experiment. The default outputs are JSON, CSV, a Chinese experiment report and figures from completed evaluations.

## Completion and reporting checks

- Each formal arm has its own newly locked identity, exact selected IDs, implementation/provider/data provenance and full candidate history. A configuration file or returned prior best is insufficient evidence that the run completed.
- Freeze only `status="complete"` runs. Budget stops, invalid outputs and failed iterations remain recorded. All artifacts and evaluation policy are fixed before the first final-test score is consulted.
- Test tasks, answers, trajectories and per-item scores never enter the optimizer, retrieval corpus, prompt tuning, stopping or checkpoint selection. ID-only sampling is distinct from reading task content.
- Final evaluation rows must match the frozen complete-scenario/test manifests across all compared arms. A partial run is labeled partial; missing examples are not silently dropped from paired analysis.
- The experiment report discloses sampled coverage, one seed, filtered/sampled FiNER training, substituted model/provider, unknown monetary cost, text-based ACE deduplication, bounded MCE tools, unequal learning compute and very small AppWorld samples. Pre-test revision 2 additionally discloses training-view clipping, unverified relay token caps and recovery/cache reuse; its evidence and acceptance rules are in `PRETEST_REVISION_2.md`.
- Final table entries stay PENDING until frozen evaluation evidence exists. Smoke validation, reference-solution environment checks and passing mechanism tests never fill final benchmark cells.

This scope can answer whether the implemented mechanisms run and how their selected contexts behave on a small fixed evaluation. It cannot promise improvement, reproduce the papers' headline scores, establish statistical stability or guarantee that 2500 requests complete every declared arm.
