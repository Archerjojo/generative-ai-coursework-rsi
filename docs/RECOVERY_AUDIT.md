# Formal-selection recovery audit — revision 2

## Latest outcome: final replay exhausted (2026-11-24)

This section supersedes the historical execution snapshots below. Both final post-probe replays ended incomplete. FiNER ACE completed all 80 training items without an item failure; epoch 1 validation was 0.80, while epoch 2 validation raised `ProviderError`. The four concurrent validation calls each recorded `ReadTimeout` on both the initial transmission and the single allowed identical-payload replay. Its canonical result is `interrupted / validation_failed`; the retained initial score of 0.85 is not a completed selection. FiNER ACE whole rewrite completed 13 items and retained two failed items before `consecutive_failures`; its latest controlled diagnostics include both `ReadTimeout` and `ConnectTimeout`. It also remains interrupted.

Both canonical recovery records now have `transport_replay_count=3` and `post_probe_replay_count=1`. The extra replay was the final exception under `final_bounded_replay_after_network_probe_20261124`; no ordinary resume, additional archive replay, counter reset or checkpoint promotion is permitted. A completed short diagnostic does not establish sustained formal-request reliability. The immediate transport exceptions are established; their underlying cause remains unproven.

After both processes exited, the shared ledger contained **1715 requests: 1647 complete, 68 uncertain, 0 reserved**, with no hold and 785 requests left under the unchanged cumulative 2500-request guard. Compared with the six-probe snapshot (1658 requests), this final recovery added 45 completed and 12 uncertain requests. Known successful usage is 16,511,701 tokens; the 68 uncertain requests have unknown usage, and actual money remains `null`. The user's approximate CNY 20 spend is an observation, not a ledger-derived bill.

The study remains **8/10 completed selections, 0 frozen artifacts, 0/14 final evaluations**. No `STUDY_COMPLETED.json` exists. Registered implementation hashes still match; data, prompts, seeds and selection rules were not changed. The learning audit and result analysis were regenerated after execution stopped and correctly retain both interrupted arms and all fourteen pending tests. No further model requests were sent during this offline closeout. Final testing stays blocked until all ten selections genuinely complete and are frozen. Continuing requires new service conditions or a separately disclosed new execution revision; current failures and accounting must remain intact.

The offline outcome, evidence hashes, request-row digest and consistent post-replay SQLite backup are recorded in `runs/diagnostics/final_replay_outcome_20261124.json`. During closeout, `scripts/run_study.py` gained a read-only preflight before any worker is dispatched and before an individual selection starts: an exhausted attempt with terminal failure evidence is refused before a subprocess or API call. Complete selections and legitimately archived fresh attempts keep their existing behavior. Ten new preflight checks, eight recovery checks and three operational-retry checks passed; sixteen delivery checks also passed. This operational guard does not alter `src/rsi`, scientific configuration, saved results or the ledger. The project archive now includes `RESUME.md` so its continuation constraints accompany the preserved code and logs.

Current registry digest: `1b397eb60297c1ee7fd13492ad0e24be01092e7b766771031a9607e18b1af160`. Revision 2 was registered at 2026-11-23 15:26:44.459154 UTC, before any final test, with amendment `docs/PRETEST_REVISION_2.md`. It supersedes registry `027de1b0dadaa1a32adcce06579cd570658cab9589457502d96f4942851bb5a0` for the canonical formal run.

This document separates the v1 diagnostic snapshot around 15:18 UTC from the v2 execution snapshot at 15:32:20 UTC. The audit used local files only: no credential reads, network/model calls, source edits, ledger changes, checkpoint changes or formal-result changes. Current delivery is project and experiments; a paper, identity information and page count are not completion requirements.

## Historical conclusion at the initial revision 2 snapshot

Revision 2 is registered and executing. Both baselines completed under new identities; FiNER ACE and AppWorld ACE were active at the snapshot. All four launched identities matched the current implementation hashes, scientific protocol and normalized provider configuration. No `frozen.json` or `evaluation_test*.json` was present in the ten canonical workspaces. Complete v2 learning and final evaluation remain unverified.

The inspected implementation applies the same bounded AppWorld training view to ACE and MCE, keeps validation/test trajectories out of optimizer feedback, and preserves raw official evaluator data. The coordinator waits for all ten selections, freezes all ten artifacts, then starts tests. Reporting limitations remain shared-cache dependence, unequal computation, one learning run, a dev ceiling, and very small AppWorld test samples. This inspection found no actual source/provider drift or test exposure.

## Historical v1 failures

Three separate failures were observed; a longer read timeout alone could not resolve all three:

1. Controlled diagnostics captured intermittent `ProviderError: Transport failure (ReadTimeout)` on the relay path. They do not locate the failing network phase or establish a proxy, DNS, relay or upstream-model cause. Successful requests in the same period exclude continuous endpoint unreachability.
2. A completed relay response reported **5179 completion tokens despite requested `max_completion_tokens=4096`**, with `finish_reason="stop"`. The then-current accounting policy saved it and held the shared ledger. At that historical snapshot there were 547 requests against 2500, so the hold, not exhausted request capacity, blocked new requests. This is not the current ledger state.
3. AppWorld ACE's fourth training task generated a **3,564,279-byte local Reflector request**, above its 2,000,000-byte engineering-prompt guard, before any Reflector API request. Connectivity or hold reconciliation could not repair this prompt overflow.

All v1 canonical and MCE-recovery workspaces are archived under `runs/attempts/pre_revision2/`; exact mappings are in `runs/FORMAL_REGISTRY.json`. Original coordinator paths `runs/coordinator_logs/*_run_selection.log` are append logs and can contain both revisions. Interpret historical entries using their archived records. No v1 final test was run.

| Dataset / arm | Historical status and stop reason | Evidence and interpretation |
| --- | --- | --- |
| FiNER Base | complete / `baseline_evaluated` | Validation 0.85 |
| FiNER ACE | interrupted / `consecutive_failures` | Original coordinator: three failed items. Later recovery: two `ProviderError` records; `runs/formal_finer_ace_recovered.log` captured ReadTimeout |
| FiNER ACE without Reflector | interrupted / `consecutive_failures` | Twenty complete items, then items 20/21 failed. Original records do not establish their underlying cause |
| FiNER ACE whole rewrite | interrupted / `consecutive_failures` | Two `ProviderError` records; exact cause not established |
| FiNER MCE | interrupted / `iteration_limit` | Iteration 1 failed; iteration 2 completed at 0.90 train/val. Failed history prevents declaring complete |
| FiNER MCE fixed skill | interrupted / `validation_patience` | Both iterations failed; candidate files alone do not establish completed evaluation |
| AppWorld ReAct | complete / `baseline_evaluated` | Six dev tasks; TGC 1.0 |
| AppWorld ACE | interrupted / `budget_or_adapter_stop` | Three items complete; fourth stopped with `ACEStop` and reproduced prompt overflow |
| AppWorld MCE | interrupted / `validation_patience` | Both iterations failed |
| AppWorld MCE fixed skill | interrupted / `validation_patience` | Both iterations failed |

Failed iterations increment the stale counter, so `validation_patience` does not prove convergence here. The runner correctly classified those histories as interrupted. `iteration_limit` likewise does not prove every iteration succeeded.

`runs/attempts/pre_revision2/formal_finer_mce_retry1` contains one ReadTimeout and cached completed iteration 2; it remained interrupted. `runs/attempts/pre_revision2/formal_finer_mce_recovered` has two failed iterations with diagnostic evidence of transport and later usage-policy failures, not a demonstrated model-quality regression. V1 used connect/TLS timeout 15 seconds and initially read timeout 60 seconds, later 180 for recovery. Successful recovered calls lasted 65.58 and 112.38 seconds without establishing general recovery.

## Exact historical output-limit evidence

The authority is `runs/relay_usage.sqlite3`, completed request whose purpose is `finer:mce:formal_finer_mce_recovered:learning_and_validation`, provider ID `resp_0fd3cb0ff688691b016b04583a4e7887d1ae6cee5533beed94`.

- Reserved: 2026-11-23 15:13:58.027992 UTC.
- Requested output: 4096; reported completion: 5179, including 146 reasoning tokens.
- Reported prompt: 76085, below stored conservative bound 347991.
- Finish reason: `stop`; latency: 112.38 seconds; status: complete; historical `reservation_exceeded=true`.
- Diagnostic at 15:15:50.412404 UTC: `Provider-reported usage exceeded configured bound; accounting saved; recalibrate before continuing`.
- Historical hold: `Provider usage exceeded configured bound; reconcile before resuming`.

A separate compatibility probe requesting `max_tokens=64` returned 403 reported completion tokens and 691 UTF-8 assistant-content bytes, also with `finish_reason="stop"`. Compliance with either requested cap is unestablished. These records do not independently prove upstream model identity, token-meter accuracy or why the caps were exceeded. Unknown monetary cost remains `null`.

## Exact historical AppWorld prompt-size evidence

Evidence: `runs/attempts/pre_revision2/formal_appworld_ace/learning/epoch_001/item_00003/generator.json`, its `record.json`, and that workspace's `learning/manifest.json`. The raw generator file is 2,953,312 bytes. Reconstructed Reflector messages occupy 3,564,279 UTF-8 bytes; no `reflector_*.json` exists for that item. Engineering calls were 6/60, generator calls 4/10000, elapsed time about 536 seconds, excluding those respective limits as immediate causes.

Duplicated assistant text, long code/observations, evaluator trackers and JSON escaping inflate training feedback independently of the 24,000-byte learned-context cap. Read-only transformation of this actual failing episode yielded:

| Quantity | Original | Bounded training view |
| --- | ---: | ---: |
| Serialized rollout UTF-8 bytes | 2,953,214 | 65,469 |
| Reconstructed Reflector request UTF-8 bytes | 3,564,279 | 78,886 |
| Retained trajectory steps | 40 | 40 |

Every code string and `id/query/score/reference_solution/report` remained identical in this case; 38 observation fields received head/tail excerpts and omission metadata. Duplicate assistant text and trackers were removed. Seven helper checks covered input preservation, all-step retention, marked excerpts, structured reports, multibyte/escaping accounting, impossible budgets, and held-out rejection. These are software checks and a local failure reconstruction, not benchmark results.

## Revision 2 recovery actually applied

`runs/diagnostics/revision2_reconciliation_20261123T152644Z.json` records both reviewed output-only violations, retained 548 requests and 29 uncertain requests, and `request_rows_modified=false`. Its consistent backup is `runs/diagnostics/ledger_at_revision2_20261123T152644Z.sqlite3`; an earlier snapshot is `runs/diagnostics/ledger_before_reconciliation_20261123T151744Z.sqlite3`. The hold was reconciled under an explicit prospective usage-only policy, preserving old request/response rows.

Current provider settings request `max_completion_tokens=4096`, use direct connections (`trust_env_proxy=false`), connect/TLS timeout 60 seconds, read timeout 180 seconds, and at most two attempts for selected retryable HTTP statuses. Transport failures do not automatically retry. In explicitly unpriced mode, complete measured output-only overages can be accepted up to **16384 reported completion tokens and 131072 UTF-8 assistant-content bytes**. The byte bound is a post-response content acceptance bound, not an HTTP-body/download bound. Input bounds, truncation rejection, the 2500 cumulative request guard and priced-mode protections remain. Neither requested nor accepted size guarantees upstream generation size or billing.

Cache keys bind endpoint, actual payload and dataset/replicate namespace, rather than timeout or local acceptance policy. Every cache read is rechecked under current policy. Eligible historical output-only overages can be reassessed without rewriting old metadata; tightened or disabled policy does not inherit prior permission. This reuse is disclosed in `docs/PRETEST_REVISION_2.md`. Successful-completion events contain cache status, usage, model and timing but **do not currently persist the client's overage/reassessment flags**. Audit those through ledger metadata and the registered policy; event absence cannot establish that no overage was accepted.

Source snapshots are retained at `runs/implementation_snapshots/pre_recovery_v1_20261123` and `runs/implementation_snapshots/formal_revision2_20261123`. At 15:32:20 UTC, source hashes exactly matched revision 2. All four launched provider identities also matched after applying `ClientConfig` defaults and the dataset-specific cache namespace; direct comparison to the raw provider JSON would misleadingly report a difference.

## Training boundaries, fairness and final-test barrier

In `src/rsi/runner.py`, ACE `generate` rejects held-out splits and returns FiNER's existing label/prediction interface before AppWorld compression. AppWorld ACE receives `compact_training_rollout(..., max_bytes=65536)`. MCE uses raw trackers for scoring and appends the same compact optimizer view only when `split == "train"`. Validation/test output omits optimizer rollouts. Full original AppWorld episodes remain under each workspace's `episodes/`; compression changes learner evidence, not solver input or official scoring. This lossy view can affect learning and remains a disclosed deviation.

Actual v2 AppWorld ACE generator records for items 0–2 contained respectively 19505, 20540 and 19218 serialized rollout bytes, with 8, 8 and 6 steps. This demonstrates exercised integration on completed items. It does not establish completion of the historical failing task or the whole run.

All arms use the same solver, base prompt, tools and action limits. FiNER stays one-shot; AppWorld uses matched ReAct. Exact-payload empty-context calls can be shared across methods: this saves requests but creates dependence, not independent replication or equal computation. The first cache miss incurs a request; cache-hit token metadata is not new billed usage. Whole-episode reuse can skip an AppWorld rollout without new completion events. Report logical workload, actual incremental usage, historical overhead, cache reuse and wall time separately.

`scripts/run_study.py` checks registry implementation hashes, protocol digests and arms before dispatching at most two selection processes. Any failed/noncomplete selection blocks all tests. After all ten succeed it freezes all ten; any freeze failure also blocks tests. Individual CLI gates require a completed frozen formal run; the cross-arm barrier belongs to the coordinator. Freeze/evaluation verifies identity, result/artifact digests, implementation hashes and data provenance. No bypass or test exposure was observed.

## Executed v2 snapshot and reporting limits

Evidence: `runs/study_revision2.log`, canonical `experiment.json`/`result.json`, and `completion_events.jsonl`. At 15:32:20 UTC:

| Arm | Observed state | Successful events: cache hits / uncached |
| --- | --- | ---: |
| FiNER Base | Complete, validation 0.85 | 20 / 0 |
| AppWorld ReAct | Complete, dev TGC 1.0 | 34 / 0 |
| FiNER ACE | Active; no completed result yet | 21 / 34 |
| AppWorld ACE | Active; no completed result yet | 42 / 34 |
| Remaining six arms | Queued; no identity yet | — |

These events exclude failed attempts, pending requests and whole-episode reuse; they are not complete request-cost totals. Both baseline results explicitly have `final_test_completed=false`. Their cached predictions are not new independent experiments.

AppWorld reconstructs official `TestTracker` values and uses official `Metric.compute_metrics`; primary score is TGC/100. Report normal/challenge TGC and SGC separately. Each declared test split contains three complete scenarios/nine tasks: 3/56 normal and 3/139 challenge scenarios. SGC changes in 33.3 percentage-point increments. A three-cluster paired bootstrap is descriptive and can be unstable or degenerate. Six dev tasks already have baseline TGC 100%, so strict best-so-far ties may validly retain empty context. Do not replace samples or selection rules to force gains.

The next acceptance evidence is complete selection histories for every v2 arm, then all frozen identities and declared final evaluations. Successful probes, released holds, active processes, partial training items or returned prior bests alone do not establish that outcome.

## Revision 2 intermittent transport failures (16:04 UTC update)

The first revision2 selection pass recorded six additional controlled ReadTimeout diagnostics: five requests during FiNER MCE iteration2 candidate train evaluation, and one FiNER ACE epoch1 item38. Successful requests continued afterwards. An unauthenticated direct GET /v1/models returned HTTP401 in 0.478 seconds at approximately15:52UTC; this checks route reachability only and does not establish model-response reliability or the cause of the timeouts. No proxy/SSH/service changes were made.

The failed MCE iteration retained its generated skill/context and its prior complete iteration; the selected baseline is not a completed learning result. ACE continues its bounded pass, but any failed item also prevents completion. Existing --resume deliberately preserves terminal failed records; restarting the coordinator alone will not repair them.

`scripts/recover_transport_attempts.py` implements a bounded operational replay after the active coordinator exits. It makes a consistent request-ledger backup, moves the entire interrupted workspace intact to a timestamped archived path with file hashes, and links that path from canonical recovery.json. It copies no learner checkpoint, result or failure record back. Complete raw AppWorld episodes may be reused only through their existing task/context/protocol digest; all exact-payload response-cache reuse remains visible in accounting. It neither changes source/protocol/provider nor resets the cumulative ledger or request guard. At most two such transport replays per canonical arm are permitted; a different error or repeated exhaustion requires new diagnosis. Three targeted tests cover archive/ledger preservation, active-process refusal and bounded/nontransport refusal. At this update only the dry-run plan has been executed.

### First transport archive applied (2026-11-23 16:43:40 UTC)

Four completed-but-interrupted selection attempts were moved intact under `runs/attempts/revision2_transport_20261123T164340Z/`, and the full hash manifest was written to `runs/diagnostics/transport_replay_20261123T164340Z.json`. The consistent backup contains1349 complete/39uncertain/1reserved rows; the one pending row belonged to the unrelated still-active rewrite selection. No request row or locked configuration was edited.

Operational scheduling was refined to use the idle second selection slot. `--allow-other-selections` requires terminal interrupted outcomes already collected in the old coordinator log, no target writer, and no freeze/evaluation process. The old coordinator's already-collected failures keep its test barrier closed; one sequential recovery lane plus one existing rewrite lane preserve the two-selection maximum. No learner checkpoint/result is copied; complete AppWorld raw episodes retain their existing digest validation. A fourth targeted check covers refusal until the terminal outcome is collected. After all selections complete, the main coordinator must be rerun to revalidate all ten before any freeze/test.

### Bounded same-payload operational retry (17:10 UTC)

Repeated ReadTimeouts recurred despite the180-second read timeout, including the first FiNER ACE replay. The unmodified client still records transport errors as uncertain and does not retry them itself. The operational `scripts/diagnose_cli.py` wrapper now logs that controlled error and, only for a transport error and configured max_attempts>=2, calls the identical client request once more. No other error is retried by this wrapper. Both attempts use the same cumulative ledger, payload and source/protocol; token and monetary usage of a lost response remain unknown. Three tests cover identical payload, at-most-one replay, and immediate propagation of other errors.

This operational change was recorded before any final test in `runs/OPERATIONAL_POLICY.json` and `OPERATIONAL_AMENDMENTS.json`, with exact before/after wrapper copies under `runs/operational_revisions/transport_retry_20261123/`. Previously running processes retain their loaded wrapper. Therefore the operational retry policy differs between earlier and newly launched attempts; report this as a reliability amendment and retain earlier overhead, rather than claiming identical realized infrastructure histories.

The old rewrite selection already had failed records and could not pass completion. Its exact local Python PID3645704, owner and command/workspace were verified; SIGINT stopped that experiment only. The one captured pending reservation was changed to uncertain after process exit using the ledger's normal failure transition; its row and reservation were retained. This is distinct from changing completed rows or deleting an unknown request. Evidence is `runs/diagnostics/rewrite_operational_restart_20261123.json`. No app-server, SSH, proxy or remote service changed. The exact interrupted workspace and the failed first FiNER ACE replay were archived under `runs/attempts/revision2_transport_20261123T171009Z/`. Their pre-replay backup contains1562 complete/43uncertain rows.

A fresh main coordinator uses the bounded wrapper, revalidates completed arms and retains the all-arm barrier. It must finish every selection and freeze all artifacts before final tests.

## Continuation diagnostics and per-arm recovery selection (2026-11-24)

The user resumed the project. The canonical registry, protocol digests and locked `src/rsi` hashes still matched revision 2. No final artifact was frozen, and no test split was opened.

Unauthenticated `GET /v1/models` returned HTTP401 on both direct and environment-proxy paths at 2026-11-24 03:37 UTC. A single short authenticated completion on the direct configured client returned the expected response, `actual_model=gpt-5.6-sol`, and reported 15 tokens. The money field remains unknown. This established reachability for those probes only. Subsequent formal training requests still produced `ReadTimeout`, so the probe does not demonstrate that longer learning calls are reliable. The cause remains unlocated; no proxy, DNS, SSH or host-service setting was changed.

`recover_transport_attempts.py` originally walked every preregistered arm in order and raised on the exhausted ACE arm before it could plan the rewrite arm's still-eligible recovery. It now accepts `--only dataset:method`. This narrows candidate inspection and archival while preserving all existing per-arm preconditions, hash checks, evidence retention and the two-replay ceiling. Six targeted recovery tests and the full local suite passed.

Only `finer:ace_rewrite` was selected. Its first interrupted workspace was moved intact to `runs/attempts/revision2_transport_20261124T034352Z/formal_finer_ace_rewrite`; a consistent SQLite backup was saved before replay. The new attempt matched revision2 source, provider and scientific protocol, then stopped at two consecutive training-item `ProviderError` records with controlled `ReadTimeout` diagnostics. The canonical result remains interrupted with retained baseline score 0.85; this is not a completed selection. Replay count is now 2/2. All request rows remain, including four newly uncertain formal requests. The request ledger is 1596 complete, 56 uncertain, 0 reserved (1652 total); no hold; 2500 cumulative request limit; monetary cost unknown.

FiNER ACE remains interrupted with 72 complete items and one failed item at epoch 2 / item 30. Its two transport archives are exhausted. The exact payload's last wrapper execution used its one allowed replay and both transport attempts failed. No further retry was made. Overall state remains 8/10 complete selections, 0/14 final evaluations, and 0 frozen arms. Updated interim learning and result reports are generated, but neither constitutes final study completion. Timestamped details and a status snapshot are in `runs/diagnostics/continuation_20261124.json`.

### Final bounded FiNER replay after successful health probes (2026-11-24)

After the two per-arm replay limits had been reached, the user authorized continuing the study. A new six-call, uncached diagnostic using the registered relay/model completed 6/6, including a 32 KiB input and a valid 547-token JSON generation; evidence is `runs/diagnostics/network_probe_20261124.json`. This demonstrates reachability at that time, not sustained provider reliability. The user estimated current spend at approximately CNY 20 and said it remained acceptable; actual pricing and ledger money remain unknown.

The amendment `final_bounded_replay_after_network_probe_20261124` allows **exactly one additional archival replay each** for `finer:ace` and `finer:ace_rewrite`. Their historical `transport_replay_count=2` is retained and incremented to 3; `post_probe_replay_count=1` separately identifies this exception. No other arm qualifies, and each scoped arm is permanently exhausted after this attempt whether it succeeds or fails. The existing wrapper's single identical-payload retry remains unchanged. The global 2500-request cap is not reset, no ledger rows are removed, uncertain usage remains unknown, and the revision2 scientific protocol/source/data/seeds/selection rule are unchanged. The all-ten selection/freeze barrier before all fourteen tests remains in force.
