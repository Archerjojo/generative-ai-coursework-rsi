# Pre-test revision 2: transport, relay accounting and training views

This revision is made before any final-test evaluation. The v1 registry and all its runs remain available. No test result, task instruction or label was used to choose the revision. Its triggers were failed development/selection requests and locally reproducible training-prompt overflow. This is a controlled implementation study with a protocol amendment, not an unchanged successful preregistration or exact original-paper reproduction.

## Evidence

1. The controlled wrapper captured ReadTimeout exceptions. Raising read timeout from 60 to 180 seconds allowed one previously blocked base-engineering call to return but did not eliminate all failures. Requests previously had a fixed 15-second connect/TLS timeout. The precise transport stage and underlying trigger are not established by the existing exceptions.
2. The relay returned a complete 5,179-token answer to a 4,096-token `max_completion_tokens` request. A single diagnostic `max_tokens=64` request returned 403 reported completion tokens and 691 UTF-8 content bytes, with finish_reason=stop. Both request rows, actual usage and the automatic holds are retained. A brief /models comparison found the direct unauthenticated path returned 401 while the environment-proxy path timed out; the experiment client already used direct connections. This comparison does not establish the reason for the experiment failures.
3. One 40-step AppWorld training rollout produced a 3,564,279-byte ACE reflection request, exceeding its 2,000,000-byte engineering-prompt guard. No reflector call was sent for this oversized request.

## Changes applied uniformly before selection is accepted

- All arms are revalidated under a new implementation identity. Scientific data IDs, seeds, learning rounds, selection, scoring, final-test subsets and requested model remain fixed. Previous partial best scores are not promoted. Matching normal request-cache entries can be reused; such reuse is reported and is not an independent repeat.
- Direct HTTPS connect/TLS timeout is configurable and set to 60 seconds; read timeout remains 180 seconds. The coordinator uses at most two concurrent selection processes. These are operational changes, not evidence that the network cause has been proved.
- In explicitly unpriced accounting only, a complete measured output over the requested token cap may be accepted up to a local acceptance limit of 16,384 reported completion tokens and 131,072 UTF-8 assistant-content bytes. The request still asks for 4,096 tokens. The relay's compliance is unverified: neither requested nor locally accepted size is a billing guarantee. Full actual usage remains recorded; monetary cost is null. Priced accounting, input-reservation bounds, request-count guards, truncation rejection and uncertain-request accounting retain their protections. Historical response metadata is never rewritten; old output-only incidents may be reassessed by the explicit new policy. The incident hold is released only after a timestamped SQLite backup and complete usage reconciliation, not by clearing history.
- A deterministic training-only view caps each AppWorld rollout at 65,536 serialized UTF-8 bytes for both ACE and MCE. It removes evaluator trackers and duplicated assistant text, retains bounded task/feedback/reference fields and action/observation excerpts, and records omissions. Complete original episodes remain saved. Solver inputs and final scoring are unchanged. This is an implementation deviation that may affect learning and must be disclosed.

## Acceptance

Mechanism tests must pass before the registry is updated. A source snapshot and both registry digests identify the change. Every canonical arm must complete under revision 2 before the freeze barrier unlocks any test. The 2,500 cumulative request guard and all prior requests remain in force; any later increase requires a separate recorded stage decision.
