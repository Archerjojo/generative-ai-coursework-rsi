# FiNER data and evaluation protocol

The source is [`metaevo-ai/mce-artifact`](https://github.com/metaevo-ai/mce-artifact/tree/c63300daef93404e22e2569b3d08e72843e7123b),
pinned to commit `c63300daef93404e22e2569b3d08e72843e7123b`.
Preparation preserves the exact original bytes of
`env/finer/data/{train,val,test}.jsonl`, `env/finer/finer_environment.py`, and
`env/finer/finer_context.py`. No source examples or candidate labels are rewritten.

## Original data and clean training protocol

The official subset has **200 training, 100 validation, and 100 test rows**.
A question-identity check, using SHA-256 of whitespace-normalized question text
without consulting target values, finds:

| Split or overlap | Count |
| --- | ---: |
| Original train rows / unique questions | 200 / 197 |
| Extra duplicate train rows | 3 |
| Validation rows / unique questions | 100 / 100 |
| Test rows / unique questions | 100 / 100 |
| Unique question overlap: train / validation | 5 |
| Unique question overlap: train / test | 0 |
| Unique question overlap: validation / test | 0 |

To prevent validation questions from appearing in learning, the main protocol
uses **195 effective training rows**, excluding original zero-based training
IDs **43, 79, 137, 158, and 181**. These exclusions are recorded in
`manifest.json` as `train_excluded_ids_for_validation_overlap`.
`load_examples(..., 'train')` applies the exclusion **before** a requested
`limit` and preserves the original row IDs. Within-training duplicates are
reported and retained; they are not an additional hidden filtering rule.
Validation and test keep the original 100 rows each. This clean training subset
is an explicit departure from the literal 200-row upstream training run, and
results must be described as the clean-split protocol rather than an exact
replication of that data protocol.

The manifest records raw counts, unique-question counts, extra duplicate rows,
unique question overlaps for each split pair, the excluded train IDs, and
`effective_train_count`. Preparation outputs only counts, hashes, and these
training IDs; it never prints test questions or answers. Source data remains
unchanged on disk, so raw source provenance and the effective learning set are
both reviewable.

## Preparation and provenance

From the project root:

```bash
python scripts/prepare_finer.py --output data/finer
```

For an already downloaded pinned checkout or a flat five-file source cache:

```bash
python scripts/prepare_finer.py --source-dir data/finer/_source --output data/finer
```

The downloader sets `requests.Session.trust_env = False`. After two raw-download
failures in total it switches to the tarball at the same commit. It reads only
explicitly named tar members and never extracts archive paths. No model or
paid API call is involved.

`manifest.json` also records each file's SHA-256, byte count, source path, and
the acquisition mode. Runtime split loading checks the data hash, context-source
hash, pinned revision, and row count; training also requires a valid exclusion
list and consistent effective count. The manifest detects later file changes.
Local-source mode relies on the caller obtaining its cache from the stated
commit: these hashes are generated from the cached bytes, not independently
signed upstream checksums.

Official JSONL fields are **`question` and `target`**. `load_examples` maps them
to `query` and `label`. `FINER_CONTEXT` is read as an AST string literal without
importing or executing upstream Python. The full candidate inventory is
preserved: upstream lists 139 XBRL tags, while this experiment's subset targets
12 debt-related labels. The solver is not given a reduced 12-label inventory.

## Solver and official score

All methods use one solver completion per example. The original `env/base.py`
one-shot template is sent as a **single user message**, containing the task
context, learned instructional context, and question. It requests string fields
`reasoning` and `final_answer` in JSON. Parsing accepts the official envelope
forms: a JSON code block, raw JSON, or the upstream-style limited nested-object
regex fallback. The adapter does not repair or retry a malformed answer. An
unparseable response receives zero and increments `format_errors`. Training
rollouts retain raw responses and reasoning for feedback.

Only `final_answer` enters scoring. The scorer splits the complete answer and
target on commas, lowercases and strips each token, truncates excess predictions,
and pads missing predictions with empty strings. Per-example score is the
fraction of target tokens that match; dataset score is the mean of these
per-example scores, not micro-accuracy over all target tokens. Explanations or
LaTeX boxes are not silently stripped from the answer.

Upstream uses `eval` for numeric normalization. This implementation substitutes
`ast.literal_eval`, keeping the same target-first try block and prediction
dollar/comma removal. Ordinary XBRL labels and literal data retain the original
behavior. Nonliteral Python expressions such as `1+1` are deliberately not
evaluated and do not equal the literal `2`. No model-produced code is executed
by the scorer. This is a documented safety adaptation, not a claim of identical
behavior on arbitrary Python expressions.

## Split isolation and interfaces

- Training may generate labelled learning rollouts for ACE/MCE.
- Validation selects checkpoints and returns aggregate statistics only: no
  questions, labels, responses, reasoning, or individual scores are returned.
- Test loading and evaluation each require `allow_test=True`. Context and skill
  selection must be frozen before final test evaluation.
- `generate_rollout` rejects non-training examples; `evaluate` rejects split
  mismatches before any model call. A context function receives only the query.

These guards prevent accidental misuse; they are not a security boundary against
code that reads dataset files directly. The runner must keep held-out examples
out of optimizer inputs and avoid disclosing labels in logs.

```python
FinerExample(id: str, query: str, label: str,
             split: str = 'train', context: str = '')
load_examples(data_root, split, limit=None, allow_test=False)
solver_messages(example, context='')
parse_model_output(raw)          # reasoning/final_answer dict, or None
parse_prediction(final_answer)  # comma-separated normalized tokens
score_prediction(final_answer, label)  # float in [0, 1]
generate_rollout(example, context, complete, model)
evaluate(examples, context, complete, model, *, split, allow_test=False)
```

`context` accepts a string or `Callable[[str], str]`.
`complete(model=..., messages=...)` returns text. The adapter imports no API
client, reads no keys, and initiates no network requests itself. Training rollout
fields are `id`, `query`, `label`, `split`, `raw`, `messages`, `reasoning`,
`prediction`, `format_error`, and numeric `score`. Every evaluation returns
`split`, `count`, `correct` (full-score example count), `score_sum`,
`format_errors`, and `score`; training alone adds `rollouts`.

`tests/test_finer.py` uses synthetic fixtures to verify scoring, parsing without
retries, query-only context calls, prompt/gold isolation, aggregate-only
validation, test gates, integrity checks, duplicate/overlap reporting, and
filter-before-limit with preserved source IDs. It makes no model calls and
does not inspect test-set contents.
