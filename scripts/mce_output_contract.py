"""Explicit MCE-only response-format amendment, shared by both MCE variants."""

POLICY = 'concise-actions-v1'
OUTPUT_CONTRACT = (
    '\nBASE CONTEXT ENGINEER RESPONSE DISCIPLINE (concise-actions-v1):\n'
    'On each Base-agent turn return exactly one complete JSON object using the existing action schema. '
    'Keep writes concise and evidence-based. Avoid repeated sentences, repeated tag lists, and copying '
    'large unchanged sections merely to restate the current rules. Close all JSON strings and braces '
    'within the existing 4096-token response limit. Prefer a compact edit or a small separate resource '
    'file when appropriate; use finish if no further justified edit is needed. The complete artifact '
    'still has the same 12000-byte limit. These instructions add no new actions or tools and do not '
    'permit omitting training evidence or shortening the supplied history.\n'
)


def mce_task_spec(dataset, policy=None):
    task = f'{dataset}: improve the learning procedure using only training feedback and aggregate validation scores.'
    if policy is None:
        return task
    if policy != POLICY:
        raise ValueError('Unknown MCE response discipline policy')
    return task + OUTPUT_CONTRACT
