"""Paired bootstrap procedures identical to the ones behind the paper's tables.

``finer_interval`` reproduces ``scripts/analyze_local_results.py:paired_interval``
(FiNER branch: per-item resampling, 10,000 repeats, linear percentile
interpolation). ``appworld_interval`` reproduces
``experiments/appworld_formal_retrain/summarize_results.py:scenario_bootstrap_ci``
(whole-scenario resampling, 20,000 repeats). Both use seed 20261123. The copies
avoid importing those scripts' module-level side effects; tests/test_rv_ace.py
checks that the numbers agree with the originals.
"""
from __future__ import annotations

import math
import random
import statistics
from typing import Mapping, Sequence

SEED = 20261123


def _quantile(values: Sequence[float], q: float) -> float:
    values = sorted(values)
    index = (len(values) - 1) * q
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def finer_interval(base: Mapping[str, float], changed: Mapping[str, float], *,
                   repeats: int = 10_000, seed: int = SEED) -> dict:
    """changed - base, in percentage points, resampling items."""
    if not base or set(base) != set(changed):
        raise ValueError("Paired IDs differ or are empty")
    differences = [changed[key] - base[key] for key in sorted(base)]
    size, rng = len(differences), random.Random(seed)
    samples = []
    for _ in range(repeats):
        indices = [rng.randrange(size) for _ in range(size)]
        samples.append(statistics.fmean(differences[index] for index in indices) * 100)
    return {"units": size, "resampling_unit": "example", "repeats": repeats, "seed": seed,
            "delta_pp": statistics.fmean(differences) * 100,
            "ci_low_pp": _quantile(samples, .025), "ci_high_pp": _quantile(samples, .975),
            "improved": sum(changed[k] > base[k] for k in base),
            "regressed": sum(changed[k] < base[k] for k in base)}


def appworld_interval(scores_a: Mapping[str, float], scores_b: Mapping[str, float],
                      task_ids: Sequence[str], *, n_boot: int = 20_000, seed: int = SEED) -> dict:
    """B - A for TGC and SGC, resampling whole three-task scenarios."""
    groups: dict[str, list[str]] = {}
    for tid in task_ids:
        groups.setdefault(tid.rsplit("_", 1)[0], []).append(tid)
    scen_keys = sorted(groups)
    n_scen = len(scen_keys)
    tgc_diffs, sgc_diffs = [], []
    for key in scen_keys:
        tids = groups[key]
        t_a = sum(scores_a[t] for t in tids) / len(tids) * 100.0
        t_b = sum(scores_b[t] for t in tids) / len(tids) * 100.0
        s_a = 100.0 if all(scores_a[t] > 0.5 for t in tids) else 0.0
        s_b = 100.0 if all(scores_b[t] > 0.5 for t in tids) else 0.0
        tgc_diffs.append(t_b - t_a)
        sgc_diffs.append(s_b - s_a)
    rng = random.Random(seed)
    tgc_samples, sgc_samples = [], []
    for _ in range(n_boot):
        idx = [rng.randrange(n_scen) for _ in range(n_scen)]
        tgc_samples.append(sum(tgc_diffs[i] for i in idx) / n_scen)
        sgc_samples.append(sum(sgc_diffs[i] for i in idx) / n_scen)
    tgc_samples.sort()
    sgc_samples.sort()
    lo, hi = int(0.025 * n_boot), int(0.975 * n_boot)
    return {"scenarios": n_scen, "tasks": len(task_ids), "repeats": n_boot, "seed": seed,
            "improved": sum(scores_b[t] > scores_a[t] for t in task_ids),
            "regressed": sum(scores_b[t] < scores_a[t] for t in task_ids),
            "tgc_diff_pp": sum(tgc_diffs) / n_scen, "tgc_95ci_pp": [tgc_samples[lo], tgc_samples[hi]],
            "sgc_diff_pp": sum(sgc_diffs) / n_scen, "sgc_95ci_pp": [sgc_samples[lo], sgc_samples[hi]]}
