"""OS clocks for accounting outside AppWorld's simulated task time.

AppWorld/freezegun patches time.time and time.monotonic while a task is open.
Linux clock_gettime remains real, so deadlines, latency and ledger timestamps
must use these helpers rather than the simulated task clocks.
"""
from __future__ import annotations

import time


def monotonic() -> float:
    return time.clock_gettime(time.CLOCK_MONOTONIC)


def epoch_time() -> float:
    return time.clock_gettime(time.CLOCK_REALTIME)
