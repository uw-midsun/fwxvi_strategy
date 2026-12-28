from __future__ import annotations

import numpy as np

from fsgp.config import reference_car
from fsgp.lap import theory
from fsgp.lap.phases import PhaseSegment, segments

CAR = reference_car()
CAR_NO_REGEN = reference_car(regen_efficiency=0.0)
LAM = 511.58
V = theory.hold_speed(CAR, LAM)
U = theory.regen_hold_speed(CAR, LAM)
BUFFER = 2000.0


def speed_at(sol, x_m: float) -> float:
    return float(np.interp(x_m, sol.distance_m, sol.speed_mps))


def longest(sol, kinds: str | tuple[str, ...]) -> PhaseSegment:
    kinds = (kinds,) if isinstance(kinds, str) else kinds
    segs = [s for s in segments(sol) if s.kind in kinds]
    return max(segs, key=lambda s: s.length_m)


def first_start(sol, kinds, after_m=-np.inf, before_m=np.inf) -> float:
    kinds = (kinds,) if isinstance(kinds, str) else kinds
    for s in segments(sol):
        if s.kind in kinds and after_m <= s.start_m < before_m:
            return s.start_m
    raise LookupError(kinds)


def last_end(sol, kinds, after_m=-np.inf, before_m=np.inf) -> float:
    kinds = (kinds,) if isinstance(kinds, str) else kinds
    ends = [
        s.end_m
        for s in segments(sol)
        if s.kind in kinds and after_m < s.end_m <= before_m
    ]
    if not ends:
        raise LookupError(kinds)
    return max(ends)


def kinds_between(sol, start_m: float, end_m: float) -> set[str]:
    return {s.kind for s in segments(sol) if s.end_m > start_m and s.start_m < end_m}
