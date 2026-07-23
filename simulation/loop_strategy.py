"""Optional loop planning helpers for ASC race-day simulations.

Date: 2026-06-20
Author: Midnight Sun Team #24 - MSXVI
Group: Strategy_XVI
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect

import numpy as np

if __package__:
    from .route import OptionalLoop, interval_grade_angles
    from .simulation import (
        VehicleParams,
        power_components,
    )
else:  # pragma: no cover - supports running from simulation/
    from route import OptionalLoop, interval_grade_angles
    from simulation import (
        VehicleParams,
        power_components,
    )


@dataclass(frozen=True)
class LoopAction:
    """A completed optional loop selected by the v1 planner."""

    loop_id: str
    loop_name: str
    loop_kind: str
    distance_m: float
    duration_s: float
    hold_s: float
    speed_mps: float
    drive_final_soc_J: float
    final_soc_J: float


@dataclass(frozen=True)
class LoopStrategyResult:
    """Summary of valid completed optional loops."""

    actions: list[LoopAction]
    official_distance_m: float
    elapsed_s: float
    final_soc_J: float
    rejected_reasons: list[str]


def choose_loop_strategy(
    loops: list[OptionalLoop],
    remaining_time_s: float,
    starting_soc_J: float,
    min_soc_J: float,
    average_speed_mps: float,
    loop_hold_s: float,
    clock_start_s: float,
    latest_loop_start_s: float,
    ghi_fn,
    params: VehicleParams,
    loop_close_s: float | None = None,
    hold_charge_fn=None,
) -> LoopStrategyResult:
    """Greedily choose fully completed loops under time and SOC constraints.

    The v1 strategy is intentionally explicit: repeatedly choose the feasible
    loop with the best distance per elapsed second, including the post-loop hold.
    ``ghi_fn`` receives loop midpoint distance and midpoint clock time. Legacy
    clock-only callbacks remain supported. Partial loops never count.
    """
    actions: list[LoopAction] = []
    rejected: list[str] = []
    elapsed_s = 0.0
    soc_J = float(starting_soc_J)

    if not np.isfinite(soc_J) or not 0.0 <= soc_J <= params.bat_max_energy:
        raise ValueError("Starting loop SOC must be within battery capacity.")
    if not np.isfinite(min_soc_J) or not 0.0 <= min_soc_J <= params.bat_max_energy:
        raise ValueError("Minimum loop SOC must be within battery capacity.")
    if soc_J < min_soc_J:
        return LoopStrategyResult(
            [],
            0.0,
            0.0,
            soc_J,
            ["No loops: starting SOC is below the minimum reserve"],
        )

    if not loops:
        return LoopStrategyResult([], 0.0, 0.0, starting_soc_J, [])

    while True:
        if clock_start_s + elapsed_s >= latest_loop_start_s:
            rejected.append(
                "No more loops: loop starts are in the end-of-day grace period"
            )
            break

        feasible = []
        for loop in loops:
            min_speed = loop.min_speed_mps or average_speed_mps
            speed_mps = max(average_speed_mps, min_speed)
            duration_s = loop.distance_m / speed_mps if speed_mps > 0 else float("inf")
            total_elapsed_s = duration_s + loop_hold_s
            loop_start_s = clock_start_s + elapsed_s
            loop_finish_s = loop_start_s + duration_s
            if loop_close_s is not None and loop_finish_s > loop_close_s:
                rejected.append(f"{loop.name}: loop would finish after close time")
                continue
            if elapsed_s + total_elapsed_s > remaining_time_s:
                rejected.append(f"{loop.name}: insufficient remaining time")
                continue
            soc_trace_J = _loop_soc_trace(
                loop,
                speed_mps,
                clock_start_s + elapsed_s,
                ghi_fn,
                params,
                starting_soc_J=soc_J,
            )
            if np.min(soc_trace_J) < min_soc_J:
                rejected.append(f"{loop.name}: insufficient SOC")
                continue
            drive_final_soc_J = float(soc_trace_J[-1])
            final_soc_J = drive_final_soc_J
            if hold_charge_fn is not None and loop_hold_s > 0.0:
                final_soc_J = float(
                    hold_charge_fn(final_soc_J, loop_finish_s, loop_hold_s)
                )
                if not np.isfinite(final_soc_J):
                    raise ValueError("Loop hold charging returned a non-finite SOC.")
                final_soc_J = min(final_soc_J, params.bat_max_energy)
                if final_soc_J < min_soc_J:
                    rejected.append(f"{loop.name}: insufficient SOC after loop hold")
                    continue
            feasible.append(
                (
                    loop.distance_m / total_elapsed_s,
                    loop,
                    duration_s,
                    drive_final_soc_J,
                    final_soc_J,
                )
            )

        if not feasible:
            break

        _, loop, duration_s, drive_final_soc_J, final_soc_J = max(
            feasible, key=lambda item: item[0]
        )
        elapsed_s += duration_s + loop_hold_s
        soc_J = final_soc_J
        actions.append(
            LoopAction(
                loop_id=loop.id,
                loop_name=loop.name,
                loop_kind=loop.kind,
                distance_m=loop.distance_m,
                duration_s=duration_s,
                hold_s=loop_hold_s,
                speed_mps=max(
                    average_speed_mps, loop.min_speed_mps or average_speed_mps
                ),
                drive_final_soc_J=drive_final_soc_J,
                final_soc_J=soc_J,
            )
        )

    return LoopStrategyResult(
        actions=actions,
        official_distance_m=sum(action.distance_m for action in actions),
        elapsed_s=elapsed_s,
        final_soc_J=soc_J,
        rejected_reasons=rejected,
    )


def estimate_loop_energy(
    loop: OptionalLoop,
    speed_mps: float,
    clock_start_s: float,
    ghi_fn,
    params: VehicleParams,
) -> float:
    """Estimate unconstrained net loop energy draw at a constant speed.

    This scalar is useful for energy reporting. Loop feasibility uses a
    segment-by-segment battery trace so a temporary reserve violation or charge
    curtailed at full capacity cannot be hidden by the final net energy.
    """
    segment_time, p_net = _loop_power_profile(
        loop, speed_mps, clock_start_s, ghi_fn, params
    )
    return float(np.sum(p_net * segment_time))


def _loop_power_profile(
    loop: OptionalLoop,
    speed_mps: float,
    clock_start_s: float,
    ghi_fn,
    params: VehicleParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Return segment durations and net battery power for one loop."""
    track = loop.track
    if track.total_distance_m <= 0.0:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)

    segment_dist = np.diff(track.distance_m)
    segment_time = segment_dist / max(speed_mps, 1e-9)
    interval_start_s = np.concatenate(([0.0], np.cumsum(segment_time[:-1])))
    clock_s = clock_start_s + interval_start_s + 0.5 * segment_time
    midpoint_distance_m = track.distance_m[:-1] + 0.5 * segment_dist
    ghi = _call_ghi_fn(ghi_fn, loop, midpoint_distance_m, clock_s)
    v = np.full(len(segment_dist), speed_mps, dtype=float)
    theta_rad = np.deg2rad(
        interval_grade_angles(
            track.distance_m[:-1],
            track.distance_m[1:],
            track.distance_m,
            track.elevation_m,
        )
    )

    p_net = power_components(v, theta_rad, ghi, params)["P_net_W"]
    return segment_time, p_net


def _call_ghi_fn(
    ghi_fn,
    loop: OptionalLoop,
    distance_m: np.ndarray,
    clock_s: np.ndarray,
) -> np.ndarray:
    """Call loop/route/time GHI, preserving older callback signatures."""
    try:
        signature = inspect.signature(ghi_fn)
    except (TypeError, ValueError):
        signature = None

    if signature is not None:
        try:
            signature.bind(loop, distance_m, clock_s)
        except TypeError:
            try:
                signature.bind(distance_m, clock_s)
            except TypeError:
                return np.asarray(ghi_fn(clock_s), dtype=float)
            return np.asarray(ghi_fn(distance_m, clock_s), dtype=float)
        return np.asarray(ghi_fn(loop, distance_m, clock_s), dtype=float)

    try:
        return np.asarray(ghi_fn(loop, distance_m, clock_s), dtype=float)
    except TypeError as three_arg_error:
        try:
            return np.asarray(ghi_fn(distance_m, clock_s), dtype=float)
        except TypeError:
            try:
                return np.asarray(ghi_fn(clock_s), dtype=float)
            except TypeError:
                raise three_arg_error


def _loop_soc_trace(
    loop: OptionalLoop,
    speed_mps: float,
    clock_start_s: float,
    ghi_fn,
    params: VehicleParams,
    starting_soc_J: float,
) -> np.ndarray:
    """Integrate loop SOC with charge curtailment at every route segment."""
    segment_time, p_net = _loop_power_profile(
        loop, speed_mps, clock_start_s, ghi_fn, params
    )
    soc_trace_J = np.empty(len(segment_time) + 1, dtype=float)
    soc_trace_J[0] = starting_soc_J
    for idx, (duration_s, net_power_W) in enumerate(zip(segment_time, p_net)):
        next_soc_J = soc_trace_J[idx] - net_power_W * duration_s
        soc_trace_J[idx + 1] = min(next_soc_J, params.bat_max_energy)
    return soc_trace_J
