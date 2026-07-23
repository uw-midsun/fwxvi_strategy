"""ASC tour-day planning helpers.

Date: 2026-06-23
Author: Midnight Sun Team #24 - MSXVI
Group: Strategy_XVI
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

if __package__:
    from .config import SimConfig
    from .loop_strategy import LoopStrategyResult, choose_loop_strategy
    from .route import (
        AscRoute,
        RouteStop,
        RouteSlice,
        interval_grade_angles,
        seconds_to_time,
        time_to_seconds,
    )
    from .simulation import (
        SimResult,
        VehicleParams,
        simulate,
        solar_power,
        wh_from_joules,
    )
else:  # pragma: no cover - supports running from simulation/
    from config import SimConfig
    from loop_strategy import LoopStrategyResult, choose_loop_strategy
    from route import (
        AscRoute,
        RouteStop,
        RouteSlice,
        interval_grade_angles,
        seconds_to_time,
        time_to_seconds,
    )
    from simulation import (
        SimResult,
        VehicleParams,
        simulate,
        solar_power,
        wh_from_joules,
    )


class IrradianceProvider(Protocol):
    """Route- and day-aware irradiance source used by the tour planner."""

    def ghi(
        self,
        distance_m: np.ndarray | float,
        clock_s: np.ndarray | float,
        day: np.ndarray | int = 1,
    ) -> np.ndarray | float:
        """Return GHI in W/m^2 at route distance, local clock time, and day."""

    def ghi_at_coordinates(
        self,
        latitude: np.ndarray | float,
        longitude: np.ndarray | float,
        clock_s: np.ndarray | float,
        day: np.ndarray | int = 1,
    ) -> np.ndarray | float:
        """Return GHI at geographic coordinates for off-route loops."""


@dataclass(frozen=True)
class CheckpointDecision:
    """A route-control stop decision recorded by the tour planner."""

    day: int
    stop_id: str
    stop_name: str
    stop_kind: str
    arrival_clock_s: float
    release_clock_s: float
    route_distance_m: float
    soc_J: float
    loops_available: int
    loop_strategy: LoopStrategyResult | None
    recommendation: str


@dataclass(frozen=True)
class OvernightStop:
    """A proposed end-of-day stop and corrected next morning start."""

    day: int
    route_distance_m: float
    actual_stop_clock_s: float
    official_stop_clock_s: float
    next_start_clock_s: float
    remaining_hold_s: float
    label: str
    reason: str


@dataclass(frozen=True)
class TourPlan:
    """High-level ASC tour simulation summary."""

    completed_base_route: bool
    base_distance_m: float
    official_distance_m: float
    loop_distance_m: float
    final_soc_J: float
    final_day: int
    final_clock_s: float
    endpoint_label: str
    checkpoint_decisions: list[CheckpointDecision] = field(default_factory=list)
    overnight_stops: list[OvernightStop] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class _PlannerState:
    day: int
    clock_s: float
    base_distance_m: float
    official_distance_m: float
    soc_J: float
    pending_hold_s: float = 0.0


def plan_full_tour(
    route: AscRoute,
    config: SimConfig,
    irradiance: IrradianceProvider,
    params: VehicleParams | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> SimResult:
    """Simulate a regulation-aware full ASC base-route plan.

    This planner uses a single configurable cruising speed. It models base-route
    progress, mandatory holds, valid optional loops, overnight stops, and
    stationary solar charging outside impound. ``irradiance`` must provide a
    ``ghi(distance_m, clock_s, day=1)`` method. Route Book fields that are not
    in this repository, such as exact checkpoint close times, remain
    configurable.
    """
    log = log_fn or (lambda _message: None)
    params = params or VehicleParams()
    start_clock_s = time_to_seconds(config.driving_start_time)
    state = _PlannerState(
        day=1,
        clock_s=start_clock_s,
        base_distance_m=0.0,
        official_distance_m=0.0,
        soc_J=params.bat_max_energy,
    )

    speed_mps = float(np.clip(config.planner_speed_mps, config.vmin, config.vmax))
    base_slice = route.route_slice(route.stops[0].id, route.stops[-1].id)
    min_soc_J = config.min_soc * params.bat_max_energy
    end_clock_s = time_to_seconds(config.driving_end_time)

    timeline = _Timeline()
    timeline.append(state, elapsed_s=0.0, speed_mps=0.0, event="start")
    decisions: list[CheckpointDecision] = []
    overnights: list[OvernightStop] = []
    warnings: list[str] = []
    elapsed_s = 0.0

    log(
        f"Planning full ASC tour at {speed_mps:.2f} m/s "
        f"for up to {config.tour_max_days} tour days."
    )

    while state.day <= config.tour_max_days:
        day_end_s = end_clock_s

        if state.pending_hold_s > 0.0:
            served_s = state.pending_hold_s
            state.soc_J = _charge_stationary(
                state.soc_J,
                state.clock_s,
                served_s,
                config,
                params,
                day=state.day,
                route_distance_m=state.base_distance_m,
                irradiance=irradiance,
            )
            state.clock_s += served_s
            elapsed_s += served_s
            state.pending_hold_s = 0.0
            timeline.append(state, elapsed_s, speed_mps=0.0, event="hold")

        while state.clock_s < day_end_s:
            next_stop = route.stop_after_distance(state.base_distance_m + 1.0)
            if next_stop is None or next_stop.route_distance_m is None:
                break

            distance_to_stop_m = next_stop.route_distance_m - state.base_distance_m
            time_to_stop_s = distance_to_stop_m / max(speed_mps, 1e-9)
            available_drive_s = day_end_s - state.clock_s

            if time_to_stop_s <= available_drive_s + 1e-9:
                drive_s = time_to_stop_s
                target_distance_m = next_stop.route_distance_m
            else:
                drive_s = available_drive_s
                target_distance_m = state.base_distance_m + speed_mps * drive_s

            previous_base_distance_m = state.base_distance_m
            drive_result = _drive_base_chunk(
                base_slice=base_slice,
                start_distance_m=state.base_distance_m,
                target_distance_m=target_distance_m,
                speed_mps=speed_mps,
                clock_start_s=state.clock_s,
                starting_soc_J=state.soc_J,
                min_soc_J=min_soc_J,
                config=config,
                params=params,
                day=state.day,
                irradiance=irradiance,
            )
            state.base_distance_m = drive_result["distance_m"]
            state.official_distance_m += max(
                0.0, state.base_distance_m - previous_base_distance_m
            )
            state.soc_J = drive_result["soc_J"]
            state.clock_s += drive_result["duration_s"]
            elapsed_s += drive_result["duration_s"]
            timeline.append(state, elapsed_s, speed_mps=speed_mps, event="drive")

            if drive_result["stopped_for_soc"]:
                warnings.append(
                    "Stopped before planned endpoint to preserve minimum SOC."
                )
                break

            if state.base_distance_m + 1.0 < next_stop.route_distance_m:
                break

            decision = _handle_control_stop(
                route=route,
                stop=next_stop,
                state=state,
                config=config,
                params=params,
                speed_mps=speed_mps,
                base_route_total_m=base_slice.total_distance_m,
                min_soc_J=min_soc_J,
                elapsed_s=elapsed_s,
                timeline=timeline,
                irradiance=irradiance,
            )
            elapsed_s = decision["elapsed_s"]
            if decision["decision"] is not None:
                decisions.append(decision["decision"])
            timeline.append(state, elapsed_s, speed_mps=0.0, event="control_stop")

            if next_stop.kind == "finish":
                endpoint = route.distance_label(state.base_distance_m)
                plan = TourPlan(
                    completed_base_route=True,
                    base_distance_m=state.base_distance_m,
                    official_distance_m=state.official_distance_m,
                    loop_distance_m=state.official_distance_m - state.base_distance_m,
                    final_soc_J=state.soc_J,
                    final_day=state.day,
                    final_clock_s=state.clock_s,
                    endpoint_label=endpoint,
                    checkpoint_decisions=decisions,
                    overnight_stops=overnights,
                    warnings=warnings,
                )
                return _to_result(timeline, plan, params, route, base_slice)

            if decision["end_day"]:
                break

        if state.base_distance_m >= base_slice.total_distance_m - 1.0:
            break

        if state.day >= config.tour_max_days:
            warnings.append(
                "Reached configured tour day limit before base-route finish."
            )
            break

        overnight = _finish_day(route, state, config, params, irradiance)
        overnights.append(overnight)
        elapsed_s += max(
            0.0,
            24.0 * 3600.0
            - overnight.actual_stop_clock_s
            + overnight.next_start_clock_s,
        )
        timeline.append(state, elapsed_s, speed_mps=0.0, event="overnight")

    endpoint = route.distance_label(state.base_distance_m)
    plan = TourPlan(
        completed_base_route=state.base_distance_m >= base_slice.total_distance_m - 1.0,
        base_distance_m=state.base_distance_m,
        official_distance_m=state.official_distance_m,
        loop_distance_m=state.official_distance_m - state.base_distance_m,
        final_soc_J=state.soc_J,
        final_day=state.day,
        final_clock_s=state.clock_s,
        endpoint_label=endpoint,
        checkpoint_decisions=decisions,
        overnight_stops=overnights,
        warnings=warnings,
    )
    return _to_result(timeline, plan, params, route, base_slice)


def log_tour_plan(plan: TourPlan, log: Callable[[str], None]) -> None:
    """Write a compact tour plan summary to the provided logger."""
    log(f"{'-' * 50}")
    log("ASC Tour Plan")
    log(f"{'-' * 50}")
    log(f"Base route complete:   {plan.completed_base_route}")
    log(f"Proposed endpoint:     {plan.endpoint_label}")
    log(f"Base distance:         {plan.base_distance_m / 1000:.2f} km")
    log(f"Official distance:     {plan.official_distance_m / 1000:.2f} km")
    log(f"Loop distance:         {plan.loop_distance_m / 1000:.2f} km")
    log(f"Final battery:         {wh_from_joules(plan.final_soc_J):.2f} Wh")
    log(
        f"Final time:            Day {plan.final_day}, {seconds_to_time(plan.final_clock_s)}"
    )

    if plan.overnight_stops:
        log("Overnight stops:")
        for stop in plan.overnight_stops:
            log(
                f"- Day {stop.day}: {stop.label} at "
                f"{seconds_to_time(stop.actual_stop_clock_s)}; "
                f"next start {seconds_to_time(stop.next_start_clock_s)}"
            )

    if plan.checkpoint_decisions:
        log("Checkpoint/stage loop decisions:")
        for decision in plan.checkpoint_decisions:
            loop_km = (
                0.0
                if decision.loop_strategy is None
                else decision.loop_strategy.official_distance_m / 1000.0
            )
            log(
                f"- Day {decision.day} {decision.stop_name}: "
                f"{decision.recommendation} ({loop_km:.2f} km loops)"
            )

    for warning in plan.warnings:
        log(f"Warning: {warning}")
    log(f"{'-' * 50}")


@dataclass
class _Timeline:
    elapsed_s: list[float] = field(default_factory=list)
    clock_s: list[float] = field(default_factory=list)
    day: list[int] = field(default_factory=list)
    base_distance_m: list[float] = field(default_factory=list)
    official_distance_m: list[float] = field(default_factory=list)
    soc_J: list[float] = field(default_factory=list)
    v: list[float] = field(default_factory=list)
    event: list[str] = field(default_factory=list)

    def append(
        self, state: _PlannerState, elapsed_s: float, speed_mps: float, event: str
    ) -> None:
        self.elapsed_s.append(float(elapsed_s))
        self.clock_s.append(float(state.clock_s))
        self.day.append(int(state.day))
        self.base_distance_m.append(float(state.base_distance_m))
        self.official_distance_m.append(float(state.official_distance_m))
        self.soc_J.append(float(state.soc_J))
        self.v.append(float(speed_mps))
        self.event.append(event)


def _drive_base_chunk(
    base_slice: RouteSlice,
    start_distance_m: float,
    target_distance_m: float,
    speed_mps: float,
    clock_start_s: float,
    starting_soc_J: float,
    min_soc_J: float,
    config: SimConfig,
    params: VehicleParams,
    day: int,
    irradiance: IrradianceProvider,
) -> dict[str, float | bool]:
    duration_s = max(0.0, (target_distance_m - start_distance_m) / max(speed_mps, 1e-9))
    if starting_soc_J < min_soc_J:
        return {
            "duration_s": 0.0,
            "distance_m": start_distance_m,
            "soc_J": starting_soc_J,
            "stopped_for_soc": True,
        }
    if duration_s <= 0.0:
        return {
            "duration_s": 0.0,
            "distance_m": start_distance_m,
            "soc_J": starting_soc_J,
            "stopped_for_soc": False,
        }

    def theta_fn(start_distance_m, end_distance_m):
        return interval_grade_angles(
            start_distance_m,
            end_distance_m,
            base_slice.distance_m,
            base_slice.elevation_m,
        )

    theta_fn.breakpoints_m = base_slice.distance_m

    def ghi_fn(distance_m, clock_s):
        return irradiance.ghi(distance_m, clock_s, day=day)

    res = simulate(
        np.asarray([speed_mps], dtype=float),
        duration_s,
        start_distance_m,
        theta_fn,
        ghi_fn,
        params,
        integration_dt=config.integration_dt,
        clock_start_s=clock_start_s,
        initial_soc_J=starting_soc_J,
    )
    soc_trace = res.traces["Ebat_raw_J"]
    below_min = np.flatnonzero(soc_trace < min_soc_J)
    if len(below_min):
        idx = int(below_min[0])
        previous_idx = max(0, idx - 1)
        previous_soc_J = float(soc_trace[previous_idx])
        next_soc_J = float(soc_trace[idx])
        energy_drop_J = previous_soc_J - next_soc_J
        fraction = (
            0.0
            if energy_drop_J <= 0.0
            else float(np.clip((previous_soc_J - min_soc_J) / energy_drop_J, 0.0, 1.0))
        )
        time_s = float(
            res.traces["time_s"][previous_idx]
            + fraction
            * (res.traces["time_s"][idx] - res.traces["time_s"][previous_idx])
        )
        distance_m = float(
            res.traces["distance_m"][previous_idx]
            + fraction
            * (res.traces["distance_m"][idx] - res.traces["distance_m"][previous_idx])
        )
        return {
            "duration_s": time_s,
            "distance_m": distance_m,
            "soc_J": float(min_soc_J),
            "stopped_for_soc": True,
        }

    return {
        "duration_s": duration_s,
        "distance_m": target_distance_m,
        "soc_J": res.final_soc_J,
        "stopped_for_soc": False,
    }


def _handle_control_stop(
    route: AscRoute,
    stop: RouteStop,
    state: _PlannerState,
    config: SimConfig,
    params: VehicleParams,
    speed_mps: float,
    base_route_total_m: float,
    min_soc_J: float,
    elapsed_s: float,
    timeline: _Timeline,
    irradiance: IrradianceProvider,
) -> dict[str, object]:
    arrival_clock_s = state.clock_s
    arrival_soc_J = state.soc_J
    day_end_s = time_to_seconds(config.driving_end_time)
    grace_start_s = day_end_s - config.end_of_day_grace_early_s
    hold_s = _mandatory_hold_s(stop, config)

    checkpoint_reaches_grace = (
        stop.kind == "checkpoint" and state.clock_s + hold_s >= grace_start_s
    )
    if checkpoint_reaches_grace:
        served_s = max(0.0, min(hold_s, grace_start_s - state.clock_s))
        if served_s > 0.0:
            state.soc_J = _charge_stationary(
                state.soc_J,
                state.clock_s,
                served_s,
                config,
                params,
                day=state.day,
                route_distance_m=state.base_distance_m,
                irradiance=irradiance,
            )
        state.clock_s += served_s
        state.pending_hold_s = hold_s - served_s
        corrected_release_s = (
            time_to_seconds(config.driving_start_time)
            + state.clock_s
            - day_end_s
            + state.pending_hold_s
        )
        recommendation = (
            "declare end of day at checkpoint; finish hold next morning"
            if state.pending_hold_s > 0.0
            else "declare end of day at checkpoint when grace starts"
        )
        decision = CheckpointDecision(
            day=state.day,
            stop_id=stop.id,
            stop_name=stop.name,
            stop_kind=stop.kind,
            arrival_clock_s=arrival_clock_s,
            release_clock_s=corrected_release_s,
            route_distance_m=state.base_distance_m,
            soc_J=arrival_soc_J,
            loops_available=len(route.loops_for_stop(stop.id)),
            loop_strategy=None,
            recommendation=recommendation,
        )
        return {
            "elapsed_s": elapsed_s + served_s,
            "decision": decision,
            "end_day": True,
        }

    if hold_s > 0.0:
        state.soc_J = _charge_stationary(
            state.soc_J,
            state.clock_s,
            hold_s,
            config,
            params,
            day=state.day,
            route_distance_m=state.base_distance_m,
            irradiance=irradiance,
        )
        state.clock_s += hold_s
        elapsed_s += hold_s
        timeline.append(state, elapsed_s, speed_mps=0.0, event="hold")

    loops = route.loops_for_stop(stop.id)
    strategy = None
    recommendation = "skip optional loops"
    if (
        config.enable_optional_loops
        and loops
        and stop.kind in {"checkpoint", "stage_stop"}
    ):
        remaining_s = _loop_time_budget(
            route=route,
            state=state,
            config=config,
            speed_mps=speed_mps,
            base_route_total_m=base_route_total_m,
        )
        loop_close_s = _loop_close_seconds(stop, config)
        latest_loop_start_s = day_end_s - config.end_of_day_grace_early_s
        if remaining_s > 0.0 and state.clock_s < latest_loop_start_s:
            strategy = choose_loop_strategy(
                loops=loops,
                remaining_time_s=remaining_s,
                starting_soc_J=state.soc_J,
                min_soc_J=min_soc_J,
                average_speed_mps=speed_mps,
                loop_hold_s=config.loop_hold_s,
                clock_start_s=state.clock_s,
                latest_loop_start_s=latest_loop_start_s,
                ghi_fn=lambda loop, loop_distance_m, clock_s: _loop_ghi(
                    irradiance,
                    loop,
                    loop_distance_m,
                    clock_s,
                    state.day,
                ),
                params=params,
                loop_close_s=loop_close_s,
                hold_charge_fn=lambda soc, clock, duration: _charge_stationary(
                    soc,
                    clock,
                    duration,
                    config,
                    params,
                    day=state.day,
                    route_distance_m=state.base_distance_m,
                    irradiance=irradiance,
                ),
            )
            if strategy.actions:
                state.official_distance_m += strategy.official_distance_m
                state.soc_J = strategy.final_soc_J
                state.clock_s += strategy.elapsed_s
                elapsed_s += strategy.elapsed_s
                recommendation = _loop_recommendation(strategy)
            else:
                recommendation = "skip optional loops; no full valid loop fits"
        else:
            recommendation = "skip optional loops; no legal loop-start time remains"

    decision = CheckpointDecision(
        day=state.day,
        stop_id=stop.id,
        stop_name=stop.name,
        stop_kind=stop.kind,
        arrival_clock_s=arrival_clock_s,
        release_clock_s=state.clock_s,
        route_distance_m=state.base_distance_m,
        soc_J=state.soc_J,
        loops_available=len(loops),
        loop_strategy=strategy,
        recommendation=recommendation,
    )
    return {
        "elapsed_s": elapsed_s,
        "decision": decision,
        "end_day": stop.kind == "stage_stop" and config.stage_stops_end_day,
    }


def _loop_time_budget(
    route: AscRoute,
    state: _PlannerState,
    config: SimConfig,
    speed_mps: float,
    base_route_total_m: float,
) -> float:
    day_end_s = time_to_seconds(config.driving_end_time)
    remaining_today_s = max(0.0, day_end_s - state.clock_s)
    remaining_days_s = (
        max(0, config.tour_max_days - state.day) * config.driving_window_s()
    )
    remaining_base_drive_s = max(
        0.0, (base_route_total_m - state.base_distance_m) / max(speed_mps, 1e-9)
    )
    future_hold_s = sum(
        _mandatory_hold_s(stop, config)
        for stop in route.stops
        if stop.route_distance_m is not None
        and stop.route_distance_m > state.base_distance_m + 1.0
        and stop.kind != "finish"
    )
    spare_s = (
        remaining_today_s + remaining_days_s - remaining_base_drive_s - future_hold_s
    )
    return max(0.0, min(remaining_today_s, spare_s))


def _finish_day(
    route: AscRoute,
    state: _PlannerState,
    config: SimConfig,
    params: VehicleParams,
    irradiance: IrradianceProvider,
) -> OvernightStop:
    day_end_s = time_to_seconds(config.driving_end_time)
    grace_start_s = day_end_s - config.end_of_day_grace_early_s
    actual_stop_s = state.clock_s
    current_stop = route.stop_at_distance(state.base_distance_m)
    if current_stop is not None and current_stop.kind == "stage_stop":
        official_stop_s = actual_stop_s
        reason = "stage finish"
        next_start_s = time_to_seconds(config.driving_start_time)
    elif actual_stop_s < grace_start_s:
        official_stop_s = grace_start_s
        reason = "early stop before grace"
        morning_start_s = time_to_seconds(config.driving_start_time)
        next_start_s = morning_start_s + (official_stop_s - day_end_s)
    else:
        official_stop_s = actual_stop_s
        reason = "end of tour day"
        morning_start_s = time_to_seconds(config.driving_start_time)
        next_start_s = morning_start_s + (official_stop_s - day_end_s)
    remaining_hold_s = state.pending_hold_s
    next_start_s += remaining_hold_s

    state.soc_J = _overnight_charge(
        state.soc_J,
        actual_stop_s,
        next_start_s,
        config,
        params,
        day=state.day,
        route_distance_m=state.base_distance_m,
        irradiance=irradiance,
    )
    label = route.distance_label(state.base_distance_m)
    overnight = OvernightStop(
        day=state.day,
        route_distance_m=state.base_distance_m,
        actual_stop_clock_s=actual_stop_s,
        official_stop_clock_s=official_stop_s,
        next_start_clock_s=next_start_s,
        remaining_hold_s=remaining_hold_s,
        label=label,
        reason=reason,
    )
    state.day += 1
    state.clock_s = next_start_s
    state.pending_hold_s = 0.0
    return overnight


def _overnight_charge(
    soc_J: float,
    stop_clock_s: float,
    next_start_clock_s: float,
    config: SimConfig,
    params: VehicleParams,
    day: int,
    route_distance_m: float,
    irradiance: IrradianceProvider,
) -> float:
    if not config.enable_stationary_charging:
        return soc_J
    impound_start_s = time_to_seconds(config.impound_start_time)
    impound_end_s = time_to_seconds(config.impound_end_time)

    if stop_clock_s < impound_start_s:
        soc_J = _charge_stationary(
            soc_J,
            stop_clock_s,
            impound_start_s - stop_clock_s,
            config,
            params,
            day=day,
            route_distance_m=route_distance_m,
            irradiance=irradiance,
        )
    if next_start_clock_s > impound_end_s:
        soc_J = _charge_stationary(
            soc_J,
            impound_end_s,
            next_start_clock_s - impound_end_s,
            config,
            params,
            day=day + 1,
            route_distance_m=route_distance_m,
            irradiance=irradiance,
        )
    return soc_J


def _charge_stationary(
    soc_J: float,
    clock_start_s: float,
    duration_s: float,
    config: SimConfig,
    params: VehicleParams,
    day: int,
    route_distance_m: float,
    irradiance: IrradianceProvider,
) -> float:
    if not config.enable_stationary_charging or duration_s <= 0.0:
        return soc_J
    n_steps = max(1, int(np.ceil(duration_s / max(config.integration_dt, 1e-9))))
    dt = duration_s / n_steps
    clock_s = clock_start_s + (np.arange(n_steps, dtype=float) + 0.5) * dt
    ghi = irradiance.ghi(route_distance_m, clock_s, day=day)
    power_W = solar_power(ghi, params.solar_area, params.panel_eff)
    return float(np.clip(soc_J + np.sum(power_W * dt), 0.0, params.bat_max_energy))


def _loop_ghi(
    irradiance: IrradianceProvider,
    loop,
    loop_distance_m: np.ndarray | float,
    clock_s: np.ndarray | float,
    day: int,
):
    """Look up loop weather geographically using the prefetched route sites."""
    distance = np.asarray(loop_distance_m, dtype=float)
    latitude = np.interp(distance, loop.track.distance_m, loop.track.lat)
    longitude = np.interp(distance, loop.track.distance_m, loop.track.lon)
    return irradiance.ghi_at_coordinates(latitude, longitude, clock_s, day=day)


def _mandatory_hold_s(stop: RouteStop, config: SimConfig) -> float:
    if stop.kind == "checkpoint":
        return config.checkpoint_hold_s
    if stop.kind == "stage_stop":
        return config.stage_hold_s
    return 0.0


def _loop_close_seconds(stop: RouteStop, config: SimConfig) -> float:
    if stop.kind == "stage_stop" and config.stage_close_time:
        return float(time_to_seconds(config.stage_close_time))
    if stop.kind == "checkpoint" and config.loop_close_time:
        return float(time_to_seconds(config.loop_close_time))
    return float(time_to_seconds(config.driving_end_time))


def _loop_recommendation(strategy: LoopStrategyResult) -> str:
    counts: dict[tuple[str, str], int] = {}
    for action in strategy.actions:
        key = (action.loop_name, action.loop_kind)
        counts[key] = counts.get(key, 0) + 1
    pieces = [
        f"{count} x {name} ({kind})"
        for (name, kind), count in sorted(counts.items(), key=lambda item: item[0])
    ]
    return "run optional loops: " + ", ".join(pieces)


def _to_result(
    timeline: _Timeline,
    plan: TourPlan,
    params: VehicleParams,
    route: AscRoute,
    base_slice: RouteSlice,
) -> SimResult:
    soc = np.asarray(timeline.soc_J, dtype=float)
    traces = {
        "time_s": np.asarray(timeline.elapsed_s, dtype=float),
        "clock_s": np.asarray(timeline.clock_s, dtype=float),
        "day": np.asarray(timeline.day, dtype=int),
        "distance_m": np.asarray(timeline.official_distance_m, dtype=float),
        "base_route_distance_m": np.asarray(timeline.base_distance_m, dtype=float),
        "Ebat_J": np.clip(soc, 0.0, params.bat_max_energy),
        "Ebat_raw_J": soc,
        "v": np.asarray(timeline.v, dtype=float),
        "event": np.asarray(timeline.event, dtype=object),
        "tour_plan": plan,
        "route_label": f"{route.stops[0].name} to {route.stops[-1].name}",
        "route_distance_m": base_slice.distance_m,
        "route_elevation_m": base_slice.elevation_m,
        "route_grade_deg": base_slice.grade_deg,
    }
    plot_slice = base_slice.interpolated(spacing_m=250.0)
    traces["route_plot_distance_m"] = plot_slice.distance_m
    traces["route_plot_elevation_m"] = plot_slice.elevation_m
    traces["route_plot_grade_deg"] = plot_slice.grade_deg
    return SimResult(
        final_distance_m=plan.official_distance_m,
        final_soc_J=plan.final_soc_J,
        traces=traces,
    )
