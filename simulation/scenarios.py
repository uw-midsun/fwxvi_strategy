"""Scenario runners for test and race day simulations.

Date: 2025-11-25
Author: Midnight Sun Team #24 - MSXVI
Group: Strategy_XVI
"""

from __future__ import annotations
import numpy as np
from pathlib import Path
from typing import Callable, Optional
from collections import defaultdict

if __package__:
    from .config import SimConfig
    from .irradiance import DisabledIrradiance
    from .loop_strategy import choose_loop_strategy
    from .mock_data import load_mock_csv, load_mock_yaml
    from .route import (
        driving_window_seconds,
        interval_grade_angles,
        load_asc_2026_route,
        time_to_seconds,
    )
    from .simulation import (
        SimResult,
        VehicleParams,
        simulate,
        solar_power,
        wh_from_joules,
    )
    from .solcast import prepare_route_irradiance
    from .tour_strategy import log_tour_plan, plan_full_tour
else:  # pragma: no cover - supports running from simulation/
    from config import SimConfig
    from irradiance import DisabledIrradiance
    from loop_strategy import choose_loop_strategy
    from mock_data import load_mock_csv, load_mock_yaml
    from route import (
        driving_window_seconds,
        interval_grade_angles,
        load_asc_2026_route,
        time_to_seconds,
    )
    from simulation import (
        SimResult,
        VehicleParams,
        simulate,
        solar_power,
        wh_from_joules,
    )
    from solcast import prepare_route_irradiance
    from tour_strategy import log_tour_plan, plan_full_tour

OptimizeConfig = None
OptimizationInfeasibleError = None
canonical_optimization_method = None
optimize_velocity = None
OPTIMIZER_IMPORT_ERROR = None

_EARLIER_HORIZON_ATTEMPTS = 2
_EARLIER_HORIZON_MAX_ITER = 100
_EARLIER_HORIZON_GLOBAL_MAX_ITER = 20


def run_test_scenario(
    test_path: str,
    config: SimConfig,
    method: str = "SLSQP",
    log_fn: Optional[Callable[[str], None]] = None,
    iter_log_fn: Optional[Callable[[str], None]] = None,
) -> SimResult:
    """Run a test scenario using mock YAML or CSV data.

    Args:
        test_path: Path to test file (YAML or CSV).
        config: Simulation configuration.
        method: A method supported by ``simulation.optimizer``. Route-specific
            "feasible_completion" is accepted as an alias for SLSQP here.
        log_fn: Optional callback for log messages (e.g. GUI log). Falls back to print.
        iter_log_fn: Optional callback for per-iteration optimizer messages.

    Returns:
        Simulation result.
    """
    log = log_fn or print
    _require_optimizer()

    log(f"Loading test scenario: {test_path}")
    if test_path.lower().endswith(".csv"):
        dist_points, theta_deg_arr, ghi_arr = load_mock_csv(test_path)
    else:
        dist_points, theta_deg_arr, ghi_arr = load_mock_yaml(test_path)

    # Build position-based lookup functions directly from distance data
    def theta_fn(d):
        return np.interp(d, dist_points, theta_deg_arr)

    def ghi_fn(d):
        return np.interp(d, dist_points, ghi_arr)

    params = config.vehicle_params()
    dt = config.dt
    horizon = getattr(config, "horizon", 28800.0)

    optimizer_method = "SLSQP" if _is_feasible_completion_method(method) else method
    opt_cfg = OptimizeConfig(
        dt=dt,
        horizon=horizon,
        d0=0.0,
        vmin=config.vmin,
        vmax=config.vmax,
        method=optimizer_method,
        max_iter=config.max_iter,
        min_soc=config.min_soc,
        integration_dt=config.integration_dt,
    )

    canonical_method = canonical_optimization_method(optimizer_method)
    log(f"Optimizing velocity profile using {canonical_method}...")
    best_vs, best_obj = optimize_velocity(
        opt_cfg, theta_fn, ghi_fn, params, iter_log_fn=iter_log_fn
    )

    log(f"Optimization complete. Objective: {best_obj:.2f}")
    log("Simulating...")
    res = simulate(
        best_vs,
        dt,
        0.0,
        theta_fn,
        ghi_fn,
        params,
        integration_dt=config.integration_dt,
    )
    _attach_vehicle_metadata(res, params)

    _print_results(res, best_vs, params, log_fn=log)

    return res


def run_raceday_scenario(
    config: SimConfig,
    method: str = "feasible_completion",
    log_fn: Optional[Callable[[str], None]] = None,
    iter_log_fn: Optional[Callable[[str], None]] = None,
) -> SimResult:
    """Run a race day scenario using ASC 2026 GPX route data.

    Args:
        config: Simulation configuration.
        method: "feasible_completion" for the deterministic constant-speed
            baseline, or a method supported by ``simulation.optimizer`` to
            refine the first feasible completion profile.
        log_fn: Optional callback for log messages (e.g. GUI log). Falls back to print.
        iter_log_fn: Optional callback for per-iteration optimizer messages.

    Returns:
        Simulation result.
    """
    log = log_fn or print

    config.validate()
    log("Loading ASC 2026 race day scenario...")
    route_dir = _route_dir(config)
    route = load_asc_2026_route(route_dir)
    if config.route_selection_mode == "tour":
        route_slice = route.route_slice(route.stops[0].id, route.stops[-1].id)
        irradiance = _prepare_raceday_irradiance(
            route_slice, config, days=config.tour_max_days, log=log
        )
        params = config.vehicle_params()
        res = plan_full_tour(route, config, irradiance, params=params, log_fn=log)
        res.traces["irradiance"] = dict(irradiance.metadata)
        _attach_vehicle_metadata(res, params)
        log_tour_plan(res.traces["tour_plan"], log)
        return res

    route_slice = _selected_route_slice(route, config)
    log(f"Selected route: {route_slice.label}")
    log(f"Selected distance: {route_slice.total_distance_m / 1000:.2f} km")

    dist_m = route_slice.distance_m
    elevation_m = route_slice.elevation_m

    driving_window_s = driving_window_seconds(
        config.driving_start_time, config.driving_end_time
    )
    log(
        "Driving window: "
        f"{config.driving_start_time}-{config.driving_end_time} "
        f"({driving_window_s / 3600:.1f} h)"
    )
    irradiance = _prepare_raceday_irradiance(route_slice, config, days=1, log=log)
    clock_start_s = time_to_seconds(config.driving_start_time)

    # Build position-based lookup functions from GPS data
    def theta_fn(start_distance_m, end_distance_m):
        return interval_grade_angles(
            start_distance_m,
            end_distance_m,
            dist_m,
            elevation_m,
        )

    # Let the simulator subdivide integration intervals at terrain boundaries;
    # this preserves nonlinear drivetrain/regen behavior as well as net height.
    theta_fn.breakpoints_m = dist_m

    def ghi_fn(d, clock_s=None):
        if clock_s is None:
            clock_s = clock_start_s + np.zeros_like(np.asarray(d, dtype=float))
        return irradiance.ghi(d, clock_s, day=1)

    # Setup simulation
    dt = config.dt
    params = config.vehicle_params()

    optimization_method = None
    if not _is_feasible_completion_method(method):
        _require_optimizer()
        optimization_method = canonical_optimization_method(method)
    best_vs, best_obj = _find_route_completion_profile(
        config=config,
        route_distance_m=route_slice.total_distance_m,
        driving_window_s=driving_window_s,
        theta_fn=theta_fn,
        ghi_fn=ghi_fn,
        params=params,
        log=log,
        iter_log_fn=iter_log_fn,
        optimization_method=optimization_method,
    )

    log(f"Optimization complete. Objective: {best_obj:.2f}")
    log("Simulating...")
    res = simulate(
        best_vs,
        dt,
        0.0,
        theta_fn,
        ghi_fn,
        params,
        integration_dt=config.integration_dt,
        clock_start_s=clock_start_s,
    )
    res.traces["route_distance_m"] = route_slice.distance_m
    res.traces["route_elevation_m"] = route_slice.elevation_m
    res.traces["route_grade_deg"] = route_slice.grade_deg
    res.traces["route_label"] = route_slice.label
    res.traces["irradiance"] = dict(irradiance.metadata)
    plot_slice = route_slice.interpolated(spacing_m=250.0)
    res.traces["route_plot_distance_m"] = plot_slice.distance_m
    res.traces["route_plot_elevation_m"] = plot_slice.elevation_m
    res.traces["route_plot_grade_deg"] = plot_slice.grade_deg
    _attach_vehicle_metadata(res, params)

    _print_results(res, best_vs, params, log_fn=log)
    if config.enable_optional_loops:
        _run_loop_strategy(
            route, route_slice, config, res, best_vs, params, irradiance, log
        )

    return res


def _attach_vehicle_metadata(res: SimResult, params: VehicleParams) -> None:
    """Record the immutable car model used for reproducible plots and exports."""
    res.traces["battery_capacity_J"] = float(params.bat_max_energy)
    res.traces["vehicle_params"] = {
        name: float(value) for name, value in vars(params).items()
    }


def _print_results(
    res: SimResult, best_vs: np.ndarray, params: VehicleParams, log_fn=None
) -> None:
    """Print formatted simulation results.

    Args:
        res: Simulation result.
        best_vs: Optimized velocity profile.
        params: Vehicle parameters.
        log_fn: Optional callback for log messages. Falls back to print.
    """
    log = log_fn or print
    log(f"{'-' * 50}")
    log("Simulation Results")
    log(f"{'-' * 50}")
    log(f"Final distance:        {res.final_distance_m / 1000:.2f} km")
    final_soc_pct = 100.0 * res.final_soc_J / params.bat_max_energy
    log(
        "Final battery:         "
        f"{wh_from_joules(res.final_soc_J):.2f} Wh ({final_soc_pct:.1f}%)"
    )
    log(f"Initial battery:       {wh_from_joules(params.bat_max_energy):.2f} Wh")
    log(
        f"Energy consumed:       {wh_from_joules(params.bat_max_energy - res.final_soc_J):.2f} Wh"
    )
    log(
        f"Average speed:         {np.mean(best_vs):.2f} m/s ({np.mean(best_vs) * 3.6:.2f} km/h)"
    )
    log(f"Min speed:             {np.min(best_vs):.2f} m/s")
    log(f"Max speed:             {np.max(best_vs):.2f} m/s")
    log(f"Number of steps:       {len(best_vs)}")
    log(f"{'-' * 50}")


def _route_dir(config: SimConfig) -> Path:
    route_dir = Path(config.route_dir)
    if not route_dir.is_absolute():
        route_dir = Path(__file__).parent.parent / route_dir
    return route_dir


def _require_optimizer() -> None:
    global OptimizeConfig, OptimizationInfeasibleError
    global canonical_optimization_method, optimize_velocity
    global OPTIMIZER_IMPORT_ERROR

    if OptimizeConfig is not None:
        return

    try:
        if __package__:
            from .optimizer import (
                OptimizeConfig as _OptimizeConfig,
                OptimizationInfeasibleError as _OptimizationInfeasibleError,
                canonical_optimization_method as _canonical_optimization_method,
                optimize_velocity as _optimize_velocity,
            )
        else:  # pragma: no cover - supports running from simulation/
            from optimizer import (
                OptimizeConfig as _OptimizeConfig,
                OptimizationInfeasibleError as _OptimizationInfeasibleError,
                canonical_optimization_method as _canonical_optimization_method,
                optimize_velocity as _optimize_velocity,
            )
    except Exception as exc:  # pragma: no cover - depends on local SciPy install
        OPTIMIZER_IMPORT_ERROR = exc
        raise ImportError(
            "SciPy optimizer dependencies are unavailable in this environment. "
            "Full-tour mode still works, but segment optimization requires a "
            "compatible scipy/numpy install."
        ) from exc

    OptimizeConfig = _OptimizeConfig
    OptimizationInfeasibleError = _OptimizationInfeasibleError
    canonical_optimization_method = _canonical_optimization_method
    optimize_velocity = _optimize_velocity
    OPTIMIZER_IMPORT_ERROR = None


def _is_feasible_completion_method(method: str) -> bool:
    if not isinstance(method, str):
        return False
    alias = "".join(character for character in method.lower() if character.isalnum())
    return alias in {"feasiblecompletion", "constantcompletion", "completion"}


def _find_route_completion_profile(
    config: SimConfig,
    route_distance_m: float,
    driving_window_s: float,
    theta_fn,
    ghi_fn,
    params: VehicleParams,
    log,
    iter_log_fn,
    optimization_method: str | None = None,
):
    """Find the shortest constant-speed completion and optionally refine it.

    The deterministic sweep establishes a known-feasible baseline. A requested
    numerical method also gets a bounded attempt at the two immediately earlier
    horizons whose constant profiles failed SOC, then maximizes final SOC at the
    shortest verified-feasible duration found. This improves on a purely
    constant-speed gate without multiplying GUI runtime across every horizon.
    """
    dt = config.dt
    if dt <= 0.0:
        raise ValueError("Simulation dt must be greater than zero.")
    max_steps = int(np.floor(driving_window_s / dt + 1.0e-12))
    if max_steps < 1:
        raise ValueError("The driving window must contain at least one full timestep.")
    min_steps = int(np.ceil(route_distance_m / max(config.vmax * dt, 1e-9)))
    min_steps = max(1, min_steps)
    min_soc_J = config.min_soc * params.bat_max_energy

    best_partial = None
    infeasible_completion_steps = []
    clock_start_s = time_to_seconds(config.driving_start_time)
    if min_steps > max_steps:
        log(
            "Warning: selected route cannot be completed at vmax within the "
            "driving window; evaluating window-limited partial profiles."
        )
        partial_vs = np.full(max_steps, config.vmax, dtype=float)
        partial_res = simulate(
            partial_vs,
            dt,
            0.0,
            theta_fn,
            ghi_fn,
            params,
            integration_dt=config.integration_dt,
            clock_start_s=clock_start_s,
        )
        safe_partial = _safe_profile_prefix(
            partial_vs,
            partial_res,
            dt,
            min_soc_J,
            theta_fn,
            ghi_fn,
            params,
            integration_dt=config.integration_dt,
            clock_start_s=clock_start_s,
        )
        if safe_partial is not None:
            best_partial = safe_partial

    if min_steps <= max_steps:
        log("Searching shortest feasible constant-speed route completion...")
    for steps in range(min_steps, max_steps + 1):
        horizon = steps * dt
        required_avg_mps = route_distance_m / horizon
        if required_avg_mps < config.vmin - 1e-9:
            break
        if required_avg_mps > config.vmax + 1e-9:
            continue

        candidate_vs = np.full(steps, required_avg_mps, dtype=float)
        candidate_res = simulate(
            candidate_vs,
            dt,
            0.0,
            theta_fn,
            ghi_fn,
            params,
            integration_dt=config.integration_dt,
            clock_start_s=clock_start_s,
        )
        min_soc_pct = (
            np.min(candidate_res.traces["Ebat_raw_J"])
            / max(params.bat_max_energy, 1e-9)
            * 100.0
        )
        final_soc_pct = (
            candidate_res.final_soc_J / max(params.bat_max_energy, 1e-9) * 100.0
        )
        log(
            f"  Candidate {horizon / 3600:.2f} h | "
            f"avg_v={required_avg_mps:.2f} m/s | "
            f"final_SOC={final_soc_pct:.1f}% | min_SOC={min_soc_pct:.1f}%"
        )

        candidate_obj = -candidate_res.final_soc_J / 3600.0
        soc_ok = np.min(candidate_res.traces["Ebat_raw_J"]) >= min_soc_J
        completed = candidate_res.final_distance_m >= route_distance_m - 1.0
        if completed and soc_ok:
            log(f"Selected {steps}-step feasible route completion.")
            if optimization_method is None:
                return candidate_vs, candidate_obj
            earlier_result = _try_earlier_optimized_horizons(
                infeasible_completion_steps,
                config,
                route_distance_m,
                theta_fn,
                ghi_fn,
                params,
                clock_start_s,
                optimization_method,
                log,
                iter_log_fn,
            )
            if earlier_result is not None:
                return earlier_result
            log(
                f"Refining the feasible {steps}-step profile using {optimization_method}..."
            )
            return _optimize_route_horizon(
                steps,
                config,
                route_distance_m,
                theta_fn,
                ghi_fn,
                params,
                clock_start_s,
                optimization_method,
                iter_log_fn,
                exploratory=False,
            )

        if completed:
            infeasible_completion_steps.append(steps)

        safe_partial = _safe_profile_prefix(
            candidate_vs,
            candidate_res,
            dt,
            min_soc_J,
            theta_fn,
            ghi_fn,
            params,
            integration_dt=config.integration_dt,
            clock_start_s=clock_start_s,
        )
        if safe_partial is not None and (
            best_partial is None
            or safe_partial[1].final_distance_m > best_partial[1].final_distance_m
        ):
            best_partial = safe_partial

    if optimization_method is not None:
        earlier_result = _try_earlier_optimized_horizons(
            infeasible_completion_steps,
            config,
            route_distance_m,
            theta_fn,
            ghi_fn,
            params,
            clock_start_s,
            optimization_method,
            log,
            iter_log_fn,
        )
        if earlier_result is not None:
            return earlier_result

    # Aerodynamic load means neither vmin nor vmax is guaranteed to maximize
    # energy-limited distance. Check a deterministic constant-speed fallback
    # grid, always using only whole timesteps and never passing the route end.
    for fallback_speed in np.linspace(config.vmin, config.vmax, num=17):
        if fallback_speed <= 0.0:
            fallback_steps = max_steps
        else:
            route_steps = int(
                np.floor(route_distance_m / (fallback_speed * dt) + 1.0e-12)
            )
            fallback_steps = min(max_steps, route_steps)
        if fallback_steps < 1:
            continue
        fallback_profile = np.full(fallback_steps, fallback_speed, dtype=float)
        fallback_result = simulate(
            fallback_profile,
            dt,
            0.0,
            theta_fn,
            ghi_fn,
            params,
            integration_dt=config.integration_dt,
            clock_start_s=clock_start_s,
        )
        safe_fallback = _safe_profile_prefix(
            fallback_profile,
            fallback_result,
            dt,
            min_soc_J,
            theta_fn,
            ghi_fn,
            params,
            integration_dt=config.integration_dt,
            clock_start_s=clock_start_s,
        )
        if safe_fallback is not None and (
            best_partial is None
            or safe_fallback[1].final_distance_m > best_partial[1].final_distance_m
        ):
            best_partial = safe_fallback

    log(
        "Warning: selected route cannot be completed within the configured SOC "
        "reserve using the current vehicle model; using the furthest verified "
        "safe partial profile."
    )
    if best_partial is None:
        raise RuntimeError(
            "No full timestep can be driven within the configured battery reserve."
        )
    return best_partial[0], -best_partial[1].final_distance_m


def _try_earlier_optimized_horizons(
    candidate_steps,
    config: SimConfig,
    route_distance_m: float,
    theta_fn,
    ghi_fn,
    params: VehicleParams,
    clock_start_s: float,
    optimization_method: str,
    log,
    iter_log_fn,
):
    """Try at most two earlier SOC-infeasible constant-profile horizons."""

    if optimization_method not in {"SLSQP", "COBYLA", "differential_evolution"}:
        return None
    _require_optimizer()
    for steps in candidate_steps[-_EARLIER_HORIZON_ATTEMPTS:]:
        log(
            f"Trying earlier {steps}-step completion using {optimization_method} "
            "despite the constant profile's SOC shortfall..."
        )
        try:
            result = _optimize_route_horizon(
                steps,
                config,
                route_distance_m,
                theta_fn,
                ghi_fn,
                params,
                clock_start_s,
                optimization_method,
                iter_log_fn,
                exploratory=True,
            )
        except OptimizationInfeasibleError as exc:
            log(f"Earlier {steps}-step completion remains infeasible: {exc}")
            continue
        log(f"Selected earlier optimized {steps}-step route completion.")
        return result
    return None


def _optimize_route_horizon(
    steps: int,
    config: SimConfig,
    route_distance_m: float,
    theta_fn,
    ghi_fn,
    params: VehicleParams,
    clock_start_s: float,
    optimization_method: str,
    iter_log_fn,
    *,
    exploratory: bool,
):
    _require_optimizer()
    max_iter = config.max_iter
    global_max_iter = 80
    if exploratory:
        max_iter = min(max_iter, _EARLIER_HORIZON_MAX_ITER)
        global_max_iter = _EARLIER_HORIZON_GLOBAL_MAX_ITER
    opt_cfg = OptimizeConfig(
        dt=config.dt,
        horizon=steps * config.dt,
        d0=0.0,
        vmin=config.vmin,
        vmax=config.vmax,
        method=optimization_method,
        max_iter=max_iter,
        min_soc=config.min_soc,
        target_distance=route_distance_m,
        integration_dt=config.integration_dt,
        clock_start_s=clock_start_s,
        global_max_iter=global_max_iter,
    )
    return optimize_velocity(
        opt_cfg,
        theta_fn,
        ghi_fn,
        params,
        iter_log_fn=iter_log_fn,
    )


def _safe_profile_prefix(
    speeds: np.ndarray,
    result: SimResult,
    dt: float,
    min_soc_J: float,
    theta_fn,
    ghi_fn,
    params: VehicleParams,
    *,
    integration_dt: float | None,
    clock_start_s: float,
) -> tuple[np.ndarray, SimResult] | None:
    """Return the longest whole-timestep prefix that respects pathwise SOC."""

    raw_energy = np.asarray(result.traces["Ebat_raw_J"], dtype=float)
    time_s = np.asarray(result.traces["time_s"], dtype=float)
    tolerance_J = max(params.bat_max_energy, 1.0) * 1.0e-10
    violations = np.flatnonzero(raw_energy < min_soc_J - tolerance_J)
    if len(violations):
        first_violation = int(violations[0])
        last_safe_time_s = float(time_s[max(0, first_violation - 1)])
        safe_steps = int(np.floor(last_safe_time_s / dt + 1.0e-12))
    else:
        safe_steps = len(speeds)
    safe_steps = min(safe_steps, len(speeds))
    if safe_steps < 1:
        return None

    safe_speeds = np.asarray(speeds[:safe_steps], dtype=float).copy()
    safe_result = simulate(
        safe_speeds,
        dt,
        0.0,
        theta_fn,
        ghi_fn,
        params,
        integration_dt=integration_dt,
        clock_start_s=clock_start_s,
    )
    if np.min(safe_result.traces["Ebat_raw_J"]) < min_soc_J - tolerance_J:
        raise RuntimeError(
            "Internal error: computed partial profile violates SOC reserve."
        )
    return safe_speeds, safe_result


def _selected_route_slice(route, config: SimConfig):
    if config.route_selection_mode == "tour":
        return route.route_slice(route.stops[0].id, route.stops[-1].id)
    if config.route_selection_mode == "stops":
        stop_ids = [stop.id for stop in route.stops]
        try:
            start_index = stop_ids.index(config.selected_start_stop_id)
            end_index = stop_ids.index(config.selected_end_stop_id)
        except ValueError as exc:
            raise ValueError("Selected stop is not part of the loaded route.") from exc
        if end_index - start_index > 1:
            raise ValueError(
                "Numerical stop-to-stop optimization supports adjacent controls "
                "only because intermediate mandatory holds require a stop-aware "
                "timeline. Choose adjacent stops or use Full Tour Plan."
            )
        return route.route_slice(
            config.selected_start_stop_id, config.selected_end_stop_id
        )
    return route.segment_slice(config.selected_segment_id)


def _prepare_raceday_irradiance(route_slice, config: SimConfig, days: int, log):
    """Prepare one immutable weather snapshot before any optimization calls."""
    if config.use_solcast:
        return prepare_route_irradiance(
            route_slice,
            config,
            days=days,
            log_fn=log,
        )
    log("Live Solcast is disabled; solar input is explicitly set to zero.")
    return DisabledIrradiance()


def _run_loop_strategy(
    route, route_slice, config, res, best_vs, params, irradiance, log
) -> None:
    if res.final_distance_m + 1.0 < route_slice.total_distance_m:
        log("Optional loops skipped: selected base route was not fully completed.")
        return

    destination_stop_id = route_slice.end_stop_id
    destination_stop = route.stop_by_id(destination_stop_id)
    loops = route.loops_for_stop(destination_stop_id)
    if not loops:
        log(f"No optional loops associated with {destination_stop.name}.")
        return

    elapsed_to_base_s = _elapsed_to_distance(
        res, route_slice.total_distance_m, config.dt
    )
    hold_s = (
        config.stage_hold_s
        if destination_stop.kind == "stage_stop"
        else config.checkpoint_hold_s
    )
    remaining_s = config.driving_window_s() - elapsed_to_base_s - hold_s
    loop_close_s = _loop_close_seconds(destination_stop, config)
    loop_start_clock_s = (
        time_to_seconds(config.driving_start_time) + elapsed_to_base_s + hold_s
    )
    remaining_s = min(remaining_s, loop_close_s - loop_start_clock_s)
    latest_loop_start_s = loop_close_s - config.end_of_day_grace_early_s
    if remaining_s <= 0.0:
        log("Optional loops skipped: no time remains after required hold.")
        return

    min_soc_J = config.min_soc * params.bat_max_energy
    hold_start_clock_s = time_to_seconds(config.driving_start_time) + elapsed_to_base_s
    loop_start_soc_J = _charge_at_position(
        res.final_soc_J,
        hold_start_clock_s,
        hold_s,
        route_slice.total_distance_m,
        day=1,
        config=config,
        params=params,
        irradiance=irradiance,
    )

    def loop_ghi_fn(loop, loop_distance_m, clock_s):
        distance = np.asarray(loop_distance_m, dtype=float)
        latitude = np.interp(distance, loop.track.distance_m, loop.track.lat)
        longitude = np.interp(distance, loop.track.distance_m, loop.track.lon)
        return irradiance.ghi_at_coordinates(latitude, longitude, clock_s, day=1)

    strategy = choose_loop_strategy(
        loops=loops,
        remaining_time_s=remaining_s,
        starting_soc_J=loop_start_soc_J,
        min_soc_J=min_soc_J,
        average_speed_mps=config.vmin,
        loop_hold_s=config.loop_hold_s,
        clock_start_s=loop_start_clock_s,
        latest_loop_start_s=latest_loop_start_s,
        ghi_fn=loop_ghi_fn,
        params=params,
        hold_charge_fn=lambda soc, clock, duration: _charge_at_position(
            soc,
            clock,
            duration,
            route_slice.total_distance_m,
            day=1,
            config=config,
            params=params,
            irradiance=irradiance,
        ),
    )
    res.traces["loop_strategy"] = strategy

    log(f"{'-' * 50}")
    log("Optional Loop Strategy")
    log(f"{'-' * 50}")
    log(f"Location:              {destination_stop.name}")
    log(f"Required hold:         {hold_s / 60:.1f} min")
    log(f"Loop distance:         {strategy.official_distance_m / 1000:.2f} km")
    log(f"Loop elapsed:          {strategy.elapsed_s / 3600:.2f} h")
    if strategy.actions:
        log("Recommended loops:")
        for summary in _summarize_loop_actions(strategy.actions):
            log(
                f"- {summary['count']} x {summary['name']} "
                f"({summary['kind']}): {summary['distance_km']:.2f} km total, "
                f"{summary['drive_min']:.1f} min driving, "
                f"{summary['hold_min']:.1f} min hold"
            )
        log("Lap order:")
        for idx, action in enumerate(strategy.actions, 1):
            log(
                f"{idx}. {action.loop_name} ({action.loop_kind}, "
                f"{action.speed_mps:.2f} m/s)"
            )
    else:
        log("No valid full loops selected.")
    if strategy.rejected_reasons:
        log("Rejected loop attempts:")
        for reason in dict.fromkeys(strategy.rejected_reasons):
            log(f"- {reason}")


def _charge_at_position(
    soc_J,
    clock_start_s,
    duration_s,
    route_distance_m,
    *,
    day,
    config,
    params,
    irradiance,
):
    """Apply stationary midpoint solar charging at a fixed route position."""
    if not config.enable_stationary_charging or duration_s <= 0.0:
        return float(soc_J)
    steps = max(1, int(np.ceil(duration_s / max(config.integration_dt, 1e-9))))
    dt = duration_s / steps
    clock_s = clock_start_s + (np.arange(steps, dtype=float) + 0.5) * dt
    ghi = irradiance.ghi(route_distance_m, clock_s, day=day)
    power_W = solar_power(ghi, params.solar_area, params.panel_eff)
    return float(np.clip(soc_J + np.sum(power_W * dt), 0.0, params.bat_max_energy))


def _elapsed_to_distance(res: SimResult, distance_m: float, dt: float) -> float:
    del dt  # retained in the signature for compatibility with older callers
    distances = res.traces["distance_m"]
    time_s = res.traces["time_s"]
    hits = np.flatnonzero(distances >= distance_m)
    if len(hits):
        return float(time_s[hits[0]])
    return float(time_s[-1])


def _loop_close_seconds(destination_stop, config: SimConfig) -> float:
    close_time = (
        config.stage_close_time
        if destination_stop.kind == "stage_stop"
        else config.loop_close_time
    )
    if close_time:
        return float(time_to_seconds(close_time))
    return float(time_to_seconds(config.driving_end_time))


def _summarize_loop_actions(actions):
    summaries = defaultdict(
        lambda: {
            "count": 0,
            "name": "",
            "kind": "",
            "distance_km": 0.0,
            "drive_min": 0.0,
            "hold_min": 0.0,
        }
    )
    for action in actions:
        key = (action.loop_id, action.loop_kind)
        summary = summaries[key]
        summary["count"] += 1
        summary["name"] = action.loop_name
        summary["kind"] = action.loop_kind
        summary["distance_km"] += action.distance_m / 1000.0
        summary["drive_min"] += action.duration_s / 60.0
        summary["hold_min"] += action.hold_s / 60.0
    return list(summaries.values())
