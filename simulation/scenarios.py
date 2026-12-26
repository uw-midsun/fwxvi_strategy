"""Scenario runners for test and race day simulations.

Date: 2025-11-25
Author: Midnight Sun Team #24 - MSXVI
Group: Strategy_XVI
"""

from __future__ import annotations
from datetime import date, datetime, time
import numpy as np
from pathlib import Path
from typing import Callable, Optional
from collections import defaultdict

if __package__:
    from .config import SimConfig
    from .irradiance import ConstantIrradiance, DisabledIrradiance
    from .loop_strategy import choose_loop_strategy
    from .mock_data import load_mock_csv, load_mock_yaml
    from .route import (
        ASC_2026_IMPOUND_END_S,
        ASC_2026_IMPOUND_START_S,
        ASC_2026_LOOP_HOLD_S,
        ASC_2026_MAX_SPEED_MPS,
        ASC_2026_MIN_HIGHWAY_SPEED_MPS,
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
else:  # pragma: no cover - supports running from simulation/
    from config import SimConfig
    from irradiance import ConstantIrradiance, DisabledIrradiance
    from loop_strategy import choose_loop_strategy
    from mock_data import load_mock_csv, load_mock_yaml
    from route import (
        ASC_2026_IMPOUND_END_S,
        ASC_2026_IMPOUND_START_S,
        ASC_2026_LOOP_HOLD_S,
        ASC_2026_MAX_SPEED_MPS,
        ASC_2026_MIN_HIGHWAY_SPEED_MPS,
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
    initial_soc_J = config.initial_soc * params.bat_max_energy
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
        initial_soc_J=initial_soc_J,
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
        initial_soc_J=initial_soc_J,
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
    _validate_asc_2026_operating_limits(config)
    log("Loading ASC 2026 race day scenario...")
    route_dir = _route_dir(config)
    route = load_asc_2026_route(route_dir)
    route_slice = _selected_route_slice(route, config)
    _validate_official_start_floor(route, route_slice, config)
    log(f"Selected route: {route_slice.label}")
    log(f"Selected distance: {route_slice.total_distance_m / 1000:.2f} km")
    if config.open_ended_route:
        boundary = route.stop_by_id(route_slice.end_stop_id)
        log(
            "No endpoint selected: maximizing safe official-route progress "
            f"toward the next Stage Point, {boundary.name}."
        )
    if config.route_selection_mode == "coordinates":
        log(
            "GPS snap offsets: "
            f"start {route_slice.start_snap_distance_m:.1f} m, "
            f"end {route_slice.end_snap_distance_m:.1f} m"
        )

    dist_m = route_slice.distance_m
    elevation_m = route_slice.elevation_m

    driving_end_clock_s = _effective_driving_end_clock_s(route, route_slice, config)
    clock_start_s = time_to_seconds(config.driving_start_time)
    driving_window_s = driving_end_clock_s - clock_start_s
    if driving_window_s <= 0.0:
        raise ValueError(
            "The selected driving start is at or after the applicable official "
            "Stage Close Time."
        )
    effective_end_time = seconds_to_clock(driving_end_clock_s)
    log(
        "Driving window: "
        f"{config.driving_start_time}-{effective_end_time} "
        f"({driving_window_s / 3600:.1f} h)"
    )
    irradiance = _prepare_raceday_irradiance(route_slice, config, days=1, log=log)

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

    open_ended_checkpoints = (
        _intermediate_checkpoints(route, route_slice) if config.open_ended_route else []
    )
    checkpoint_delays_s: dict[str, float] = {}

    def ghi_fn(d, clock_s=None):
        distance = np.asarray(d, dtype=float)
        if clock_s is None:
            clock_s = clock_start_s + np.zeros_like(distance)
        effective_clock_s = np.asarray(clock_s, dtype=float)
        if open_ended_checkpoints:
            hold_offset_s = np.zeros_like(distance)
            for stop, checkpoint_distance_m in open_ended_checkpoints:
                hold_offset_s += (
                    distance > checkpoint_distance_m + 1.0
                ) * checkpoint_delays_s.get(
                    stop.id, _mandatory_hold_seconds(stop, config)
                )
            effective_clock_s = effective_clock_s + hold_offset_s
        return irradiance.ghi(distance, effective_clock_s, day=1)

    # Setup simulation
    dt = config.dt
    params = config.vehicle_params()
    initial_soc_J = config.initial_soc * params.bat_max_energy
    log(f"Starting SOC: {config.initial_soc * 100.0:.1f}%")

    optimization_method = None
    if not _is_feasible_completion_method(method):
        _require_optimizer()
        optimization_method = canonical_optimization_method(method)
    cleared_checkpoints = []
    if config.open_ended_route:
        best_vs, best_obj, cleared_checkpoints = _find_open_ended_route_profile(
            route=route,
            route_slice=route_slice,
            config=config,
            driving_window_s=driving_window_s,
            theta_fn=theta_fn,
            ghi_fn=ghi_fn,
            params=params,
            log=log,
            iter_log_fn=iter_log_fn,
            optimization_method=optimization_method,
            checkpoint_delays_s=checkpoint_delays_s,
        )
    else:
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
        initial_soc_J=initial_soc_J,
    )
    res.traces["route_distance_m"] = route_slice.distance_m
    res.traces["route_elevation_m"] = route_slice.elevation_m
    res.traces["route_grade_deg"] = route_slice.grade_deg
    res.traces["route_label"] = route_slice.label
    res.traces["route_start_distance_m"] = route_slice.start_route_distance_m
    res.traces["route_end_distance_m"] = route_slice.end_route_distance_m
    res, hold_events = _apply_checkpoint_holds(
        res,
        cleared_checkpoints,
        config,
        params,
        irradiance,
    )
    res.traces["intermediate_hold_events"] = hold_events
    res.traces["intermediate_hold_s"] = float(
        sum(event["mandatory_hold_s"] for event in hold_events)
    )
    res.traces["intermediate_stop_s"] = float(
        sum(event["duration_s"] for event in hold_events)
    )
    if hold_events:
        charging_note = (
            "with stationary solar charging"
            if config.enable_stationary_charging
            else "without stationary charging"
        )
        log(
            f"Applied {len(hold_events)} mandatory checkpoint "
            f"{'hold' if len(hold_events) == 1 else 'holds'} "
            f"({res.traces['intermediate_hold_s'] / 60:.0f} min mandatory; "
            f"{res.traces['intermediate_stop_s'] / 60:.0f} min total control time, "
            f"{charging_note})."
        )
    planned_distance_m = min(res.final_distance_m, route_slice.total_distance_m)
    res.traces["predicted_stop_latitude"] = float(
        np.interp(planned_distance_m, route_slice.distance_m, route_slice.lat)
    )
    res.traces["predicted_stop_longitude"] = float(
        np.interp(planned_distance_m, route_slice.distance_m, route_slice.lon)
    )
    if route_slice.start_route_distance_m is not None:
        res.traces["predicted_stop_route_distance_m"] = (
            route_slice.start_route_distance_m + planned_distance_m
        )
    res.traces["irradiance"] = dict(irradiance.metadata)
    plot_slice = route_slice.interpolated(spacing_m=250.0)
    res.traces["route_plot_distance_m"] = plot_slice.distance_m
    res.traces["route_plot_elevation_m"] = plot_slice.elevation_m
    res.traces["route_plot_grade_deg"] = plot_slice.grade_deg
    _attach_vehicle_metadata(res, params)

    log(
        "Predicted stopping GPS: "
        f"{res.traces['predicted_stop_latitude']:.6f}, "
        f"{res.traces['predicted_stop_longitude']:.6f}"
    )

    _print_results(res, best_vs, params, log_fn=log)
    if config.enable_optional_loops:
        _run_loop_strategy(
            route,
            route_slice,
            config,
            res,
            best_vs,
            params,
            irradiance,
            log,
            elapsed_offset_s=res.traces["intermediate_stop_s"],
        )

    return res


def run_constant_speed_scenario(
    config: SimConfig,
    *,
    speed_kmh: float,
    drive_mode: str,
    flat_distance_km: float | None = None,
    start_latitude: float | None = None,
    start_longitude: float | None = None,
    end_latitude: float | None = None,
    end_longitude: float | None = None,
    irradiance_source: str = "constant",
    constant_irradiance_w_m2: float = 800.0,
    log_fn: Optional[Callable[[str], None]] = None,
) -> SimResult:
    """Run a constant-speed model check over a flat or GPS route.

    A constant GHI value supports either drive type. A frozen Solcast route
    forecast is available for GPS drives. Speeds enter through the
    operator-facing km/h boundary and are converted to m/s only for the shared
    physics engine.
    """
    log = log_fn or print
    config.validate()

    speed_kmh = float(speed_kmh)
    if not np.isfinite(speed_kmh) or speed_kmh <= 0.0:
        raise ValueError("Constant speed must be a finite positive value in km/h.")
    speed_mps = speed_kmh / 3.6

    route_slice = None
    if drive_mode == "flat":
        if flat_distance_km is None:
            raise ValueError("Enter a flat-track distance.")
        flat_distance_km = float(flat_distance_km)
        if not np.isfinite(flat_distance_km) or flat_distance_km <= 0.0:
            raise ValueError("Flat-track distance must be a finite positive value.")
        distance_m = flat_distance_km * 1000.0
        route_distance_m = np.asarray([0.0, distance_m], dtype=float)
        route_elevation_m = np.zeros(2, dtype=float)
        route_grade_deg = np.zeros(2, dtype=float)
        route_label = f"Flat track · {flat_distance_km:g} km"

        def theta_fn(start_distance_m, _end_distance_m):
            return np.zeros_like(np.asarray(start_distance_m, dtype=float))

        theta_fn.breakpoints_m = route_distance_m
        log(f"Drive: flat track, {flat_distance_km:g} km")
    elif drive_mode == "gps":
        coordinates = (
            start_latitude,
            start_longitude,
            end_latitude,
            end_longitude,
        )
        if any(value is None for value in coordinates):
            raise ValueError("Enter start and end GPS coordinates.")
        route = load_asc_2026_route(_route_dir(config))
        route_slice = route.route_slice_between_coordinates(
            float(start_latitude),
            float(start_longitude),
            float(end_latitude),
            float(end_longitude),
            max_snap_distance_m=config.route_snap_max_distance_m,
            allow_intermediate_stops=True,
        )
        distance_m = route_slice.total_distance_m
        route_distance_m = route_slice.distance_m
        route_elevation_m = route_slice.elevation_m
        route_grade_deg = route_slice.grade_deg
        route_label = route_slice.label

        def theta_fn(start_distance_m, end_distance_m):
            return interval_grade_angles(
                start_distance_m,
                end_distance_m,
                route_distance_m,
                route_elevation_m,
            )

        theta_fn.breakpoints_m = route_distance_m
        log(f"Drive: GPS route, {distance_m / 1000.0:.2f} km")
        log(
            "GPS snap offsets: "
            f"start {route_slice.start_snap_distance_m:.1f} m, "
            f"end {route_slice.end_snap_distance_m:.1f} m"
        )
    else:
        raise ValueError("Drive type must be flat or GPS.")

    params = config.vehicle_params()
    initial_soc_J = config.initial_soc * params.bat_max_energy
    duration_s = distance_m / speed_mps
    clock_start_s = time_to_seconds(config.driving_start_time)

    if irradiance_source == "constant":
        irradiance = ConstantIrradiance(constant_irradiance_w_m2)
        log(f"Solar input: constant {irradiance.ghi_W_m2:.1f} W/m²")
    elif irradiance_source == "solcast":
        if route_slice is None:
            raise ValueError("Solcast irradiance requires a GPS track section.")
        irradiance = prepare_route_irradiance(
            route_slice,
            config,
            days=1,
            log_fn=log,
        )
        log("Solar input: frozen Solcast route forecast")
    else:
        raise ValueError("Irradiance source must be constant or Solcast.")

    def ghi_fn(distance, clock_s=None):
        distance = np.asarray(distance, dtype=float)
        if clock_s is None:
            clock_s = np.full_like(distance, clock_start_s)
        return irradiance.ghi(distance, clock_s, day=1)

    log("Constant-speed model check")
    log(f"Speed: {speed_kmh:.1f} km/h")
    log(f"Starting SOC: {config.initial_soc * 100.0:.1f}%")

    res = simulate(
        np.asarray([speed_mps], dtype=float),
        duration_s,
        0.0,
        theta_fn,
        ghi_fn,
        params,
        integration_dt=config.integration_dt,
        clock_start_s=clock_start_s,
        initial_soc_J=initial_soc_J,
    )
    res.traces["simulation_kind"] = "constant_speed"
    res.traces["constant_speed_kmh"] = speed_kmh
    res.traces["drive_mode"] = drive_mode
    res.traces["route_distance_m"] = route_distance_m
    res.traces["route_elevation_m"] = route_elevation_m
    res.traces["route_grade_deg"] = route_grade_deg
    res.traces["route_label"] = route_label
    res.traces["irradiance"] = dict(irradiance.metadata)
    if route_slice is not None:
        res.traces["route_start_distance_m"] = route_slice.start_route_distance_m
        res.traces["route_end_distance_m"] = route_slice.end_route_distance_m
        plot_slice = route_slice.interpolated(spacing_m=250.0)
        res.traces["route_plot_distance_m"] = plot_slice.distance_m
        res.traces["route_plot_elevation_m"] = plot_slice.elevation_m
        res.traces["route_plot_grade_deg"] = plot_slice.grade_deg
    _attach_vehicle_metadata(res, params)

    final_soc_pct = res.final_soc_J / params.bat_max_energy * 100.0
    soc_loss_points = (initial_soc_J - res.final_soc_J) / params.bat_max_energy * 100.0
    energy_use_wh = wh_from_joules(initial_soc_J - res.final_soc_J)
    log(f"{'-' * 50}")
    log("Constant-Speed Check Results")
    log(f"{'-' * 50}")
    log(f"Track:                 {route_label}")
    log(f"Distance:              {res.final_distance_m / 1000.0:.2f} km")
    log(f"Elapsed time:          {duration_s / 60.0:.1f} min")
    log(f"Irradiance:            {float(np.mean(res.traces['ghi'])):.1f} W/m² average")
    log(f"Final SOC:             {final_soc_pct:.2f}%")
    log(f"SOC loss:              {soc_loss_points:.2f} percentage points")
    log(f"Net battery use:       {energy_use_wh:.2f} Wh")
    if res.final_soc_J < 0.0:
        log("Battery depleted before the end of the requested drive.")
    log(f"{'-' * 50}")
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
    initial_soc_J = float(np.asarray(res.traces["Ebat_J"], dtype=float)[0])
    log(f"Initial battery:       {wh_from_joules(initial_soc_J):.2f} Wh")
    log(
        f"Net battery use:       {wh_from_joules(initial_soc_J - res.final_soc_J):.2f} Wh"
    )
    log(f"Average speed:         {np.mean(best_vs) * 3.6:.2f} km/h")
    log(f"Min speed:             {np.min(best_vs) * 3.6:.2f} km/h")
    log(f"Max speed:             {np.max(best_vs) * 3.6:.2f} km/h")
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
            "Numerical route optimization requires a compatible scipy/numpy "
            "install; Feasible Completion remains available."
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
    initial_soc_J = config.initial_soc * params.bat_max_energy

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
            initial_soc_J=initial_soc_J,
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
            initial_soc_J=initial_soc_J,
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
            initial_soc_J=initial_soc_J,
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
            f"avg_v={required_avg_mps * 3.6:.2f} km/h | "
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
            initial_soc_J=initial_soc_J,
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
            initial_soc_J=initial_soc_J,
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
            initial_soc_J=initial_soc_J,
        )
        if safe_fallback is not None and (
            best_partial is None
            or safe_fallback[1].final_distance_m > best_partial[1].final_distance_m
        ):
            best_partial = safe_fallback

    if optimization_method is not None:
        log(
            f"Maximizing safe route progress using {optimization_method} because "
            "the selected endpoint is infeasible."
        )
        try:
            return _optimize_route_progress(
                config,
                route_distance_m,
                max_steps,
                theta_fn,
                ghi_fn,
                params,
                clock_start_s,
                optimization_method,
                iter_log_fn,
            )
        except OptimizationInfeasibleError as exc:
            log(
                "Numerical maximum-progress search was infeasible; retaining "
                f"the best verified constant-speed fallback. Details: {exc}"
            )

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
        initial_soc_J=config.initial_soc * params.bat_max_energy,
        global_max_iter=global_max_iter,
    )
    return optimize_velocity(
        opt_cfg,
        theta_fn,
        ghi_fn,
        params,
        iter_log_fn=iter_log_fn,
    )


def _optimize_route_progress(
    config: SimConfig,
    route_distance_m: float,
    max_steps: int,
    theta_fn,
    ghi_fn,
    params: VehicleParams,
    clock_start_s: float,
    optimization_method: str,
    iter_log_fn,
):
    """Maximize safe distance without allowing a profile past the route cap."""
    _require_optimizer()
    progress_steps = max_steps
    if config.vmin > 0.0:
        route_limited_steps = int(
            np.floor(route_distance_m / (config.vmin * config.dt) + 1.0e-12)
        )
        progress_steps = min(progress_steps, route_limited_steps)
    if progress_steps < 1:
        raise OptimizationInfeasibleError(
            "The selected endpoint is closer than one minimum-speed timestep."
        )

    opt_cfg = OptimizeConfig(
        dt=config.dt,
        horizon=progress_steps * config.dt,
        d0=0.0,
        vmin=config.vmin,
        vmax=config.vmax,
        method=optimization_method,
        max_iter=config.max_iter,
        min_soc=config.min_soc,
        max_distance=route_distance_m,
        integration_dt=config.integration_dt,
        clock_start_s=clock_start_s,
        initial_soc_J=config.initial_soc * params.bat_max_energy,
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
    initial_soc_J: float,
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
        initial_soc_J=initial_soc_J,
    )
    if np.min(safe_result.traces["Ebat_raw_J"]) < min_soc_J - tolerance_J:
        raise RuntimeError(
            "Internal error: computed partial profile violates SOC reserve."
        )
    return safe_speeds, safe_result


def _selected_route_slice(route, config: SimConfig):
    if config.open_ended_route:
        if config.route_selection_mode == "stops":
            return route.route_slice_to_next_stage(config.selected_start_stop_id)
        if config.route_selection_mode == "coordinates":
            return route.route_slice_from_coordinate_to_next_stage(
                config.selected_start_latitude,
                config.selected_start_longitude,
                max_snap_distance_m=config.route_snap_max_distance_m,
            )
        raise ValueError(
            f"Unsupported route selection mode: {config.route_selection_mode}"
        )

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
                "timeline. Choose adjacent controls or use GPS locations within "
                "one control interval."
            )
        return route.route_slice(
            config.selected_start_stop_id, config.selected_end_stop_id
        )
    if config.route_selection_mode == "coordinates":
        return route.route_slice_between_coordinates(
            config.selected_start_latitude,
            config.selected_start_longitude,
            config.selected_end_latitude,
            config.selected_end_longitude,
            max_snap_distance_m=config.route_snap_max_distance_m,
        )
    raise ValueError(f"Unsupported route selection mode: {config.route_selection_mode}")


def _validate_asc_2026_operating_limits(config: SimConfig) -> None:
    """Reject global bounds that directly contradict ASC Regs 12.21/12.22."""
    if config.race_timezone != "America/Chicago":
        raise ValueError(
            "All ASC 2026 Route Book times use US Central Time; set the race "
            "timezone to America/Chicago."
        )
    tolerance_mps = 1.0e-9
    if config.vmax > ASC_2026_MAX_SPEED_MPS + tolerance_mps:
        raise ValueError(
            "ASC 2026 limits solar cars to 65 mph (104.6 km/h); reduce the "
            "maximum strategy speed."
        )
    if config.vmin < ASC_2026_MIN_HIGHWAY_SPEED_MPS - tolerance_mps:
        raise ValueError(
            "ASC 2026 requires at least 20 mph (32.2 km/h) on roads posted "
            "60 mph or higher. The current route model has no per-road speed "
            "map, so its global minimum cannot be lower."
        )


def _event_seconds(value: datetime, config: SimConfig) -> float:
    """Return a published Central-time event datetime on the run's clock axis."""
    run_date = date.fromisoformat(config.race_start_date)
    origin = datetime.combine(run_date, time.min)
    return float((value - origin).total_seconds())


def seconds_to_clock(seconds: float) -> str:
    """Format a clock-axis value as a 24-hour local time."""
    seconds = int(round(seconds)) % (24 * 3600)
    hours, remainder = divmod(seconds, 3600)
    minutes = remainder // 60
    return f"{hours:02d}:{minutes:02d}"


def _mandatory_hold_seconds(stop, config: SimConfig) -> float:
    if stop.timing is not None and stop.timing.mandatory_hold_s > 0.0:
        return float(stop.timing.mandatory_hold_s)
    if stop.kind == "stage_stop":
        return float(config.stage_hold_s)
    return float(config.checkpoint_hold_s)


def _validate_official_start_floor(route, route_slice, config: SimConfig) -> None:
    """Prevent a new Base Leg plan from departing before its published floor."""
    try:
        start_stop = route.stop_by_id(route_slice.start_stop_id)
    except KeyError:
        return
    timing = start_stop.timing
    if timing is None:
        return

    floor = (
        timing.earliest_release_at
        if start_stop.kind == "checkpoint"
        else timing.next_stage_start_at
    )
    if floor is None or floor.date().isoformat() != config.race_start_date:
        return
    if time_to_seconds(config.driving_start_time) < _event_seconds(floor, config):
        label = (
            "Earliest Release Time"
            if start_stop.kind == "checkpoint"
            else "Stage Start Time"
        )
        raise ValueError(
            f"{start_stop.name} has a published {label} of "
            f"{floor.strftime('%H:%M')} US Central on {floor.date().isoformat()}."
        )


def _effective_driving_end_clock_s(route, route_slice, config: SimConfig) -> float:
    """Cap Stage completion at the published close while preserving live reruns."""
    configured_end_s = float(time_to_seconds(config.driving_end_time))
    try:
        destination = route.stop_by_id(route_slice.end_stop_id)
    except KeyError:
        return configured_end_s
    timing = destination.timing
    if (
        destination.kind not in {"stage_stop", "finish"}
        or timing is None
        or timing.close_at is None
        or timing.close_at.date().isoformat() != config.race_start_date
    ):
        return configured_end_s
    return min(configured_end_s, _event_seconds(timing.close_at, config))


def _intermediate_checkpoints(route, route_slice):
    """Return checkpoint stops and their distances within a selected slice."""
    if route_slice.start_route_distance_m is None:
        return []
    start_distance_m = float(route_slice.start_route_distance_m)
    end_distance_m = start_distance_m + route_slice.total_distance_m
    checkpoints = []
    for stop in route.stops:
        if (
            stop.kind == "checkpoint"
            and stop.route_distance_m is not None
            and start_distance_m + 1.0 < stop.route_distance_m < end_distance_m - 1.0
        ):
            checkpoints.append((stop, float(stop.route_distance_m - start_distance_m)))
    return checkpoints


def _find_open_ended_route_profile(
    *,
    route,
    route_slice,
    config,
    driving_window_s,
    theta_fn,
    ghi_fn,
    params,
    log,
    iter_log_fn,
    optimization_method,
    checkpoint_delays_s,
):
    """Maximize legal Stage progress with stop-aware official control timing."""
    checkpoints = _intermediate_checkpoints(route, route_slice)
    applied_checkpoints = []
    best_legal = None

    for _ in range(max(4, 4 * (len(checkpoints) + 1))):
        applied_delay_s = sum(
            checkpoint_delays_s.get(stop.id, 0.0) for stop, _ in applied_checkpoints
        )
        moving_window_s = driving_window_s - applied_delay_s
        if moving_window_s < config.dt and applied_checkpoints:
            prior_delay_s = 0.0
            limiting_index = len(applied_checkpoints) - 1
            for index, (stop, _) in enumerate(applied_checkpoints):
                stop_delay_s = checkpoint_delays_s.get(stop.id, 0.0)
                if driving_window_s - prior_delay_s - stop_delay_s < config.dt:
                    limiting_index = index
                    break
                prior_delay_s += stop_delay_s
            checkpoint, checkpoint_distance_m = checkpoints[limiting_index]
            log(
                f"Official release timing at {checkpoint.name} leaves no legal "
                "same-day time to continue; planning arrival at the control."
            )
            best_vs, best_obj = _find_route_completion_profile(
                config=config,
                route_distance_m=checkpoint_distance_m,
                driving_window_s=driving_window_s - prior_delay_s,
                theta_fn=theta_fn,
                ghi_fn=ghi_fn,
                params=params,
                log=log,
                iter_log_fn=iter_log_fn,
                optimization_method=optimization_method,
            )
            retained_delays_s = {
                stop.id: checkpoint_delays_s.get(stop.id, 0.0)
                for stop, _ in checkpoints[:limiting_index]
            }
            checkpoint_delays_s.clear()
            checkpoint_delays_s.update(retained_delays_s)
            return best_vs, best_obj, checkpoints[:limiting_index]
        if moving_window_s < config.dt:
            raise RuntimeError("Less than one driving timestep remains.")
        if applied_checkpoints and applied_delay_s > 0.0:
            log(
                f"Reserving {applied_delay_s / 60:.0f} min of official control "
                f"time at {len(applied_checkpoints)} passed "
                f"{'checkpoint' if len(applied_checkpoints) == 1 else 'checkpoints'}."
            )

        best_vs, best_obj = _find_route_completion_profile(
            config=config,
            route_distance_m=route_slice.total_distance_m,
            driving_window_s=moving_window_s,
            theta_fn=theta_fn,
            ghi_fn=ghi_fn,
            params=params,
            log=log,
            iter_log_fn=iter_log_fn,
            optimization_method=optimization_method,
        )
        preview = simulate(
            best_vs,
            config.dt,
            0.0,
            theta_fn,
            ghi_fn,
            params,
            integration_dt=config.integration_dt,
            clock_start_s=time_to_seconds(config.driving_start_time),
            initial_soc_J=config.initial_soc * params.bat_max_energy,
        )
        cleared_count = sum(
            preview.final_distance_m > checkpoint_distance_m + 1.0
            for _, checkpoint_distance_m in checkpoints
        )
        cleared_checkpoints = checkpoints[:cleared_count]
        control_events = _checkpoint_events_for_result(
            preview, cleared_checkpoints, config
        )
        revised_delays_s = {stop.id: 0.0 for stop, _ in cleared_checkpoints}
        revised_delays_s.update(
            {event["stop_id"]: event["duration_s"] for event in control_events}
        )
        previous_ids = [stop.id for stop, _ in applied_checkpoints]
        revised_ids = [stop.id for stop, _ in cleared_checkpoints]
        delays_stable = previous_ids == revised_ids and all(
            abs(
                checkpoint_delays_s.get(stop_id, 0.0)
                - revised_delays_s.get(stop_id, 0.0)
            )
            <= 1.0
            for stop_id in set(previous_ids) | set(revised_ids)
        )
        checkpoint_delays_s.clear()
        checkpoint_delays_s.update(revised_delays_s)
        if delays_stable:
            return best_vs, best_obj, cleared_checkpoints
        elapsed_s = preview.traces["time_s"][-1] + sum(revised_delays_s.values())
        if (
            previous_ids == revised_ids
            and elapsed_s <= driving_window_s
            and (best_legal is None or preview.final_distance_m > best_legal[0])
        ):
            best_legal = (
                preview.final_distance_m,
                best_vs,
                best_obj,
                cleared_checkpoints,
                revised_delays_s,
            )
        if cleared_count >= len(applied_checkpoints):
            applied_checkpoints = cleared_checkpoints
            continue

        # The reduced driving window reaches the next checkpoint but cannot
        # legally continue after serving its hold. Finishing at that control
        # is still valid and requires no same-day hold there.
        checkpoint, checkpoint_distance_m = checkpoints[cleared_count]
        log(
            f"Range is checkpoint-limited; planning arrival at {checkpoint.name} "
            "without assuming time to depart after its mandatory hold."
        )
        prior_delay_s = sum(
            revised_delays_s.get(stop.id, 0.0)
            for stop, _ in checkpoints[:cleared_count]
        )
        moving_window_s = driving_window_s - prior_delay_s
        best_vs, best_obj = _find_route_completion_profile(
            config=config,
            route_distance_m=checkpoint_distance_m,
            driving_window_s=moving_window_s,
            theta_fn=theta_fn,
            ghi_fn=ghi_fn,
            params=params,
            log=log,
            iter_log_fn=iter_log_fn,
            optimization_method=optimization_method,
        )
        preview = simulate(
            best_vs,
            config.dt,
            0.0,
            theta_fn,
            ghi_fn,
            params,
            integration_dt=config.integration_dt,
            clock_start_s=time_to_seconds(config.driving_start_time),
            initial_soc_J=config.initial_soc * params.bat_max_energy,
        )
        actually_cleared = [
            item for item in checkpoints if preview.final_distance_m > item[1] + 1.0
        ]
        checkpoint_delays_s.clear()
        checkpoint_delays_s.update(
            {
                stop.id: revised_delays_s.get(stop.id, 0.0)
                for stop, _ in actually_cleared
            }
        )
        return best_vs, best_obj, actually_cleared

    if best_legal is None:
        raise RuntimeError("Open-ended checkpoint planning did not converge.")
    log("Control holds keep changing with arrival time; using the best legal plan.")
    _, best_vs, best_obj, cleared_checkpoints, delays_s = best_legal
    checkpoint_delays_s.clear()
    checkpoint_delays_s.update(delays_s)
    return best_vs, best_obj, cleared_checkpoints


def _checkpoint_events_for_result(res, checkpoints, config):
    """Build control-stop events from actual arrivals and published release rules."""
    if not checkpoints:
        return []
    distance_m = np.asarray(res.traces.get("distance_m", []), dtype=float)
    clock_s = np.asarray(res.traces.get("clock_s", []), dtype=float)
    point_count = min(len(distance_m), len(clock_s))
    if point_count < 2:
        return []

    elapsed_control_s = 0.0
    events = []
    for stop, checkpoint_distance_m in checkpoints:
        moving_arrival_s = float(
            np.interp(
                checkpoint_distance_m,
                distance_m[:point_count],
                clock_s[:point_count],
            )
        )
        arrival_s = moving_arrival_s + elapsed_control_s
        timing = stop.timing
        mandatory_hold_s = _mandatory_hold_seconds(stop, config)
        official_arrival_s = arrival_s
        if timing is not None and timing.open_at is not None:
            official_arrival_s = max(
                official_arrival_s, _event_seconds(timing.open_at, config)
            )
        if timing is not None and timing.close_at is not None:
            close_s = _event_seconds(timing.close_at, config)
            if arrival_s > close_s:
                # Reg 12.14.C: after close the control is no longer a mandatory
                # stop and the team should immediately continue on route.
                continue

        mandatory_release_s = official_arrival_s + mandatory_hold_s
        release_s = mandatory_release_s
        if timing is not None and timing.earliest_release_at is not None:
            release_s = max(
                release_s, _event_seconds(timing.earliest_release_at, config)
            )
        duration_s = max(0.0, release_s - arrival_s)
        event = {
            "stop_id": stop.id,
            "name": stop.name,
            "distance_m": float(checkpoint_distance_m),
            "start_clock_s": float(arrival_s),
            "official_arrival_clock_s": float(official_arrival_s),
            "duration_s": float(duration_s),
            "mandatory_hold_s": float(mandatory_hold_s),
            "pre_open_wait_s": float(max(0.0, official_arrival_s - arrival_s)),
            "release_wait_s": float(max(0.0, release_s - mandatory_release_s)),
        }
        events.append(event)
        elapsed_control_s += duration_s
    return events


def _apply_checkpoint_holds(res, checkpoints, config, params, irradiance):
    """Apply legal intermediate control stops and stationary solar charging."""
    if not checkpoints:
        return res, []
    distance_m = np.asarray(res.traces.get("distance_m", []), dtype=float)
    clock_s = np.asarray(res.traces.get("clock_s", []), dtype=float)
    raw_energy_J = np.asarray(res.traces.get("Ebat_raw_J", []), dtype=float).copy()
    net_energy_J = np.asarray(res.traces.get("E_net_J", []), dtype=float)
    point_count = min(len(distance_m), len(clock_s), len(raw_energy_J))
    if point_count < 2:
        return res, []

    checkpoint_by_boundary = {}
    events = _checkpoint_events_for_result(res, checkpoints, config)
    for event in events:
        boundary = int(
            np.searchsorted(
                distance_m[:point_count],
                event["distance_m"],
                side="left",
            )
        )
        boundary = min(max(boundary, 1), point_count - 1)
        checkpoint_by_boundary.setdefault(boundary, []).append(event)

    interval_count = min(point_count - 1, len(net_energy_J))
    adjusted_raw_J = raw_energy_J.copy()
    adjusted_raw_J[0] = raw_energy_J[0]
    for interval in range(interval_count):
        for event in checkpoint_by_boundary.get(interval, []):
            event["start_soc_J"] = float(adjusted_raw_J[interval])
            adjusted_raw_J[interval] = _charge_at_position(
                adjusted_raw_J[interval],
                event["start_clock_s"],
                event["duration_s"],
                event["distance_m"],
                day=1,
                config=config,
                params=params,
                irradiance=irradiance,
            )
            event["end_soc_J"] = float(adjusted_raw_J[interval])
        adjusted_raw_J[interval + 1] = min(
            params.bat_max_energy,
            adjusted_raw_J[interval] - net_energy_J[interval],
        )

    res.traces["Ebat_raw_J"] = adjusted_raw_J
    res.traces["Ebat_J"] = np.clip(adjusted_raw_J, 0.0, params.bat_max_energy)
    battery_energy_J = adjusted_raw_J[:-1] - adjusted_raw_J[1:]
    res.traces["E_battery_J"] = battery_energy_J
    timestep_s = np.diff(np.asarray(res.traces["time_s"], dtype=float))
    power_count = min(len(battery_energy_J), len(timestep_s))
    res.traces["P_battery_W"] = (
        battery_energy_J[:power_count] / timestep_s[:power_count]
    )
    energy_count = min(len(battery_energy_J), len(net_energy_J))
    curtailed_charge_J = np.maximum(
        battery_energy_J[:energy_count] - net_energy_J[:energy_count],
        0.0,
    )
    res.traces["E_curtailed_charge_J"] = curtailed_charge_J
    res.traces["P_curtailed_charge_W"] = (
        curtailed_charge_J[:power_count] / timestep_s[:power_count]
    )
    return res._replace(final_soc_J=float(adjusted_raw_J[-1])), events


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
    route,
    route_slice,
    config,
    res,
    best_vs,
    params,
    irradiance,
    log,
    *,
    elapsed_offset_s=0.0,
) -> None:
    if res.final_distance_m + 1.0 < route_slice.total_distance_m:
        log("Optional loops skipped: selected base route was not fully completed.")
        return

    destination_stop_id = route_slice.end_stop_id
    try:
        destination_stop = route.stop_by_id(destination_stop_id)
    except KeyError:
        log("Optional loops skipped: the selected GPS endpoint is not a control.")
        return
    loops = route.loops_for_stop(destination_stop_id)
    if not loops:
        log(f"No optional loops associated with {destination_stop.name}.")
        return

    elapsed_to_base_s = (
        _elapsed_to_distance(res, route_slice.total_distance_m, config.dt)
        + elapsed_offset_s
    )
    hold_s = _mandatory_hold_seconds(destination_stop, config)
    loop_hold_s = (
        ASC_2026_LOOP_HOLD_S
        if destination_stop.timing is not None
        else config.loop_hold_s
    )
    arrival_clock_s = time_to_seconds(config.driving_start_time) + elapsed_to_base_s
    official_arrival_clock_s = arrival_clock_s
    if (
        destination_stop.timing is not None
        and destination_stop.timing.open_at is not None
    ):
        official_arrival_clock_s = max(
            official_arrival_clock_s,
            _event_seconds(destination_stop.timing.open_at, config),
        )
    if (
        destination_stop.kind == "checkpoint"
        and destination_stop.timing is not None
        and destination_stop.timing.close_at is not None
        and arrival_clock_s > _event_seconds(destination_stop.timing.close_at, config)
    ):
        log("Optional loops skipped: the destination Checkpoint is closed.")
        return

    pre_open_wait_s = max(0.0, official_arrival_clock_s - arrival_clock_s)
    loop_close_s = _loop_close_seconds(destination_stop, config)
    loop_start_clock_s = official_arrival_clock_s + hold_s
    applicable_day_end_s = _effective_driving_end_clock_s(route, route_slice, config)
    remaining_s = applicable_day_end_s - loop_start_clock_s
    # Reg 12.16.A.1 prohibits starting a loop in the End of Day Grace Period.
    # Loop Close is a separate finish deadline, not the start of that grace.
    latest_loop_start_s = (
        time_to_seconds(config.driving_end_time) - config.end_of_day_grace_early_s
    )
    if remaining_s <= 0.0:
        log("Optional loops skipped: no time remains after required hold.")
        return

    min_soc_J = config.min_soc * params.bat_max_energy
    loop_start_soc_J = _charge_at_position(
        res.final_soc_J,
        arrival_clock_s,
        pre_open_wait_s + hold_s,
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

    loop_speed_mps = _loop_planning_speed(best_vs, config)
    strategy = choose_loop_strategy(
        loops=loops,
        remaining_time_s=remaining_s,
        starting_soc_J=loop_start_soc_J,
        min_soc_J=min_soc_J,
        average_speed_mps=loop_speed_mps,
        loop_hold_s=loop_hold_s,
        clock_start_s=loop_start_clock_s,
        latest_loop_start_s=latest_loop_start_s,
        loop_close_s=loop_close_s,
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
    res.traces["loop_required_hold_s"] = float(hold_s)
    res.traces["loop_pre_open_wait_s"] = float(pre_open_wait_s)
    res.traces["loop_start_clock_s"] = float(loop_start_clock_s)
    res.traces["loop_start_soc_J"] = float(loop_start_soc_J)
    res.traces["loop_destination_name"] = destination_stop.name
    res.traces["loop_strategy"] = strategy

    log(f"{'-' * 50}")
    log("Optional Loop Strategy")
    log(f"{'-' * 50}")
    log(f"Location:              {destination_stop.name}")
    if pre_open_wait_s:
        log(f"Wait for opening:      {pre_open_wait_s / 60:.1f} min")
    log(f"Required hold:         {hold_s / 60:.1f} min")
    log(f"Loop planning speed:   {loop_speed_mps * 3.6:.1f} km/h (base-route average)")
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
                f"{action.speed_mps * 3.6:.2f} km/h)"
            )
    else:
        log("No valid full loops selected.")
    if strategy.rejected_reasons:
        log("Rejected loop attempts:")
        for reason in dict.fromkeys(strategy.rejected_reasons):
            log(f"- {reason}")


def _loop_planning_speed(best_vs, config: SimConfig) -> float:
    """Use the optimized base-route pace as the optional-loop starting point."""
    speeds = np.asarray(best_vs, dtype=float).reshape(-1)
    speeds = speeds[np.isfinite(speeds)]
    if not len(speeds):
        return float(config.vmin)
    return float(np.clip(np.mean(speeds), config.vmin, config.vmax))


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
    local_clock_s = np.mod(clock_s, 24.0 * 3600.0)
    charge_allowed = (local_clock_s >= ASC_2026_IMPOUND_END_S) & (
        local_clock_s < ASC_2026_IMPOUND_START_S
    )
    if not np.any(charge_allowed):
        return float(soc_J)
    ghi = np.zeros_like(clock_s)
    ghi[charge_allowed] = irradiance.ghi(
        route_distance_m, clock_s[charge_allowed], day=day
    )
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
    if (
        destination_stop.timing is not None
        and destination_stop.timing.loop_close_at is not None
    ):
        return _event_seconds(destination_stop.timing.loop_close_at, config)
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
