"""Velocity-profile optimization for the MSXVI strategy simulator.

The public :func:`optimize_velocity` dispatcher keeps method selection in one
place and applies the same bounds, battery reserve, distance constraints, and
post-solve feasibility checks to every optimizer.

Date: 2025-11-09
Author: Midnight Sun Team #24 - MSXVI
Group: Strategy_XVI
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import itertools
import math
from typing import Callable, Tuple

import numpy as np

if __package__:
    from .simulation import SimResult, VehicleParams, simulate
else:  # pragma: no cover - supports running from simulation/
    from simulation import SimResult, VehicleParams, simulate


OptimizationResult = Tuple[np.ndarray, float]
LogFn = Callable[[str], None]

# Canonical values are deliberately suitable for storage in SimConfig.  Labels
# remain a GUI concern, but exposing this tuple lets clients populate choices
# without duplicating the supported-method list.
OPTIMIZATION_METHODS = (
    "SLSQP",
    "COBYLA",
    "differential_evolution",
    "exhaustive",
)

OPTIMIZATION_METHOD_LABELS = {
    "SLSQP": "SLSQP",
    "COBYLA": "COBYLA",
    "differential_evolution": "Differential Evolution",
    "exhaustive": "Exhaustive Grid (benchmark)",
}

_METHOD_ALIASES = {
    "slsqp": "SLSQP",
    "cobyla": "COBYLA",
    "differentialevolution": "differential_evolution",
    "differentialevolutionglobal": "differential_evolution",
    "de": "differential_evolution",
    "exhaustive": "exhaustive",
    "exhaustivegrid": "exhaustive",
    "grid": "exhaustive",
    "bruteforce": "exhaustive",
}

class OptimizationInfeasibleError(RuntimeError):
    """Raised when an optimizer evaluates candidates but verifies none feasible."""


@dataclass
class OptimizeConfig:
    """Configuration for velocity-profile optimization.

    ``soc_objective_weight`` is a small distance-mode tie-break expressed in
    metres per unit of final battery SOC.  The default therefore values a full
    battery by one metre and still overwhelmingly prioritizes race distance.

    ``global_max_iter`` independently caps population-based optimization so a
    GUI ``max_iter`` value intended for SLSQP cannot accidentally start a very
    large differential-evolution run.

    A ``target_distance`` is treated as route completion: the final distance
    must lie in ``[target_distance, target_distance + distance_tolerance_m]``.
    This prevents an energy-maximizing solver from deliberately stopping just
    short of the target by exploiting a symmetric numerical tolerance.
    """

    # fmt: off
    dt: float = 10.0
    horizon: float = 28800.0
    d0: float = 0.0
    vmin: float = 8.9
    vmax: float = 29.0
    method: str = "SLSQP"
    max_iter: int = 1000
    min_soc: float = 0.2
    max_distance: float | None = None
    target_distance: float | None = None
    integration_dt: float | None = None
    clock_start_s: float = 0.0
    initial_soc_J: float | None = None
    soc_objective_weight: float = 1.0
    distance_tolerance_m: float = 1.0
    solver_tolerance: float = 1.0e-7
    random_seed: int = 0
    population_size: int = 6
    global_max_iter: int = 80
    exhaustive_grid_size: int = 4
    exhaustive_max_profiles: int = 1_100_000
    constraint_penalty: float = 1.0e6
    # fmt: on


@dataclass(frozen=True)
class _ProfileEvaluation:
    """Simulation-derived values used by objectives and constraints."""

    speeds: np.ndarray
    result: SimResult
    objective: float
    min_soc_margin_J: float
    max_distance_margin_m: float | None
    target_distance_error_m: float | None


def available_optimization_methods() -> tuple[str, ...]:
    """Return canonical method names accepted by :func:`optimize_velocity`."""

    return OPTIMIZATION_METHODS


def canonical_optimization_method(method: str) -> str:
    """Normalize a user-facing optimizer name and reject unknown methods."""

    if not isinstance(method, str) or not method.strip():
        raise ValueError("Optimization method must be a non-empty string.")
    alias = "".join(character for character in method.lower() if character.isalnum())
    try:
        return _METHOD_ALIASES[alias]
    except KeyError as exc:
        choices = ", ".join(OPTIMIZATION_METHODS)
        raise ValueError(
            f"Unsupported optimization method {method!r}. Choose one of: {choices}."
        ) from exc


def validate_optimize_config(
    cfg: OptimizeConfig, params: VehicleParams | None = None
) -> int:
    """Validate optimizer inputs and return the exact number of speed steps.

    The simulator currently gives every decision variable the same ``dt``.
    Requiring an integral number of steps prevents a requested horizon from
    being silently shortened or extended.
    """

    _require_finite("dt", cfg.dt)
    _require_finite("horizon", cfg.horizon)
    _require_finite("d0", cfg.d0)
    _require_finite("vmin", cfg.vmin)
    _require_finite("vmax", cfg.vmax)
    _require_finite("min_soc", cfg.min_soc)
    _require_finite("clock_start_s", cfg.clock_start_s)
    _require_finite("soc_objective_weight", cfg.soc_objective_weight)
    _require_finite("distance_tolerance_m", cfg.distance_tolerance_m)
    _require_finite("solver_tolerance", cfg.solver_tolerance)
    _require_finite("constraint_penalty", cfg.constraint_penalty)

    if cfg.dt <= 0.0:
        raise ValueError("dt must be greater than zero.")
    if cfg.horizon <= 0.0:
        raise ValueError("horizon must be greater than zero.")
    if cfg.vmin < 0.0 or cfg.vmax < cfg.vmin:
        raise ValueError("Speed bounds must satisfy 0 <= vmin <= vmax.")
    if not 0.0 <= cfg.min_soc <= 1.0:
        raise ValueError("min_soc must be between 0 and 1 inclusive.")
    if cfg.soc_objective_weight < 0.0:
        raise ValueError("soc_objective_weight cannot be negative.")
    if cfg.distance_tolerance_m <= 0.0:
        raise ValueError("distance_tolerance_m must be greater than zero.")
    if cfg.solver_tolerance <= 0.0:
        raise ValueError("solver_tolerance must be greater than zero.")
    if cfg.constraint_penalty <= 0.0:
        raise ValueError("constraint_penalty must be greater than zero.")
    if cfg.integration_dt is not None:
        _require_finite("integration_dt", cfg.integration_dt)
        if cfg.integration_dt <= 0.0:
            raise ValueError("integration_dt must be greater than zero when set.")
    if cfg.initial_soc_J is not None:
        _require_finite("initial_soc_J", cfg.initial_soc_J)
        if cfg.initial_soc_J < 0.0:
            raise ValueError("initial_soc_J cannot be negative.")

    _require_positive_integer("max_iter", cfg.max_iter)
    _require_positive_integer("population_size", cfg.population_size)
    _require_positive_integer("global_max_iter", cfg.global_max_iter)
    _require_positive_integer("exhaustive_grid_size", cfg.exhaustive_grid_size)
    _require_positive_integer(
        "exhaustive_max_profiles", cfg.exhaustive_max_profiles
    )
    if cfg.exhaustive_grid_size < 2:
        raise ValueError("exhaustive_grid_size must be at least 2.")
    if not isinstance(cfg.random_seed, (int, np.integer)):
        raise ValueError("random_seed must be an integer.")

    step_count = cfg.horizon / cfg.dt
    n_steps = int(round(step_count))
    if n_steps < 1 or not math.isclose(
        step_count, n_steps, rel_tol=1.0e-10, abs_tol=1.0e-10
    ):
        raise ValueError(
            "horizon must be an integer multiple of dt; partial final speed "
            "steps are not supported."
        )

    min_final_distance = cfg.d0 + cfg.vmin * cfg.horizon
    max_final_distance = cfg.d0 + cfg.vmax * cfg.horizon
    tolerance = cfg.distance_tolerance_m
    numerical_distance_tolerance = _target_numerical_tolerance_m(cfg)

    if cfg.max_distance is not None:
        _require_finite("max_distance", cfg.max_distance)
        if cfg.max_distance < min_final_distance - tolerance:
            raise ValueError(
                "max_distance is below the minimum distance reachable within "
                "the configured horizon and speed bounds."
            )

    if cfg.target_distance is not None:
        _require_finite("target_distance", cfg.target_distance)
        if not (
            min_final_distance - tolerance
            <= cfg.target_distance
            <= max_final_distance + numerical_distance_tolerance
        ):
            raise ValueError(
                "target_distance is unreachable within the configured horizon "
                "and speed bounds."
            )
        if (
            cfg.max_distance is not None
            and cfg.target_distance
            > cfg.max_distance + numerical_distance_tolerance
        ):
            raise ValueError("target_distance cannot exceed max_distance.")

    if params is not None:
        _require_finite("bat_max_energy", params.bat_max_energy)
        if params.bat_max_energy <= 0.0:
            raise ValueError("Vehicle battery capacity must be greater than zero.")
        if (
            cfg.initial_soc_J is not None
            and cfg.initial_soc_J > params.bat_max_energy
        ):
            raise ValueError("initial_soc_J cannot exceed battery capacity.")

    # Validate the method here too so configuration failures occur before any
    # expensive simulation or SciPy import.
    canonical_optimization_method(cfg.method)
    return n_steps


def objective(
    vs: np.ndarray,
    dt: float,
    d0: float,
    theta_fn: Callable,
    ghi_fn: Callable,
    params: VehicleParams,
    cfg: OptimizeConfig,
) -> float:
    """Return the physical objective value for a speed profile.

    In free-distance mode the minimized value is negative distance with a
    small final-SOC tie-break.  With ``target_distance`` set, distance is a
    constraint and the minimized value is negative final battery energy in Wh.

    Feasibility penalties are intentionally not part of this function.  Local
    constrained methods receive explicit smooth constraints, while global
    methods use a separate normalized penalty.  This avoids the discontinuity
    that previously put a ``1e12`` jump directly in SLSQP's objective.
    """

    if not math.isclose(float(dt), float(cfg.dt), rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError("objective dt must match cfg.dt.")
    if not math.isclose(float(d0), float(cfg.d0), rel_tol=0.0, abs_tol=1.0e-9):
        raise ValueError("objective d0 must match cfg.d0.")
    validate_optimize_config(cfg, params)
    evaluator = _ProfileEvaluator(cfg, theta_fn, ghi_fn, params)
    return evaluator.evaluate(vs).objective


def optimize_velocity(
    cfg: OptimizeConfig,
    theta_fn: Callable,
    ghi_fn: Callable,
    params: VehicleParams,
    iter_log_fn: LogFn | None = None,
) -> OptimizationResult:
    """Optimize a velocity profile through one validated method dispatcher.

    Supported methods are SLSQP, COBYLA, deterministic differential evolution,
    and an exhaustive grid intended only for small benchmark problems.
    """

    validate_optimize_config(cfg, params)
    method = canonical_optimization_method(cfg.method)
    normalized_cfg = replace(cfg, method=method)
    if method == "exhaustive":
        return exhaustive_search_velocity(
            normalized_cfg,
            theta_fn,
            ghi_fn,
            params,
            iter_log_fn=iter_log_fn,
        )
    if method == "differential_evolution":
        return _differential_evolution_velocity(
            normalized_cfg,
            theta_fn,
            ghi_fn,
            params,
            iter_log_fn=iter_log_fn,
        )
    return _local_minimize_velocity(
        normalized_cfg,
        theta_fn,
        ghi_fn,
        params,
        iter_log_fn=iter_log_fn,
    )


def SLSQP_velocity(
    cfg: OptimizeConfig,
    theta_fn: Callable,
    ghi_fn: Callable,
    params: VehicleParams,
    iter_log_fn: LogFn | None = None,
) -> OptimizationResult:
    """Backward-compatible wrapper that always runs SLSQP."""

    return optimize_velocity(
        replace(cfg, method="SLSQP"),
        theta_fn,
        ghi_fn,
        params,
        iter_log_fn=iter_log_fn,
    )


def COBYLA_velocity(
    cfg: OptimizeConfig,
    theta_fn: Callable,
    ghi_fn: Callable,
    params: VehicleParams,
    iter_log_fn: LogFn | None = None,
) -> OptimizationResult:
    """Convenience wrapper that runs derivative-free constrained COBYLA."""

    return optimize_velocity(
        replace(cfg, method="COBYLA"),
        theta_fn,
        ghi_fn,
        params,
        iter_log_fn=iter_log_fn,
    )


def differential_evolution_velocity(
    cfg: OptimizeConfig,
    theta_fn: Callable,
    ghi_fn: Callable,
    params: VehicleParams,
    iter_log_fn: LogFn | None = None,
) -> OptimizationResult:
    """Convenience wrapper that runs deterministic differential evolution."""

    return optimize_velocity(
        replace(cfg, method="differential_evolution"),
        theta_fn,
        ghi_fn,
        params,
        iter_log_fn=iter_log_fn,
    )


def exhaustive_search_velocity(
    cfg: OptimizeConfig,
    theta_fn: Callable,
    ghi_fn: Callable,
    params: VehicleParams,
    iter_log_fn: LogFn | None = None,
) -> OptimizationResult:
    """Evaluate every profile on a small regular speed grid.

    This method is a correctness benchmark, not a full-race optimizer.  It
    rejects intractable configurations instead of silently reducing the number
    of speed steps and therefore changing the modeled horizon.
    """

    method_cfg = replace(cfg, method="exhaustive")
    n_steps = validate_optimize_config(method_cfg, params)
    profile_count = method_cfg.exhaustive_grid_size**n_steps
    if profile_count > method_cfg.exhaustive_max_profiles:
        raise ValueError(
            "Exhaustive search would evaluate "
            f"{profile_count:,} profiles ({method_cfg.exhaustive_grid_size}^{n_steps}), "
            f"above exhaustive_max_profiles={method_cfg.exhaustive_max_profiles:,}. "
            "Increase dt, reduce the grid, or choose another optimizer."
        )

    iter_log = iter_log_fn or print
    evaluator = _ProfileEvaluator(method_cfg, theta_fn, ghi_fn, params)
    tracker = _CandidateTracker(evaluator, method_cfg)
    speed_grid = np.linspace(
        method_cfg.vmin, method_cfg.vmax, num=method_cfg.exhaustive_grid_size
    )
    iter_log(
        f"Starting exhaustive search: {profile_count:,} profiles, "
        f"{n_steps} speed steps."
    )

    last_best = math.inf
    for speeds_tuple in itertools.product(speed_grid, repeat=n_steps):
        evaluation = tracker.observe(np.asarray(speeds_tuple, dtype=float))
        if (
            _is_feasible(evaluation, method_cfg)
            and evaluation.objective < last_best
        ):
            last_best = evaluation.objective
            iter_log(
                "New exhaustive best: "
                f"distance={evaluation.result.final_distance_m / 1000.0:.2f} km, "
                f"SOC={_soc_percent(evaluation, params):.1f}%."
            )

    return _finish_from_tracker(
        tracker,
        method_cfg,
        iter_log,
        solver_success=tracker.best_feasible is not None,
        solver_message="No grid point satisfied every constraint.",
    )


class _ProfileEvaluator:
    """Memoize the latest simulation because SciPy repeats candidate queries."""

    def __init__(
        self,
        cfg: OptimizeConfig,
        theta_fn: Callable,
        ghi_fn: Callable,
        params: VehicleParams,
    ) -> None:
        self.cfg = cfg
        self.theta_fn = theta_fn
        self.ghi_fn = ghi_fn
        self.params = params
        self.n_steps = validate_optimize_config(cfg, params)
        self._last_speeds: np.ndarray | None = None
        self._last_evaluation: _ProfileEvaluation | None = None

    def evaluate(self, speeds: np.ndarray) -> _ProfileEvaluation:
        speeds = np.asarray(speeds, dtype=float)
        if speeds.ndim != 1 or speeds.size != self.n_steps:
            raise ValueError(
                f"Expected a one-dimensional {self.n_steps}-step speed profile."
            )
        if not np.all(np.isfinite(speeds)):
            raise ValueError("Speed profiles must contain only finite values.")
        if self._last_speeds is not None and np.array_equal(
            speeds, self._last_speeds
        ):
            # Evaluations are immutable and speed arrays are copied below.
            return self._last_evaluation  # type: ignore[return-value]

        # COBYLA represents bounds as constraints and may sample outside them.
        # Keep every physics call in its defined non-negative, finite speed
        # domain; feasibility is still assessed against the original vector.
        simulated_speeds = np.clip(speeds, self.cfg.vmin, self.cfg.vmax)
        result = simulate(
            simulated_speeds,
            self.cfg.dt,
            self.cfg.d0,
            self.theta_fn,
            self.ghi_fn,
            self.params,
            integration_dt=self.cfg.integration_dt,
            clock_start_s=self.cfg.clock_start_s,
            initial_soc_J=self.cfg.initial_soc_J,
        )
        raw_battery = np.asarray(result.traces["Ebat_raw_J"], dtype=float)
        if raw_battery.size < 2 or not np.all(np.isfinite(raw_battery)):
            raise ValueError("Simulation returned an invalid battery-energy trace.")
        if not (
            math.isfinite(result.final_distance_m)
            and math.isfinite(result.final_soc_J)
        ):
            raise ValueError("Simulation returned a non-finite final state.")

        reserve_J = self.cfg.min_soc * self.params.bat_max_energy
        min_soc_margin_J = float(np.min(raw_battery[1:] - reserve_J))
        max_distance_margin_m = (
            None
            if self.cfg.max_distance is None
            else float(self.cfg.max_distance - result.final_distance_m)
        )
        target_distance_error_m = (
            None
            if self.cfg.target_distance is None
            else float(result.final_distance_m - self.cfg.target_distance)
        )
        raw_objective = _physical_objective(result, self.params, self.cfg)
        evaluation = _ProfileEvaluation(
            speeds=speeds.copy(),
            result=result,
            objective=raw_objective,
            min_soc_margin_J=min_soc_margin_J,
            max_distance_margin_m=max_distance_margin_m,
            target_distance_error_m=target_distance_error_m,
        )
        self._last_speeds = speeds.copy()
        self._last_evaluation = evaluation
        return evaluation


class _CandidateTracker:
    """Track the best feasible and least-violating candidates seen."""

    def __init__(self, evaluator: _ProfileEvaluator, cfg: OptimizeConfig) -> None:
        self.evaluator = evaluator
        self.cfg = cfg
        self.best_feasible: _ProfileEvaluation | None = None
        self.best_any: _ProfileEvaluation | None = None
        self._best_any_rank: tuple[float, float] | None = None

    def observe(self, speeds: np.ndarray) -> _ProfileEvaluation:
        evaluation = self.evaluator.evaluate(speeds)
        if _is_feasible(evaluation, self.cfg) and (
            self.best_feasible is None
            or evaluation.objective < self.best_feasible.objective
        ):
            self.best_feasible = evaluation

        rank = (_total_normalized_violation(evaluation, self.cfg), evaluation.objective)
        if self._best_any_rank is None or rank < self._best_any_rank:
            self._best_any_rank = rank
            self.best_any = evaluation
        return evaluation


def _local_minimize_velocity(
    cfg: OptimizeConfig,
    theta_fn: Callable,
    ghi_fn: Callable,
    params: VehicleParams,
    iter_log_fn: LogFn | None,
) -> OptimizationResult:
    minimize, _ = _import_scipy_optimizers(cfg.method)
    iter_log = iter_log_fn or print
    evaluator = _ProfileEvaluator(cfg, theta_fn, ghi_fn, params)
    tracker = _CandidateTracker(evaluator, cfg)
    constant_profile, initial_profile = _initial_speed_profiles(cfg, evaluator.n_steps)
    tracker.observe(constant_profile)
    tracker.observe(initial_profile)
    constraints = _scipy_constraints(
        evaluator, cfg, include_speed_bounds=cfg.method == "COBYLA"
    )

    iteration = 0

    def solver_objective(speeds: np.ndarray) -> float:
        return _scaled_objective(evaluator.evaluate(speeds), cfg, params)

    def callback(speeds: np.ndarray) -> None:
        nonlocal iteration
        iteration += 1
        evaluation = tracker.observe(speeds)
        _log_iteration(iter_log, iteration, evaluation, cfg, params)

    speed_bounds = [(cfg.vmin, cfg.vmax)] * evaluator.n_steps
    if cfg.method == "SLSQP":
        bounds = speed_bounds
        options = {
            "maxiter": cfg.max_iter,
            "ftol": cfg.solver_tolerance,
            "disp": False,
        }
    else:
        # Older supported SciPy versions warn about and then discard COBYLA
        # bounds, so bounds are explicitly represented as vector inequalities.
        bounds = None
        options = {
            "maxiter": cfg.max_iter,
            "tol": cfg.solver_tolerance,
            "catol": cfg.solver_tolerance,
            "rhobeg": max((cfg.vmax - cfg.vmin) * 0.1, cfg.solver_tolerance),
            "disp": False,
        }

    result = minimize(
        solver_objective,
        initial_profile,
        method=cfg.method,
        bounds=bounds,
        constraints=constraints,
        callback=callback,
        options=options,
    )
    try:
        tracker.observe(np.asarray(result.x, dtype=float))
    except (TypeError, ValueError):
        iter_log("Warning: optimizer returned an invalid candidate profile.")

    return _finish_from_tracker(
        tracker,
        cfg,
        iter_log,
        solver_success=bool(result.success),
        solver_message=str(result.message),
    )


def _differential_evolution_velocity(
    cfg: OptimizeConfig,
    theta_fn: Callable,
    ghi_fn: Callable,
    params: VehicleParams,
    iter_log_fn: LogFn | None,
) -> OptimizationResult:
    _, differential_evolution = _import_scipy_optimizers(cfg.method)
    iter_log = iter_log_fn or print
    evaluator = _ProfileEvaluator(cfg, theta_fn, ghi_fn, params)
    tracker = _CandidateTracker(evaluator, cfg)
    constant_profile, initial_profile = _initial_speed_profiles(cfg, evaluator.n_steps)
    tracker.observe(constant_profile)
    tracker.observe(initial_profile)
    effective_max_iter = min(cfg.max_iter, cfg.global_max_iter)
    if effective_max_iter < cfg.max_iter:
        iter_log(
            "Differential Evolution iterations capped at "
            f"global_max_iter={effective_max_iter}."
        )

    def repaired_profile(speeds: np.ndarray) -> np.ndarray:
        if cfg.target_distance is None:
            return np.asarray(speeds, dtype=float)
        return _project_speeds_to_target(np.asarray(speeds, dtype=float), cfg)

    def penalized_objective(speeds: np.ndarray) -> float:
        # Observe every population member, not only SciPy's generation winner;
        # the best feasible physical candidate can differ from the best
        # penalized candidate reported through the callback/result.
        evaluation = tracker.observe(repaired_profile(speeds))
        return _scaled_objective(evaluation, cfg, params) + (
            cfg.constraint_penalty * _total_normalized_violation(evaluation, cfg)
        )

    iteration = 0

    def callback(speeds: np.ndarray, convergence: float = 0.0) -> bool:
        del convergence
        nonlocal iteration
        iteration += 1
        evaluation = tracker.observe(repaired_profile(speeds))
        _log_iteration(iter_log, iteration, evaluation, cfg, params)
        return False

    result = differential_evolution(
        penalized_objective,
        bounds=[(cfg.vmin, cfg.vmax)] * evaluator.n_steps,
        maxiter=effective_max_iter,
        popsize=cfg.population_size,
        seed=int(cfg.random_seed),
        callback=callback,
        polish=False,
        workers=1,
        updating="immediate",
        disp=False,
    )
    try:
        tracker.observe(repaired_profile(np.asarray(result.x, dtype=float)))
    except (TypeError, ValueError):
        iter_log("Warning: optimizer returned an invalid candidate profile.")

    return _finish_from_tracker(
        tracker,
        cfg,
        iter_log,
        solver_success=bool(result.success),
        solver_message=str(result.message),
    )


def _scipy_constraints(
    evaluator: _ProfileEvaluator,
    cfg: OptimizeConfig,
    *,
    include_speed_bounds: bool,
) -> list[dict[str, object]]:
    battery_capacity = evaluator.params.bat_max_energy
    constraints: list[dict[str, object]] = [
        {
            "type": "ineq",
            # Terrain-breakpoint subdivision can change the number of internal
            # simulation samples as speeds move.  A scalar worst-case margin
            # preserves the all-times reserve requirement while keeping the
            # constraint dimension fixed for SLSQP and COBYLA.
            "fun": lambda speeds: evaluator.evaluate(speeds).min_soc_margin_J
            / battery_capacity,
        }
    ]

    if cfg.max_distance is not None:
        distance_scale = _distance_scale(cfg)
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda speeds: (
                    cfg.max_distance
                    - evaluator.evaluate(speeds).result.final_distance_m
                )
                / distance_scale,
            }
        )

    if cfg.target_distance is not None:
        target = cfg.target_distance
        tolerance = cfg.distance_tolerance_m
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda speeds: np.asarray(
                    [
                        target
                        + tolerance
                        - evaluator.evaluate(speeds).result.final_distance_m,
                        evaluator.evaluate(speeds).result.final_distance_m - target,
                    ]
                )
                / tolerance,
            }
        )

    if include_speed_bounds:
        speed_scale = max(cfg.vmax - cfg.vmin, 1.0)
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda speeds: np.concatenate(
                    (
                        np.asarray(speeds, dtype=float) - cfg.vmin,
                        cfg.vmax - np.asarray(speeds, dtype=float),
                    )
                )
                / speed_scale,
            }
        )
    return constraints


def _initial_speed_profiles(
    cfg: OptimizeConfig, n_steps: int
) -> tuple[np.ndarray, np.ndarray]:
    if cfg.target_distance is not None:
        initial_speed = (cfg.target_distance - cfg.d0) / cfg.horizon
    elif cfg.max_distance is not None:
        initial_speed = (cfg.max_distance - cfg.d0) / cfg.horizon
    else:
        initial_speed = cfg.vmin
    initial_speed = float(np.clip(initial_speed, cfg.vmin, cfg.vmax))
    constant = np.full(n_steps, initial_speed, dtype=float)
    return constant, _initial_speed_profile(
        n_steps, initial_speed, cfg.vmin, cfg.vmax
    )


def _project_speeds_to_target(
    speeds: np.ndarray, cfg: OptimizeConfig
) -> np.ndarray:
    """Project a bounded profile onto the exact target-distance hyperplane.

    Differential evolution does not natively preserve equality constraints.
    Projecting each population member keeps the global search focused on the
    physically relevant fixed-distance profiles instead of spending nearly all
    evaluations on distance-penalty reduction.
    """

    if cfg.target_distance is None:
        return np.clip(np.asarray(speeds, dtype=float), cfg.vmin, cfg.vmax)
    values = np.asarray(speeds, dtype=float)
    required_sum = (cfg.target_distance - cfg.d0) / cfg.dt
    lower_shift = cfg.vmin - float(np.max(values))
    upper_shift = cfg.vmax - float(np.min(values))
    for _ in range(80):
        midpoint = 0.5 * (lower_shift + upper_shift)
        candidate_sum = float(
            np.sum(np.clip(values + midpoint, cfg.vmin, cfg.vmax))
        )
        if candidate_sum < required_sum:
            lower_shift = midpoint
        else:
            upper_shift = midpoint
    projected = np.clip(
        values + 0.5 * (lower_shift + upper_shift), cfg.vmin, cfg.vmax
    )

    # Remove the last few ulps of bisection error without moving any component
    # outside the box. This makes d0 + sum(v)*dt equal the requested target to
    # floating-point precision.
    residual = required_sum - float(np.sum(projected))
    if residual > 0.0:
        room = cfg.vmax - projected
    else:
        room = projected - cfg.vmin
    for index in np.flatnonzero(room > 0.0):
        adjustment = math.copysign(min(abs(residual), room[index]), residual)
        projected[index] += adjustment
        residual -= adjustment
        if abs(residual) <= 1.0e-13:
            break
    return projected


def _initial_speed_profile(
    n_steps: int, mean_speed: float, vmin: float, vmax: float
) -> np.ndarray:
    """Build a deterministic non-constant seed with the requested mean speed."""

    profile = np.full(n_steps, mean_speed, dtype=float)
    if n_steps < 3:
        return profile
    amplitude = min(0.05 * max(mean_speed, 1.0), mean_speed - vmin, vmax - mean_speed)
    if amplitude <= 1.0e-12:
        return profile
    phase = np.linspace(0.0, 2.0 * np.pi, n_steps, endpoint=False)
    perturbation = amplitude * np.sin(phase)
    perturbation -= np.mean(perturbation)
    return np.clip(profile + perturbation, vmin, vmax)


def _physical_objective(
    result: SimResult, params: VehicleParams, cfg: OptimizeConfig
) -> float:
    if cfg.target_distance is not None:
        return -float(result.final_soc_J) / 3600.0
    soc_fraction = float(result.final_soc_J) / params.bat_max_energy
    return -float(result.final_distance_m) - cfg.soc_objective_weight * soc_fraction


def _scaled_objective(
    evaluation: _ProfileEvaluation,
    cfg: OptimizeConfig,
    params: VehicleParams,
) -> float:
    if cfg.target_distance is not None:
        scale = max(params.bat_max_energy / 3600.0, 1.0)
    else:
        scale = _distance_scale(cfg)
    return evaluation.objective / scale


def _normalized_violations(
    evaluation: _ProfileEvaluation, cfg: OptimizeConfig
) -> np.ndarray:
    battery_scale = evaluation.result.traces["Ebat_raw_J"][0]
    battery_scale = max(float(battery_scale), 1.0)
    violations = [max(0.0, -evaluation.min_soc_margin_J / battery_scale)]

    lower_speed_violation = max(0.0, cfg.vmin - float(np.min(evaluation.speeds)))
    upper_speed_violation = max(0.0, float(np.max(evaluation.speeds)) - cfg.vmax)
    speed_scale = max(cfg.vmax - cfg.vmin, 1.0)
    violations.extend(
        [lower_speed_violation / speed_scale, upper_speed_violation / speed_scale]
    )

    if evaluation.max_distance_margin_m is not None:
        violations.append(
            max(0.0, -evaluation.max_distance_margin_m) / _distance_scale(cfg)
        )
    if evaluation.target_distance_error_m is not None:
        target_scale = max(cfg.distance_tolerance_m, 1.0)
        violations.extend(
            [
                max(0.0, -evaluation.target_distance_error_m) / target_scale,
                max(
                    0.0,
                    evaluation.target_distance_error_m - cfg.distance_tolerance_m,
                )
                / target_scale,
            ]
        )
    return np.asarray(violations, dtype=float)


def _total_normalized_violation(
    evaluation: _ProfileEvaluation, cfg: OptimizeConfig
) -> float:
    violations = _normalized_violations(evaluation, cfg)
    # Linear plus quadratic terms strongly reject very small violations while
    # remaining smooth at the feasible boundary for population-based search.
    return float(np.sum(violations + violations**2))


def _is_feasible(evaluation: _ProfileEvaluation, cfg: OptimizeConfig) -> bool:
    tolerance = cfg.solver_tolerance
    if evaluation.min_soc_margin_J < -tolerance * max(
        evaluation.result.traces["Ebat_raw_J"][0], 1.0
    ):
        return False
    if np.min(evaluation.speeds) < cfg.vmin - tolerance:
        return False
    if np.max(evaluation.speeds) > cfg.vmax + tolerance:
        return False
    if (
        evaluation.max_distance_margin_m is not None
        and evaluation.max_distance_margin_m < -cfg.distance_tolerance_m
    ):
        return False
    if (
        evaluation.target_distance_error_m is not None
        and not (
            -_target_numerical_tolerance_m(cfg)
            <= evaluation.target_distance_error_m
            <= cfg.distance_tolerance_m
        )
    ):
        return False
    return True


def _finish_from_tracker(
    tracker: _CandidateTracker,
    cfg: OptimizeConfig,
    iter_log: LogFn,
    *,
    solver_success: bool,
    solver_message: str,
) -> OptimizationResult:
    if tracker.best_feasible is not None:
        if not solver_success:
            iter_log(
                "Optimizer did not report convergence; returning the best "
                f"verified feasible profile. Message: {solver_message}"
            )
        evaluation = tracker.best_feasible
        iter_log(
            "Selected verified feasible profile: "
            f"distance={evaluation.result.final_distance_m / 1000.0:.2f} km, "
            f"minimum SOC margin={evaluation.min_soc_margin_J / 3600.0:.2f} Wh."
        )
        bounded_speeds = np.clip(evaluation.speeds, cfg.vmin, cfg.vmax)
        return bounded_speeds, evaluation.objective

    if tracker.best_any is None:  # pragma: no cover - defensive invariant
        raise OptimizationInfeasibleError(
            f"{cfg.method} did not evaluate any candidate profiles."
        )
    evaluation = tracker.best_any
    violation = _total_normalized_violation(evaluation, cfg)
    message = (
        f"{cfg.method} found no velocity profile satisfying all bounds, "
        "distance, and pathwise SOC constraints "
        f"(least normalized violation={violation:.6g}). "
        f"Solver message: {solver_message}"
    )
    iter_log(f"Error: {message}")
    raise OptimizationInfeasibleError(message)


def _log_iteration(
    iter_log: LogFn,
    iteration: int,
    evaluation: _ProfileEvaluation,
    cfg: OptimizeConfig,
    params: VehicleParams,
) -> None:
    status = "feasible" if _is_feasible(evaluation, cfg) else "infeasible"
    iter_log(
        f"  Iter {iteration:4d} | "
        f"dist={evaluation.result.final_distance_m / 1000.0:.2f} km | "
        f"SOC={_soc_percent(evaluation, params):.1f}% | "
        f"avg_v={float(np.mean(evaluation.speeds)):.2f} m/s | {status}"
    )


def _soc_percent(
    evaluation: _ProfileEvaluation, params: VehicleParams
) -> float:
    return evaluation.result.final_soc_J / params.bat_max_energy * 100.0


def _distance_scale(cfg: OptimizeConfig) -> float:
    return max(cfg.vmax * cfg.horizon, abs(cfg.d0), 1.0)


def _target_numerical_tolerance_m(cfg: OptimizeConfig) -> float:
    """Translate normalized solver constraint tolerance into route metres."""

    return cfg.solver_tolerance * cfg.distance_tolerance_m


def _import_scipy_optimizers(method: str):
    try:
        from scipy.optimize import differential_evolution, minimize
    except Exception as exc:  # pragma: no cover - depends on local SciPy install
        raise ImportError(
            f"{method} optimization requires a compatible scipy/numpy install."
        ) from exc
    return minimize, differential_evolution


def _require_finite(name: str, value: float) -> None:
    try:
        is_finite = math.isfinite(float(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number.") from exc
    if not is_finite:
        raise ValueError(f"{name} must be a finite number.")


def _require_positive_integer(name: str, value: int) -> None:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
