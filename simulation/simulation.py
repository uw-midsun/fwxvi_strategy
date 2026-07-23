"""Longitudinal power and battery-energy simulation for MSXVI.

The sign convention throughout this module is that positive battery power is a
load (battery discharge) and negative battery power is charging.  Speeds are
forward road speeds in m/s and grades are road angles, not grade percentages.

Date: 2025-11-07
Author: Midnight Sun Team #24 - MSXVI
Group: Strategy_XVI
"""

from dataclasses import dataclass
import inspect
from numbers import Real
from typing import Callable, Dict, NamedTuple

import numpy as np

# ! Some Values NEED to be verified for vehicle params


@dataclass
class VehicleParams:
    """Physical and electrical vehicle parameters, all expressed in SI units."""

    # fmt: off
    mass: float = 450.0                             # vehicle mass (kg)
    drag_coeff: float = 0.18                        # aerodynamic drag coefficient
    front_area: float = 1.357                       # frontal area (m^2)
    C_RR: float = 0.004                             # rolling-resistance coefficient
    solar_area: float = 4.0                         # solar-array area (m^2)
    panel_eff: float = 0.243                        # electrical panel efficiency (fraction)
    bat_max_energy: float = 40 * 3.63 * 36 * 3600   # 40 Ah * 3.63 V/cell * 36 cells * 3600 J/Wh
    air_density: float = 1.293                      # air density (kg/m^3)
    gravity_const: float = 9.81                     # gravitational acceleration (m/s^2)
    drive_eff: float = 0.94                         # traction efficiency (fraction)
    regen_eff: float = 0.0                          # regenerative efficiency (fraction)
    aux_power_W: float = 0.0                        # constant auxiliary DC load (W)
    # fmt: on


class SimResult(NamedTuple):
    """The expected output values."""

    final_distance_m: float
    final_soc_J: float
    traces: Dict[str, np.ndarray]


# ------------------------------------------------------------
# Power calculations
# ------------------------------------------------------------
def rolling_power(
    v: np.ndarray, M: float, g: float, C_RR: float, theta_rad: np.ndarray | None = None
) -> np.ndarray:
    """Return rolling-resistance power ``M*g*C_RR*cos(theta)*v`` in W."""
    normal_factor = 1.0 if theta_rad is None else np.cos(theta_rad)
    return (M * g * C_RR * normal_factor) * v


def drag_power(v: np.ndarray, rho: float, Cd: float, A: float) -> np.ndarray:
    """Return aerodynamic power ``0.5*rho*Cd*A*v**3`` in W."""
    return 0.5 * rho * Cd * A * v**3


def grade_power(v: np.ndarray, theta_rad: np.ndarray, M: float, g: float) -> np.ndarray:
    """Return gravitational power ``M*g*sin(theta)*v`` in W.

    Positive grade consumes wheel power and negative grade supplies wheel power.
    """
    return M * g * np.sin(theta_rad) * v


def solar_power(G_wm2: np.ndarray, A_solar: float, panel_eff: float) -> np.ndarray:
    """Return non-negative solar generation ``area*efficiency*GHI`` in W."""
    return A_solar * panel_eff * np.maximum(np.asarray(G_wm2, dtype=float), 0.0)


def _validate_vehicle_params(params: VehicleParams) -> None:
    """Reject parameter values that cannot represent the implemented model."""
    values = {
        "mass": params.mass,
        "drag_coeff": params.drag_coeff,
        "front_area": params.front_area,
        "C_RR": params.C_RR,
        "solar_area": params.solar_area,
        "panel_eff": params.panel_eff,
        "bat_max_energy": params.bat_max_energy,
        "air_density": params.air_density,
        "gravity_const": params.gravity_const,
        "drive_eff": params.drive_eff,
        "regen_eff": params.regen_eff,
        "aux_power_W": params.aux_power_W,
    }
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"Vehicle parameter {name} must be a real number.")
        if not np.isfinite(value):
            raise ValueError(f"Vehicle parameter {name} must be finite.")

    if params.mass <= 0.0:
        raise ValueError("Vehicle mass must be positive.")
    if params.bat_max_energy <= 0.0:
        raise ValueError("Battery capacity must be positive.")
    if params.gravity_const <= 0.0:
        raise ValueError("Gravitational acceleration must be positive.")
    for name in (
        "drag_coeff",
        "front_area",
        "C_RR",
        "solar_area",
        "air_density",
        "aux_power_W",
    ):
        if getattr(params, name) < 0.0:
            raise ValueError(f"Vehicle parameter {name} cannot be negative.")
    if not 0.0 < params.drive_eff <= 1.0:
        raise ValueError("Drivetrain efficiency must be in the interval (0, 1].")
    if not 0.0 <= params.regen_eff <= 1.0:
        raise ValueError("Regenerative efficiency must be in the interval [0, 1].")
    if not 0.0 <= params.panel_eff <= 1.0:
        raise ValueError("Panel efficiency must be in the interval [0, 1].")


def power_components(
    v: np.ndarray,
    theta_rad: np.ndarray,
    ghi: np.ndarray,
    params: VehicleParams,
) -> Dict[str, np.ndarray]:
    """Return mechanical and battery-side power for a speed profile.

    Positive ``P_drive_W`` draws from the battery.  On a descent, gravity first
    offsets rolling and aerodynamic resistance.  Any remaining negative wheel
    power is recoverable at ``regen_eff``; it is not divided by traction
    efficiency.
    """
    p = params
    _validate_vehicle_params(p)
    try:
        v, theta_rad, ghi = np.broadcast_arrays(
            np.asarray(v, dtype=float),
            np.asarray(theta_rad, dtype=float),
            np.asarray(ghi, dtype=float),
        )
    except ValueError as exc:
        raise ValueError(
            "Speed, grade, and irradiance must have compatible shapes."
        ) from exc
    if not np.all(np.isfinite(v)):
        raise ValueError("Speed values must be finite.")
    if np.any(v < 0.0):
        raise ValueError("Speed values cannot be negative.")
    if not np.all(np.isfinite(theta_rad)):
        raise ValueError("Road-grade angles must be finite.")
    if np.any(np.abs(theta_rad) > np.pi / 2.0):
        raise ValueError("Road-grade angles must be between -90 and 90 degrees.")
    if not np.all(np.isfinite(ghi)):
        raise ValueError("Irradiance values must be finite.")
    ghi = np.maximum(ghi, 0.0)

    with np.errstate(over="ignore", invalid="ignore"):
        P_rr = rolling_power(v, p.mass, p.gravity_const, p.C_RR, theta_rad)
        P_drag = drag_power(v, p.air_density, p.drag_coeff, p.front_area)
        P_grade = grade_power(v, theta_rad, p.mass, p.gravity_const)
        P_wheel = P_rr + P_drag + P_grade
        P_drive = np.where(
            P_wheel >= 0.0,
            P_wheel / p.drive_eff,
            P_wheel * p.regen_eff,
        )
        P_solar = solar_power(ghi, p.solar_area, p.panel_eff)
        P_aux = np.full_like(P_drive, p.aux_power_W, dtype=float)
        P_net = P_drive + P_aux - P_solar
    components = {
        "P_rr_W": P_rr,
        "P_drag_W": P_drag,
        "P_grade_W": P_grade,
        "P_wheel_W": P_wheel,
        "P_drive_W": P_drive,
        "P_aux_W": P_aux,
        "P_solar_W": P_solar,
        "P_net_W": P_net,
    }
    if any(not np.all(np.isfinite(values)) for values in components.values()):
        raise ValueError(
            "Power calculation overflowed; check the speed and parameters."
        )
    return components


# ----------------------------
# Simulation
# ----------------------------
def simulate(
    v: np.ndarray,
    dt: float,
    d0: float,
    theta_fn: Callable[..., np.ndarray],
    ghi_fn: Callable[..., np.ndarray],
    params: VehicleParams | None = None,
    integration_dt: float | None = None,
    clock_start_s: float = 0.0,
    initial_soc_J: float | None = None,
) -> SimResult:
    """Vectorized simulation over a fixed horizon.

    Args:
        v: Speed profile (m/s).
        dt: Timestep (s).
        d0: Starting distance (m).
        theta_fn: Callable returning road angle (deg). A legacy one-argument
            callback receives interval midpoints; an interval-aware callback
            receives start and end distance arrays. It may expose a monotonic
            ``breakpoints_m`` array to force integration at terrain boundaries.
        ghi_fn: Callable that returns GHI (W/m^2) at given distance(s).
        params: Vehicle parameters (see dataclass). Defaults to ``VehicleParams()``.
        integration_dt: Optional internal energy integration step. If smaller
            than dt, each optimizer speed step is subdivided while holding speed
            constant.
        clock_start_s: Clock seconds after midnight at the first simulation step.
        initial_soc_J: Initial battery energy in J. Defaults to full capacity.

    Returns:
        SimResult(final_distance_m, final_soc_J, traces).
    """
    v = np.asarray(v, dtype=float)
    if v.ndim == 0:
        v = v.reshape(1)
    if v.ndim != 1:
        raise ValueError("Speed profile must be one-dimensional.")
    if not np.all(np.isfinite(v)):
        raise ValueError("Speed values must be finite.")
    if np.any(v < 0.0):
        raise ValueError("Speed values cannot be negative.")

    dt = float(dt)
    d0 = float(d0)
    clock_start_s = float(clock_start_s)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("Simulation timestep dt must be finite and positive.")
    if not np.isfinite(d0):
        raise ValueError("Starting distance must be finite.")
    if not np.isfinite(clock_start_s):
        raise ValueError("Starting clock time must be finite.")

    p = VehicleParams() if params is None else params
    _validate_vehicle_params(p)
    if integration_dt is None:
        integration_dt = dt
    else:
        integration_dt = float(integration_dt)
        if not np.isfinite(integration_dt) or integration_dt <= 0.0:
            raise ValueError("Integration timestep must be finite and positive.")
        integration_dt = min(integration_dt, dt)

    if initial_soc_J is None:
        initial_soc_J = p.bat_max_energy
    initial_soc_J = float(initial_soc_J)
    if not np.isfinite(initial_soc_J):
        raise ValueError("Initial battery energy must be finite.")
    if not 0.0 <= initial_soc_J <= p.bat_max_energy:
        raise ValueError("Initial battery energy must be within battery capacity.")

    sub_v, sub_dt_arr = _subdivide_speed_profile(
        v,
        dt,
        integration_dt,
        d0,
        getattr(theta_fn, "breakpoints_m", None),
    )
    N = sub_v.size

    # Distance timeline (Euler)
    d = np.empty(N + 1, dtype=float)
    d[0] = d0
    with np.errstate(over="ignore", invalid="ignore"):
        d[1:] = d0 + np.cumsum(sub_v * sub_dt_arr)
    time_s = np.empty(N + 1, dtype=float)
    time_s[0] = 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        time_s[1:] = np.cumsum(sub_dt_arr)
    if not np.all(np.isfinite(d)) or not np.all(np.isfinite(time_s)):
        raise ValueError(
            "Distance/time integration overflowed; check speed and timestep."
        )
    with np.errstate(over="ignore", invalid="ignore"):
        sample_distance_m = d[:-1] + 0.5 * sub_v * sub_dt_arr
        sample_time_s = time_s[:-1] + 0.5 * sub_dt_arr
        sample_clock_s = clock_start_s + sample_time_s
        clock_boundaries_s = clock_start_s + time_s
    if not np.all(np.isfinite(sample_clock_s)) or not np.all(
        np.isfinite(clock_boundaries_s)
    ):
        raise ValueError("Clock integration overflowed; check clock and timestep.")

    # Midpoint quadrature is materially less sensitive than a left Riemann sum
    # to the chosen integration step on varying terrain and irradiance.
    if N:
        theta_deg = _step_values(
            _call_theta_fn(theta_fn, d[:-1], d[1:], sample_distance_m),
            N,
            "Road-grade angle",
        )
        ghi = _step_values(
            _call_ghi_fn(ghi_fn, sample_distance_m, sample_clock_s), N, "Irradiance"
        )
        ghi = np.maximum(ghi, 0.0)
    else:
        theta_deg = np.empty(0, dtype=float)
        ghi = np.empty(0, dtype=float)

    theta_rad = np.deg2rad(theta_deg)

    components = power_components(sub_v, theta_rad, ghi, p)
    P_net = components["P_net_W"]

    with np.errstate(over="ignore", invalid="ignore"):
        E_rr = components["P_rr_W"] * sub_dt_arr
        E_drag = components["P_drag_W"] * sub_dt_arr
        E_grade = components["P_grade_W"] * sub_dt_arr
        E_solar = components["P_solar_W"] * sub_dt_arr
        E_net = P_net * sub_dt_arr
    if not all(
        np.all(np.isfinite(values))
        for values in (E_rr, E_drag, E_grade, E_solar, E_net)
    ):
        raise ValueError("Energy integration overflowed; check power and timestep.")

    # Cap charging at the pack capacity at every integration step.  The running
    # excess is the vectorized reflection of the unbounded energy trajectory at
    # the upper capacity boundary.  The lower bound remains unclipped so an
    # optimizer can detect every reserve violation.
    with np.errstate(over="ignore", invalid="ignore"):
        unbounded_Ebat = initial_soc_J - np.concatenate(
            (np.zeros(1, dtype=float), np.cumsum(E_net))
        )
        upper_excess = np.maximum.accumulate(
            np.maximum(unbounded_Ebat - p.bat_max_energy, 0.0)
        )
        Ebat_raw = unbounded_Ebat - upper_excess
    if not np.all(np.isfinite(Ebat_raw)):
        raise ValueError("Battery integration overflowed; check energy and capacity.")

    # Display-safe state plus actual battery energy/power after charge curtailment.
    Ebat = np.clip(Ebat_raw, 0.0, p.bat_max_energy)
    E_battery = Ebat_raw[:-1] - Ebat_raw[1:]
    P_battery = E_battery / sub_dt_arr
    E_curtailed_charge = np.maximum(E_battery - E_net, 0.0)
    P_curtailed_charge = E_curtailed_charge / sub_dt_arr

    # debugging purposes in case numbers look funky
    traces = {
        "distance_m": d,
        "Ebat_J": Ebat,
        "Ebat_raw_J": Ebat_raw,
        **components,
        "P_battery_W": P_battery,
        "P_curtailed_charge_W": P_curtailed_charge,
        "E_rr_J": E_rr,
        "E_drag_J": E_drag,
        "E_grade_J": E_grade,
        "E_solar_J": E_solar,
        "E_net_J": E_net,
        "E_battery_J": E_battery,
        "E_curtailed_charge_J": E_curtailed_charge,
        "theta_deg": theta_deg,
        "ghi": ghi,
        "v": sub_v,
        "time_s": time_s,
        "clock_s": clock_boundaries_s,
        "sample_distance_m": sample_distance_m,
        "sample_time_s": sample_time_s,
        "sample_clock_s": sample_clock_s,
    }
    return SimResult(
        final_distance_m=float(d[-1]), final_soc_J=float(Ebat_raw[-1]), traces=traces
    )


# ----------------------------
# Helpers
# ----------------------------
def wh_from_joules(E_J: np.ndarray | float) -> np.ndarray | float:
    """Convert energy from Joules to Watt-hours.

    Args:
        E_J: Energy in Joules.

    Returns:
        Energy in Watt-hours.
    """
    return np.asarray(E_J) / 3600.0


def _call_ghi_fn(
    ghi_fn: Callable, distance_m: np.ndarray, clock_s: np.ndarray
) -> np.ndarray:
    """Call a clock-aware GHI function without hiding errors raised inside it."""
    try:
        signature = inspect.signature(ghi_fn)
    except (TypeError, ValueError):
        signature = None

    if signature is not None:
        try:
            signature.bind(distance_m, clock_s)
        except TypeError:
            return np.asarray(ghi_fn(distance_m), dtype=float)
        return np.asarray(ghi_fn(distance_m, clock_s), dtype=float)

    # A few extension callables do not expose a signature.  Preserve support for
    # legacy one-argument functions in that uncommon case.
    try:
        return np.asarray(ghi_fn(distance_m, clock_s), dtype=float)
    except TypeError as two_arg_error:
        try:
            return np.asarray(ghi_fn(distance_m), dtype=float)
        except TypeError:
            raise two_arg_error


def _call_theta_fn(
    theta_fn: Callable,
    start_distance_m: np.ndarray,
    end_distance_m: np.ndarray,
    midpoint_distance_m: np.ndarray,
) -> np.ndarray:
    """Call an interval-aware grade function or a legacy midpoint function.

    A two-argument callback can return an effective angle for each complete
    distance interval.  This lets route models preserve gravitational potential
    energy exactly even when an integration step crosses many elevation samples.
    """
    try:
        signature = inspect.signature(theta_fn)
    except (TypeError, ValueError):
        signature = None

    if signature is not None:
        try:
            signature.bind(start_distance_m, end_distance_m)
        except TypeError:
            return np.asarray(theta_fn(midpoint_distance_m), dtype=float)
        return np.asarray(theta_fn(start_distance_m, end_distance_m), dtype=float)

    try:
        return np.asarray(theta_fn(start_distance_m, end_distance_m), dtype=float)
    except TypeError as two_arg_error:
        try:
            return np.asarray(theta_fn(midpoint_distance_m), dtype=float)
        except TypeError:
            raise two_arg_error


def _step_values(values: np.ndarray | float, step_count: int, name: str) -> np.ndarray:
    """Broadcast a scalar/profile result to one finite value per simulation step."""
    try:
        result = np.broadcast_to(np.asarray(values, dtype=float), (step_count,)).copy()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must return a scalar or one value per step.") from exc
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} values must be finite.")
    return result


def _subdivide_speed_profile(
    speeds_mps: np.ndarray,
    dt: float,
    integration_dt: float,
    start_distance_m: float,
    terrain_breakpoints_m: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split macro speed steps at time limits and terrain discontinuities.

    Preserving every terrain boundary matters because drivetrain efficiency is
    nonlinear at zero wheel power.  Averaging an uphill and downhill into one
    effective angle can otherwise turn dissipated downhill energy into apparent
    propulsion, even when the signed grade work is conserved.
    """
    if terrain_breakpoints_m is None:
        n_sub = max(1, int(np.ceil(dt / integration_dt)))
        sub_dt = dt / n_sub
        return (
            np.repeat(speeds_mps, n_sub),
            np.full(speeds_mps.size * n_sub, sub_dt, dtype=float),
        )

    try:
        breakpoints = np.asarray(terrain_breakpoints_m, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Terrain breakpoints must be a one-dimensional array."
        ) from exc
    if breakpoints.ndim != 1:
        raise ValueError("Terrain breakpoints must be a one-dimensional array.")
    if not np.all(np.isfinite(breakpoints)):
        raise ValueError("Terrain breakpoints must be finite.")
    if np.any(np.diff(breakpoints) < 0.0):
        raise ValueError("Terrain breakpoints must be monotonic.")
    breakpoints = np.unique(breakpoints)

    uniform_count = max(1, int(np.ceil(dt / integration_dt)))
    uniform_boundaries_s = np.linspace(0.0, dt, uniform_count + 1)
    time_epsilon_s = max(np.spacing(dt) * 8.0, 1e-12)
    distance_m = start_distance_m
    speed_parts = []
    duration_parts = []

    for speed_mps in speeds_mps:
        boundaries_s = uniform_boundaries_s
        end_distance_m = distance_m + speed_mps * dt
        if speed_mps > 0.0 and breakpoints.size:
            first = np.searchsorted(breakpoints, distance_m, side="right")
            last = np.searchsorted(breakpoints, end_distance_m, side="left")
            crossed_distance_m = breakpoints[first:last]
            crossing_time_s = (crossed_distance_m - distance_m) / speed_mps
            crossing_time_s = crossing_time_s[
                (crossing_time_s > time_epsilon_s)
                & (crossing_time_s < dt - time_epsilon_s)
            ]
            if crossing_time_s.size:
                boundaries_s = np.unique(
                    np.concatenate((uniform_boundaries_s, crossing_time_s))
                )

        durations_s = np.diff(boundaries_s)
        speed_parts.append(np.full(durations_s.size, speed_mps, dtype=float))
        duration_parts.append(durations_s)
        distance_m = end_distance_m

    if not speed_parts:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    return np.concatenate(speed_parts), np.concatenate(duration_parts)
