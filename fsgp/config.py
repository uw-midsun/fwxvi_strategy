"""Parameter schema for the `fsgp` package, and its YAML loader.

The frozen dataclasses below are the schema. Every quantity is in SI units and
every field name ends in its unit (``_kg``, ``_w``, ``_n``, ``_mps``, ``_s``,
...). Efficiencies and dimensionless coefficients have no suffix.

Three kinds of configuration exist:

* `CarParams`: the vehicle.
* `EventRules`: the event regulations. ``None`` means not known yet.
* `TrackSettings`: how a track is gridded and smoothed when loaded.

The FSGP 2027 values are YAML files in ``data/fsgp_2027/``.
"""

from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass, fields
from pathlib import Path
from types import NoneType
from typing import Any, get_args, get_origin, get_type_hints

import yaml

FSGP_2027_DIR = Path(__file__).resolve().parent.parent / "data" / "fsgp_2027"


@dataclass(frozen=True)
class CarParams:
    """Vehicle parameters for the lap model (SI units).

    Resistance at the wheel is ``R(v) = c0 + c1*v + c2*v**2`` with
    ``c0 = m*g*Crr`` and ``c2 = 0.5*rho_air*CdA``. An optional cornering term
    ``k_c * K**2 * kappa**2`` (``K`` kinetic energy, ``kappa`` path curvature)
    is off by default.

    Attributes:
        mass_kg: Total mass including driver and ballast.
        gravity_mps2: Gravitational acceleration.
        rolling_resistance_coeff: Rolling resistance coefficient ``Crr``.
        linear_drag_n_per_mps: Speed-proportional resistance ``c1``.
        air_density_kg_per_m3: Air density used for aerodynamic drag.
        drag_area_m2: Drag area ``CdA``.
        cornering_drag_coeff_n_m2_per_j2: Cornering drag coefficient ``k_c``.
        drive_efficiency: Battery bus to wheel efficiency when driving.
        regen_efficiency: Wheel to battery bus efficiency when regenerating.
        battery_efficiency: Charge efficiency of the pack (charging only).
        drive_power_max_w: Peak drive power at the wheel.
        drive_force_max_n: Peak drive force at the wheel.
        regen_power_max_w: Peak regenerative power at the wheel.
        regen_force_max_n: Peak regenerative force at the wheel.
        brake_force_max_n: Friction brake force available at the wheel.
        aux_power_w: Constant auxiliary electrical load on the bus.
        speed_max_mps: Highest speed the car is allowed to reach.
    """

    mass_kg: float
    rolling_resistance_coeff: float
    drag_area_m2: float
    drive_efficiency: float
    regen_efficiency: float
    battery_efficiency: float
    drive_power_max_w: float
    drive_force_max_n: float
    regen_power_max_w: float
    regen_force_max_n: float
    gravity_mps2: float = 9.81
    linear_drag_n_per_mps: float = 0.0
    air_density_kg_per_m3: float = 1.2
    cornering_drag_coeff_n_m2_per_j2: float = 0.0
    brake_force_max_n: float = 3000.0
    aux_power_w: float = 0.0
    speed_max_mps: float = 30.0

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"CarParams.{f.name} must be a finite number")
        for name in (
            "mass_kg",
            "gravity_mps2",
            "drive_efficiency",
            "battery_efficiency",
            "speed_max_mps",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"CarParams.{name} must be positive")
        for name in ("drive_efficiency", "regen_efficiency", "battery_efficiency"):
            if getattr(self, name) > 1.0:
                raise ValueError(f"CarParams.{name} must be at most 1")
        for f in fields(self):
            if getattr(self, f.name) < 0.0:
                raise ValueError(f"CarParams.{f.name} must be non-negative")

    @property
    def c0_n(self) -> float:
        """Constant resistance ``m*g*Crr`` (N)."""
        return self.mass_kg * self.gravity_mps2 * self.rolling_resistance_coeff

    @property
    def c1_n_per_mps(self) -> float:
        """Linear resistance coefficient (N per m/s)."""
        return self.linear_drag_n_per_mps

    @property
    def c2_n_per_mps2(self) -> float:
        """Quadratic (aerodynamic) resistance coefficient ``0.5*rho*CdA``."""
        return 0.5 * self.air_density_kg_per_m3 * self.drag_area_m2

    @property
    def round_trip_efficiency(self) -> float:
        """``rho = eta_d * eta_r * eta_B``: wheel-to-wheel storage efficiency."""
        return self.drive_efficiency * self.regen_efficiency * self.battery_efficiency

    def replace(self, **changes: Any) -> CarParams:
        """Return a copy with some fields changed."""
        return dataclasses.replace(self, **changes)


def reference_car(**changes: Any) -> CarParams:
    """Return the fixed reference car used by the tests and examples.

    This is not the team's car. It is a fixed parameter set with known
    closed-form answers (hold speed 15.00 m/s at ``lambda = 511.58 W``).

    Args:
        changes: Field overrides, for example ``regen_efficiency=0.0``.

    Returns:
        The reference car with the overrides applied.
    """
    car = CarParams(
        mass_kg=300.0,
        rolling_resistance_coeff=0.005,
        drag_area_m2=0.12,
        air_density_kg_per_m3=1.2,
        drive_efficiency=0.95,
        regen_efficiency=0.90,
        battery_efficiency=0.96,
        drive_power_max_w=2000.0,
        drive_force_max_n=220.0,
        regen_power_max_w=2000.0,
        regen_force_max_n=150.0,
    )
    return car.replace(**changes) if changes else car


@dataclass(frozen=True)
class EventRules:
    """Event regulations relevant to strategy. Times are seconds after local
    midnight; durations are seconds. ``None`` means the rule is not known yet.

    Attributes:
        name: Event name.
        timezone: IANA timezone of the event clock.
        event_days: Number of racing days.
        track_open_s: Daily time at which the track (or driving window) opens.
        track_close_s: Daily time at which the track (or driving window) closes.
        charging_windows_s: Daily windows in which stationary array charging is
            allowed, as ``(start, end)`` pairs.
        initial_state_of_charge: Pack state of charge at the start of the event.
        lap_counts_only_if_finished_before_close: Whether a lap in progress at
            the close is discarded.
        driver_max_continuous_s: Longest continuous driving time for one driver.
        driver_change_min_s: Shortest allowed driver change stop.
        speed_max_mps: Event speed limit.
    """

    name: str
    timezone: str | None = None
    event_days: int | None = None
    track_open_s: float | None = None
    track_close_s: float | None = None
    charging_windows_s: tuple[tuple[float, float], ...] | None = None
    initial_state_of_charge: float | None = None
    lap_counts_only_if_finished_before_close: bool | None = None
    driver_max_continuous_s: float | None = None
    driver_change_min_s: float | None = None
    speed_max_mps: float | None = None


@dataclass(frozen=True)
class TrackSettings:
    """How a track centreline is turned into a `fsgp.track.Track`.

    Attributes:
        name: Human-readable name of the racing line.
        geometry_file: Path to a GPX or CSV centreline, relative to the YAML
            file. ``None`` when no geometry is available.
        cell_length_m: Target grid spacing; the actual spacing divides the lap
            length evenly.
        elevation_smoothing_m: Width of the elevation smoothing window.
        curvature_smoothing_m: Width of the curvature smoothing window.
        speed_limit_mps: Speed limit used where the geometry gives none.
        closed: Whether the line is a closed loop (grade forced to sum to zero).
    """

    name: str
    geometry_file: str | None = None
    cell_length_m: float = 10.0
    elevation_smoothing_m: float = 60.0
    curvature_smoothing_m: float = 30.0
    speed_limit_mps: float | None = None
    closed: bool = True

    def __post_init__(self) -> None:
        if not self.cell_length_m > 0.0:
            raise ValueError("TrackSettings.cell_length_m must be positive")
        if self.elevation_smoothing_m < 0.0 or self.curvature_smoothing_m < 0.0:
            raise ValueError("TrackSettings smoothing widths must be non-negative")


_CLOCK = re.compile(r"(\d{1,2}):([0-5]\d)(?::([0-5]\d))?")


def _typed(value: Any, hint: Any, where: str) -> Any:
    options = [t for t in get_args(hint) if t is not NoneType]
    if get_origin(hint) is not tuple and options:
        return None if value is None else _typed(value, options[0], where)
    if get_origin(hint) is tuple:
        if not isinstance(value, list):
            raise ValueError(f"{where}: expected a list, got {value!r}")
        if options[-1] is ...:
            options = options[:1] * len(value)
        if len(value) != len(options):
            raise ValueError(f"{where}: expected {len(options)} values, got {value!r}")
        return tuple(_typed(v, t, where) for v, t in zip(value, options))
    if hint is float:
        clock = isinstance(value, str) and _CLOCK.fullmatch(value)
        if clock and where.endswith("_s"):
            hours, minutes, seconds = (int(part or 0) for part in clock.groups())
            return hours * 3600.0 + minutes * 60.0 + seconds
        if type(value) in (int, float) and not math.isnan(value):
            return float(value)
    elif type(value) is hint:
        return value
    kind = {float: "a number", int: "a whole number", bool: "true or false"}
    raise ValueError(f"{where}: expected {kind.get(hint, 'text')}, got {value!r}")


def _build(cls: type, mapping: dict[str, Any], where: str) -> Any:
    hints = get_type_hints(cls)
    unknown = sorted(set(mapping) - set(hints), key=str)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}")
    required = {f.name for f in fields(cls) if f.default is f.default_factory}
    missing = sorted(required - set(mapping))
    if missing:
        raise ValueError(f"{where}: missing keys {missing}")
    kwargs = {
        name: _typed(raw, hints[name], f"{where}: {name}")
        for name, raw in mapping.items()
    }
    try:
        return cls(**kwargs)
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from None


class _PlainLoader(yaml.SafeLoader):
    """Reads numbers as people write them.

    YAML 1.1 reads 17:00 as 1020 and 0700 as 448, and it reads 2e3 as text.
    """

    def construct_mapping(self, node, deep=False):
        keys = [key.value for key, _ in node.value]
        for key in keys:
            if keys.count(key) > 1:
                raise ValueError(f"{self.name}: {key} is set twice")
        return super().construct_mapping(node, deep)


_PlainLoader.yaml_implicit_resolvers = dict(yaml.SafeLoader.yaml_implicit_resolvers)
for _first in "+-0123456789":
    _PlainLoader.yaml_implicit_resolvers[_first] = [
        ("tag:yaml.org,2002:str", re.compile(r"[-+]?\d[\d_]*:|0\d+$")),
        ("tag:yaml.org,2002:float", re.compile(r"\d+(\.\d*)?[eE][-+]?\d+$")),
        *yaml.SafeLoader.yaml_implicit_resolvers[_first],
    ]


def _read_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        data = yaml.load(handle, Loader=_PlainLoader)
    if not isinstance(data, dict):
        raise TypeError(f"{path}: top level must be a mapping")
    return data


def load_car_params(path: str | Path = FSGP_2027_DIR / "car.yaml") -> CarParams:
    """Load `CarParams` from YAML (keys are the dataclass fields)."""
    return _build(CarParams, _read_yaml(path), str(path))


def load_event_rules(
    path: str | Path = FSGP_2027_DIR / "event_rules.yaml",
) -> EventRules:
    """Load `EventRules` from YAML. Clock times may be written as ``"HH:MM"``."""
    return _build(EventRules, _read_yaml(path), str(path))


def load_track_settings(
    path: str | Path = FSGP_2027_DIR / "track.yaml",
) -> TrackSettings:
    """Load `TrackSettings` from YAML, with ``geometry_file`` made absolute."""
    settings = _build(TrackSettings, _read_yaml(path), str(path))
    if settings.geometry_file is None:
        return settings
    geometry = Path(path).resolve().parent / settings.geometry_file
    return dataclasses.replace(settings, geometry_file=str(geometry))
