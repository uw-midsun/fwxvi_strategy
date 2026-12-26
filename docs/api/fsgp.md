# fsgp/

API reference for `fsgp`, the FSGP 2027 lap optimizer. Nothing in `asc/` or the
Windows launcher imports it. [Lap optimizer](../guides/lap_optimizer.md) explains
the model and the method.

## fsgp.config

Parameter schema (frozen dataclasses, SI units with the unit in the field
name), the YAML loader for `data/fsgp_2027/` and the reference test car.

::: fsgp.config

## fsgp.track

Closed-loop tracks on a uniform grid: GPX and CSV loaders, elevation
smoothing, zero-sum grade, per-cell speed limits and synthetic builders.

::: fsgp.track

## fsgp.car

Resistance, actuator limits and motor losses.

::: fsgp.car

## fsgp.lap.theory

Closed forms for constant efficiencies: hold, regen-hold and array-band speeds,
brake speeds and costates.

::: fsgp.lap.theory

## fsgp.lap.dp

The dynamic-programming lap solver over (distance, kinetic energy).

::: fsgp.lap.dp

## fsgp.lap.phases

Splits a lap solution into phases.

::: fsgp.lap.phases

## fsgp.lap.simulate

An independent reference that optimizes where a forced sequence of phases
switches.

::: fsgp.lap.simulate

## fsgp.lap.table

Laps solved at several lambdas, their lower convex envelope and the `LapTable`.

::: fsgp.lap.table

## fsgp.lap.convex

Convex cross-check (needs CVXPY).

::: fsgp.lap.convex
