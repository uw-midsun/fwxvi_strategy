# Lap optimizer (FSGP 2027)

Formula Sun Grand Prix is scored by laps completed on a closed course. The
strategy software has two parts:

* The **lap optimizer** in `fsgp.lap` finds the cheapest way to drive one lap
  for a given price of time. It solves the lap at several prices to give
  $E_{lap}(T)$, the bus traction energy that one lap needs at lap time $T$. This
  page describes it.
* The **event planner** is a later phase. It will pick a target lap time for each
  stint from $E_{lap}(T)$, forecast array power and the regulations.

`fsgp.config.CarParams` holds all car parameters. The tests use a fixed
reference car, not the team's car.

## Model

The state is kinetic energy $K = \tfrac12 m v^2$ along distance $x$. The
controls are the motor force at the wheel $F$ (drive positive, regen negative)
and the friction brake $B \ge 0$.

$$
\begin{aligned}
\frac{dK}{dx} &= F - B - R(v) + G(x), \qquad \frac{dt}{dx} = \frac1v, \\
R(v) &= c_0 + c_1 v + c_2 v^2, \quad c_0 = m g C_{rr}, \quad
c_2 = \tfrac12 \rho_{air} C_d A, \quad G = -m g \sin\theta .
\end{aligned}
$$

Motor bus power is $P_m = F v / \eta_d$ when driving and $\eta_r F v$ when
regenerating. `fsgp.car.CarModel.bus_power_w` computes it. With net array power
$s = P_s - P_{aux}$, the battery power is $P_b = P_m - s$. The battery energy
rate is $\ell = P_b$ when discharging and $\eta_B P_b$ when charging. For a time
price $\lambda$ in watts, the lap problem is

$$
\min \oint \frac{\ell + \lambda}{v}\,dx \quad\text{with } v(0) = v(L),
$$

subject to $0 \le F \le \min(F_{max}, P_{max}/v)$,
$F \ge -\min(F_{rg}, P_{rg}/v)$ and $v \le v_{lim}(x)$.

## Closed forms

`fsgp.lap.theory` holds the results that are exact for constant
efficiencies, with $\phi(v) = vR(v)$ and $\psi(v) = v^2 R'(v)$:

| Quantity | Condition |
|---|---|
| hold speed $V$ | $\psi(V) = \eta_d(\lambda - s)$, on any grade |
| array-charging hold $W$ | $\psi(W) = \eta_d(\lambda/\eta_B - s)$, for $s > 0$, $\eta_B < 1$ |
| regen hold $U$ | $\psi(U) = (\lambda/\eta_B - s)/\eta_r$ |
| regen start, coasting from $V$ | $\rho\,\phi(v) = \phi(V) + \phi'(V)(v - V)$, $\rho = \eta_d\eta_r\eta_B$ |
| brake start without regen | $v = \psi(V)/\phi'(V)$ |
| costate $\mu = -\partial J^*/\partial K$ | $1/\eta_d$ on a hold, $\eta_B\eta_r$ on a regen hold |

## Method

`fsgp.lap.dp.solve_lap` is a dynamic program (DP) over distance and kinetic
energy.

* **Distance.** The track is split into uniform cells of about 10 m. Controls
  are constant in a cell, so $K$ is linear in $x$ and the cell time is exactly
  $2\Delta x/(v + v')$. Resistance uses the mean $K$ of the cell, so the energy
  balance of each cell is exact to round-off.
* **Kinetic energy.** The grid has 400 uniform nodes. The solver interpolates
  the cost-to-go between them with a monotone cubic (PCHIP). A speed grid cannot
  represent coasting. One 0.1 m/s step over 10 m is a 45 N force step at 15 m/s,
  and the reference car has only 31 N of drag.
* **Controls.** The solver tries coast, full power, full regen, the exact hold
  force, the force that gives zero battery current, and braking to the next
  speed limit or feasibility boundary. A power limit applies to the mean speed
  of the cell, so the mean power in a cell never exceeds it.
* **Feasibility.** The solver works backward from the end of the lap to find the
  range of $K$ at each node from which the car can finish legally. It
  extrapolates the cost-to-go just outside that range. Otherwise the range would
  shrink by one node per cell.
* **Periodicity.** The solver repeats the lap until the relative cost-to-go
  converges. It then picks the start state with the cheapest lap, where the last
  cell is forced back to the start state. This makes $v(0) = v(L)$ exact.

`LapSolution` holds the speed, motor force and brake force along the lap, the
lap time, the bus and objective energy, and the costate. It also holds values
that later phases need:

* Rolling and aerodynamic work, kept separate because Phase 3 fits a scale
  factor to each.
* $M = \oint P_m^2\,dt$, for the pack's $I^2R$ loss in Phase 2.
* The largest rise in pack energy within a lap, $\delta$. It shows when the pack
  is too full for regen.
* The cost-to-go table and a feedback `policy`, for Phase 4.

### Lap tables

`fsgp.lap.table.build_lap_table` solves the lap at each $\lambda$, with regen on
and with regen off. It keeps the lower convex envelope of $(T, E)$. As $\lambda$
grows, $T$ does not increase, and $dE/dT = -\lambda$. Between two solved points,
$\lambda'(T)$ follows the power of $T$ that joins their $\lambda$. Once a limit
stops the car from going faster, a larger $\lambda$ gives the same lap and is no
longer the slope there. The chord then sets the slope at that end.

Space the $\lambda$ values evenly on a log scale. We tested four synthetic 4 km
tracks with hills, corners or speed limits. With 7 values, the RMS slope error
was up to 3 %. With 13 values it was about 1 %. The largest error with 13 values
was 15 %, and every error above 5 % was within 6 s of the fastest lap.

Tables use $s = 0$ and $\eta_B = 1$. The planner will add array power, auxiliary
load and pack losses. A table is saved as JSON with a SHA-256 hash of its inputs.
The file holds the solved laps, and loading it rebuilds the envelopes. The loader
refuses a file from an older format, so build that table again.

### Checks

* `fsgp.lap.simulate` is an independent reference. It integrates a forced
  sequence of phases (hold, power, coast, regen) with fine RK4 steps and
  optimizes the points where the phases switch. The DP's cost agrees with it to
  within 15 J on every feature case.
* `fsgp.lap.convex` solves the convex form of the problem ($c_1 = 0$, no
  power limits) with CVXPY. It is a lower bound on the DP's cost.

## Tracks

`fsgp.track.Track` is one racing line on a uniform grid. Each node has a distance
and a smoothed elevation. Each cell has a grade, a curvature and the lowest speed
limit within it.

The GPX and CSV loaders smooth the elevation. If a closed lap ends at a different
elevation from its start, the loader spreads the error evenly around the lap. If
the recording stops up to 100 m short of the start line, the loader first
continues the nearby slope across the gap. A CSV file can set `speed_limit_mps`
for each point. The general limit in `track.yaml` applies only when the file has
no such column. The functions `level`, `feature`, `from_grades` and `sinusoid`
build exact synthetic tracks for tests.

A closed lap ends where the car passes its first point again, on the same
heading and within 10 m to the side. The loader drops the points after that. If
the recording stops up to 30 m before the line on a straight, the loader
continues it to the line. It refuses a recording that holds more than one lap,
that passes the start but misses it, or that stops more than 100 m from it. Two
lanes that run the same way less than 12 m apart at the start line can be
mistaken for each other, so start the recording somewhere else.

A CSV file needs either `lat` and `lon` or `distance_m`. If it has both, the
loader uses `lat` and `lon`. A GPX file must hold one track, which is the line
the car drives. The loader refuses a file with several, such as the left and
right edges.

The CSV loader refuses a blank or non-numeric value and names the file, row and
column. It also refuses `nan`, except in the `speed_limit_mps` column, where `0`,
`inf` and `nan` mean no limit. It refuses a negative limit and any other column
with `limit` or `max` in its name. Both loaders refuse a latitude outside -90 to
90.

No Ozarks International Raceway centreline is in the repository yet.

## Configuration

The FSGP 2027 values are YAML files in `data/fsgp_2027/`:

* `event_rules.yaml` holds the `EventRules`. A rule is `null` until its value is
  known from the published regulations.
* `car.yaml` holds the `CarParams`. It has the reference car's values as a
  placeholder.
* `track.yaml` holds the `TrackSettings`.

The loader refuses a value of the wrong type or a field that is set twice. It
names the file and the field.
Write clock times as `HH:MM` or in seconds. `0700` is refused.

To solve a lap without regen, set the car's regen efficiency to zero:
`car.replace(regen_efficiency=0.0)`.

## Example

```python
from fsgp.config import reference_car
from fsgp.lap.dp import solve_lap
from fsgp.lap.phases import segments
from fsgp.lap.table import build_lap_table
from fsgp.track import feature

car = reference_car()
track = feature([(200.0, -0.05)], buffer_m=2000.0)  # 5 % descent, level buffers
lap = solve_lap(track, car, lam_w=511.58)
for phase in segments(lap):
    print(phase.kind, phase.start_m, phase.end_m, round(phase.v_end_mps, 2))

table = build_lap_table(track, car, lams_w=[400.0, 500.0, 600.0, 800.0])
print(table.energy(280.0), table.lam_prime(280.0))
```
