# FSGP lap model and optimization math

This page describes the Formula Sun Grand Prix lap optimizer in `fsgp/`. The
[ASC guide](asc.md) describes the road planner.

Formula Sun Grand Prix is scored by laps completed on a closed course. The lap problem
is to choose the motor and brake forces that complete one lap for the least energy at a
given price of time. The solutions at several prices give $E_{lap}(T)$, the bus traction
energy that one lap needs at lap time $T$.

A separate event planner will choose the lap time for each part of the event. It
will use $E_{lap}(T)$, the forecast array power, and the regulations. It is not
built yet.

## Architecture

`fsgp.config` reads the car, track, and event values from YAML. `fsgp.car` turns the
car values into forces, limits, and losses. `fsgp.track` turns a GPX or CSV line into
a `Track` with a grade, a curvature, and a speed limit for each cell.

`fsgp.lap.dp` solves one lap for one time price and returns a `LapSolution`. Two
modules use that result:

- `fsgp.lap.phases` splits the lap into control phases such as power, hold, coast,
  and regen.
- `fsgp.lap.table` solves the lap at several time prices and stores $E_{lap}(T)$ as a
  `LapTable`.

Three modules check the solver. `fsgp.lap.theory` holds the closed forms,
`fsgp.lap.simulate` is a separate simulator, and `fsgp.lap.convex` solves a convex
form of the problem.

The planner in `asc/` steps through time because the clock limits a road day. The lap
optimizer steps through distance because grades and speed limits are at fixed places on
the track.

## Sign convention and units

The model uses SI units, and names in the code end in their unit. The motor force at
the wheel $F$ is positive when driving. It is negative during regenerative braking
(regen), in which the motor slows the car and charges the battery. The friction
brake force $B$ is never negative. Positive battery power means discharge. Uphill
grade is positive, and grade is stored as $\sin\theta$.

The state is the kinetic energy $K = \tfrac12 m v^2$ along distance $x$:

$$
\begin{aligned}
\frac{dK}{dx} &= F - B - R(v) + G(x), \qquad \frac{dt}{dx} = \frac1v, \\
R(v) &= c_0 + c_1 v + c_2 v^2, \\
c_0 &= m g C_{rr}, \qquad c_2 = \tfrac12 \rho C_d A, \qquad G = -m g \sin\theta .
\end{aligned}
$$

$R$ is the resistance force and $G$ is the gravity force along the track. Here $m$ is the
mass of the car, $g$ is the gravitational acceleration, $C_{rr}$ is the rolling-resistance
coefficient, $\rho$ is the air density, and $C_d A$ is the drag area. The
coefficient $c_1$ is zero unless a coast-down test shows a drag term that is linear in
speed.

The motor bus power depends on the direction of the force:

$$
P_m =
\begin{cases}
F v/\eta_d, & F \ge 0, \\
\eta_r F v, & F < 0.
\end{cases}
$$

$\eta_d$ is the drive efficiency, and $\eta_r$ is the regen efficiency.

The array produces $P_s$, and the car's other electronics use a constant auxiliary load
$P_{aux}$. The net array power is $s = P_s - P_{aux}$, and the battery power is
$P_b = P_m - s$. The battery stores only a fraction $\eta_B$ of the energy that charges
it, so the battery energy rate is

$$
\ell =
\begin{cases}
P_b, & P_b \ge 0, \\
\eta_B P_b, & P_b < 0.
\end{cases}
$$

## Optimization problem

For a time price $\lambda$ in watts, the lap problem is

$$
\min_{F,\,B} \oint \frac{\ell + \lambda}{v}\,dx
\qquad \text{with } v(0) = v(L).
$$

The integral is the battery energy plus $\lambda$ times the lap time. The time price is
the energy that the lap may spend to finish one second sooner. A larger $\lambda$ gives
a faster lap that uses more energy. The lap must end at the speed at which it started,
so that it can repeat.

The controls are the motor force and the brake force. Their limits and the speed limit are

$$
\begin{aligned}
0 \le F &\le \min(F_{max}, P_{max}/v) && \text{when driving}, \\
-F &\le \min(F_{rg}, P_{rg}/v) && \text{when regenerating}, \\
0 \le B &\le B_{max}, \\
v &\le v_{lim}(x).
\end{aligned}
$$

$F_{max}$ and $P_{max}$ are the largest drive force and drive power. $F_{rg}$ and $P_{rg}$
are the same limits for regen, and $B_{max}$ is the largest brake force.

## Hold speeds and control phases

With constant efficiencies the best lap is a sequence of a few control phases.
`fsgp.lap.theory` holds the closed forms for them, with $\phi(v) = v R(v)$ and
$\psi(v) = v^2 R'(v)$.

At constant speed, one metre costs $R(v)/\eta_d$ in energy and $(\lambda - s)/v$ in
time. Setting the derivative of the sum to zero gives the hold speed $V$:

$$
\psi(V) = \eta_d(\lambda - s).
$$

A grade adds a constant to the force and drops out of the derivative. The best speed is
therefore the same on every grade that the motor can hold while it is still driving.

The other speeds satisfy these conditions, where $\eta_{rt} = \eta_d\eta_r\eta_B$ is the
round-trip efficiency:

| Quantity | Condition |
|---|---|
| array-charging hold $W$ | $\psi(W) = \eta_d(\lambda/\eta_B - s)$, for $s > 0$ and $\eta_B < 1$ |
| regen hold $U$ | $\psi(U) = (\lambda/\eta_B - s)/\eta_r$ |
| regen start, coasting from $V$ | $\eta_{rt}\,\phi(v) = \phi(V) + \phi'(V)(v - V)$, for $s = 0$ |
| brake start without regen | $v = \psi(V)/\phi'(V)$, for $s = 0$ or $\eta_B = 1$ |

Let $J$ be the lowest cost to finish the lap from a given point, where the cost is the
battery energy plus $\lambda$ times the time. The costate $\mu = -\partial J/\partial K$ is
the cost that one more joule of kinetic energy saves. The best phase depends on its
value:

| Costate $\mu$ | Phase | Where it occurs |
|---|---|---|
| above $1/\eta_d$ | full power | steep climbs and corner exits |
| $1/\eta_d$ | hold $V$ | level road and gentle grades |
| between $\eta_B\eta_r$ and $1/\eta_d$ | coast | before and on descents, and before corners |
| $\eta_B\eta_r$ | regen hold $U$ | long steep descents |
| below $\eta_B\eta_r$ | full regen | before slow corners |
| below 0 | regen and friction brake | before the slowest corners |

When $s > 0$ and $\eta_B < 1$, there are two more phases between hold $V$ and coast. In
one, the motor uses exactly the net array power and the battery current is zero. In the
other, the car holds $W$ while the array charges the battery.

Coasting saves energy because a joule sent to the wheel and recovered by regen returns
less than a joule to the battery. A descent is steep when gravity exceeds the resistance
at $V$. The car starts to coast before a steep descent, crosses the crest below $V$, and
speeds up on the slope. If it held $V$ to the crest, it would lose more energy to drag
or regen on the way down. Before a steep climb, the car goes to full power ahead of the
foot. Its speed then falls on the climb.

## Solution method

`fsgp.lap.dp.solve_lap` is a dynamic program (DP) over distance and kinetic energy. Let
$J_i(K)$ be the lowest cost to finish the lap from node $i$ with kinetic energy $K$. The
solver works backward from the end of the lap:

$$
J_i(K) = \min_{F,\,B}\left[(\ell + \lambda)\,\Delta t + J_{i+1}(K')\right],
$$

where $\Delta t$ is the time in the cell and $K'$ is the kinetic energy at its end. The
speeds at the start and the end of the cell are $v$ and $v'$. The solver then steps
forward from the start and applies the best control in each cell.

- **Distance.** The solver splits the track into uniform cells. Controls
  are constant in a cell, so $K$ is linear in $x$ and the cell time is exactly
  $2\Delta x/(v + v')$. Resistance uses the mean $K$ of the cell, so the energy balance
  of each cell is exact to round-off.
- **Kinetic energy.** The grid is uniform in $K$, and a monotone cubic (PCHIP)
  interpolates the cost between its nodes. A speed grid cannot represent coasting. At
  15 m/s, one 0.1 m/s step over 10 m is a 45 N force step, and the reference car has only
  31 N of drag.
- **Controls.** The solver tries coast, full power, full regen, the exact hold force,
  the force that gives zero battery current, and braking to the next speed limit or
  feasibility boundary. A power limit applies to the mean speed of the cell, so the mean
  power in a cell never exceeds it.
- **Feasibility.** The solver works backward to find the range of $K$ at each node from
  which the car can finish within every limit. It extrapolates the cost just outside
  that range. Otherwise the range would shrink by one node per cell.
- **Periodicity.** The solver repeats the lap until the differences in $J$ converge. It
  then picks the start state with the cheapest lap and forces the last cell back to that
  state, so $v(0) = v(L)$ exactly.

`LapSolution` also holds values that the later tools need:

- Rolling and aerodynamic work are stored separately, so that measured laps can correct
  each one.
- $M = \oint P_m^2\,dt$ gives the $I^2R$ loss in the pack.
- $\delta$ is the largest rise in pack energy within a lap. It shows when the pack is too
  full for regen.

## Lap tables

`fsgp.lap.table.build_lap_table` solves the lap at each $\lambda$, with regen on and
with regen off. It keeps the lower convex envelope of $(T, E)$. As $\lambda$ grows, $T$
does not increase, and the slope of the envelope is

$$
\frac{dE}{dT} = -\lambda .
$$

The table returns this price as $\lambda'(T) = -dE/dT$. Between two solved points, it
interpolates $\lambda'$ as a power of $T$ that matches $\lambda$ at both points. Once a
limit stops the car from going faster, a larger $\lambda$ gives the same lap and no
longer equals the slope. The table then derives the slope at the faster point from the
straight line between the two points.

Space the $\lambda$ values evenly on a log scale. In tests on four synthetic 4 km tracks
with hills, corners, or speed limits, 7 values gave an RMS slope error of up to 3 %, and
13 values gave about 1 %. The largest error with 13 values was 15 %. Every error above
5 % was within 6 s of the fastest lap.

Tables use $s = 0$ and $\eta_B = 1$. The event planner will add the array power, the
auxiliary load, and the pack losses.

## Verification

Three independent methods check the solver, and the tests run all of them:

- **Closed forms.** On simple tracks the solver must reproduce the hold speeds and the
  costates above.
- **Reference simulator.** `fsgp.lap.simulate` integrates a forced sequence of phases
  and optimizes the points where the phases switch. It shares no solver code with the DP.
- **Convex form.** `fsgp.lap.convex` solves the problem with CVXPY for $c_1 = 0$ and no
  power limits. Its cost is a lower bound on the DP cost. A DP cost below it means an
  error in the energy accounting.

The cost is flat near the best switch point. When two solutions differ, compare their
costs before their switch points. If a test fails, find out whether the solver or the
expected value is wrong before you change either one.

## Track preparation

A GPX or CSV file must hold one lap of the line that the car drives:

- A GPX file needs an elevation at every point.
- A CSV file needs an `elevation_m` column, and either `lat` and `lon` columns or a
  `distance_m` column. An optional `speed_limit_mps` column sets the speed limit at each
  point, where `0` means no limit.

The loader finds the end of the lap where the car passes its first point again. It can
confuse two lanes that run the same way less than 12 m apart at the start line. If the
track has such lanes, start the recording somewhere else.

## Configuration

The FSGP 2027 values are YAML files in `data/fsgp_2027/`:

- `car.yaml` holds the `CarParams`. It has the reference car's values as a placeholder.
- `track.yaml` holds the `TrackSettings`.
- `event_rules.yaml` holds the `EventRules`. A rule is `null` until its value is known
  from the published regulations.

`CarParams` is separate from the `VehicleParams` that `asc/` uses. A change to one does
not change the other. To solve a lap without regen, set the regen efficiency to zero with
`car.replace(regen_efficiency=0.0)`.

## Model limitations and calibration

This is a first-order lap model, and the car values are placeholders. Fit them to track
tests before you use a lap time or an energy as a prediction. The repository has no
Ozarks International Raceway centreline yet, so every track in the tests is synthetic.

The efficiencies are constant. Real motor and battery losses grow with the square of the
current. With those losses, the best lap changes force gradually instead of switching
between phases, and the speed falls on every climb.

Cornering drag is in the model, but its coefficient is zero until someone measures it.
The model has no wind, motor temperature, or battery temperature. Wind does not cancel
over a closed lap, because drag depends on the square of the airspeed.

A `Track` is one fixed racing line. To compare two lines, build a table for each. The
convex form has no power limits, so it does not check a lap on which the power limit
binds. The reference simulator does model the power limit.

## Glossary

| Term | Meaning |
|---|---|
| Array | The solar panels on the car |
| Bus | The electrical connection between the battery, the array, and the motor |
| Coast | A phase with no motor force and no brake force |
| Control | The motor force or the brake force, which the solver chooses in each cell |
| Costate $\mu$ | The cost that one more joule of kinetic energy saves, where the cost is battery energy plus $\lambda$ times time |
| Crest, foot | The top and the bottom of a climb |
| DP | Dynamic programming, which solves the lap backward one cell at a time |
| Envelope | The lower convex boundary of the solved $(T, E)$ points |
| Hold | A phase at constant speed. In the ASC guide, a hold is a mandatory stop |
| Regen | Regenerative braking, in which the motor slows the car and charges the battery |
| Time price $\lambda$ | The energy that the lap may spend to finish one second sooner, in watts |

## References

The model combines results from these papers. The form that combines the drive, regen, and
battery efficiencies is the team's own.

- Hold speeds with a solar array: P. Howlett, P. Pudney, T. Tarnopolskaya, and D. Gates,
  "Optimal driving strategy for a solar car on a level road", *IMA Journal of Mathematics
  Applied in Business and Industry* 8:59-81, 1997.
- Hold speeds on hills: P. Howlett and P. Pudney, "An optimal driving strategy for a solar
  powered car on an undulating road", University of South Australia, 1998.
- Resistive battery loss: P. Pudney and P. Howlett, "Critical speed control of a solar
  car", *Optimization and Engineering* 3:97-107, 2002.
- Costate, coasting, and switch points: A. Albrecht, P. Howlett, P. Pudney, X. Vu, and
  P. Zhou, "The key principles of optimal train control", Parts 1 and 2, *Transportation
  Research Part B* 94:482-508 and 94:509-538, 2016.
- Convex form: N. Moehle, "Optimal racing of an energy-limited vehicle",
  [arXiv:2306.06419](https://arxiv.org/abs/2306.06419), 2023.
- Solar car on a circuit: E. Atmaca, "Energy management of solar car in circuit race",
  *Turkish Journal of Electrical Engineering and Computer Sciences* 23(4), 2015.
