# ASC strategy model and optimization math

This page describes the American Solar Challenge planner in `asc/`. The
[FSGP guide](fsgp.md) describes the lap optimizer for the Formula Sun Grand Prix.

The strategy problem is to choose a speed profile that maximizes official
distance while respecting the driving window, route limits, and a
team-configured battery reserve. If two results cover the same distance, the
better result is the one that uses less elapsed time or retains more energy,
depending on the scenario being solved.

The configured minimum SOC (20% by default) is an engineering safety reserve.
It is not encoded as an official ASC rule.

## Sign convention and units

The model uses SI units. Forward speed is non-negative, road grade is an angle,
and positive battery power means discharge. Negative battery power means
charging.

For speed $v$ and road angle $\theta$, wheel-side road load is

$$
\begin{aligned}
P_{rr} &= C_{rr} m g \cos(\theta) v, \\
P_{drag} &= \frac{1}{2}\rho C_d A v^3, \\
P_{grade} &= m g \sin(\theta) v, \\
P_{wheel} &= P_{rr} + P_{drag} + P_{grade}.
\end{aligned}
$$

An uphill has positive $P_{grade}$; a downhill has negative $P_{grade}$. The
three wheel terms are combined before applying drivetrain efficiency, because
gravity first offsets drag and rolling resistance on a descent:

$$
P_{drive} =
\begin{cases}
P_{wheel}/\eta_{drive}, & P_{wheel} \ge 0, \\
\eta_{regen}P_{wheel}, & P_{wheel} < 0.
\end{cases}
$$

The default regenerative efficiency is zero until the car's real regenerative
behavior is characterized, but the signed formulation supports a calibrated
value later.

For non-negative irradiance $G$,

$$
P_{solar} = A_{solar}\eta_{panel}\max(G,0).
$$

The net battery-side load is

$$
P_{net} = P_{drive} + P_{aux} - P_{solar}.
$$

The GUI exposes each variable vehicle term in these equations: mass, $C_d$,
frontal area, $C_{rr}$, array area, panel efficiency, usable battery capacity,
traction and regenerative efficiencies, auxiliary power, and air density.
Gravity remains an internal physical constant. Efficiencies entered as percent
and battery capacity entered as kWh are converted to fractions and joules,
respectively, before the optimizer and every simulation path receive the same
run-specific parameter snapshot. Result traces retain that snapshot and its
battery capacity so plots remain correctly scaled even if the next run uses a
different car setup.

Over an internal integration interval $\delta t$,

$$
E_{bat,k+1} = \min\left(E_{bat,max},
E_{bat,k} - P_{net,k}\delta t\right).
$$

Charging above pack capacity is recorded as curtailed energy. The lower state
is intentionally not clipped during feasibility calculations, so an optimizer
cannot hide a reserve violation.

## Route and time integration

Each optimizer decision speed is held for its configured timestep $\Delta t$:

$$
d_{k+1}=d_k+v_k\Delta t,
\qquad
d_N=d_0+\sum_{k=0}^{N-1}v_k\Delta t.
$$

Energy can be evaluated on smaller internal steps. Irradiance is sampled at the
midpoint of each internal interval. Route-aware simulations also split at each
GPX terrain boundary. For an interval from $d_a$ to $d_b$, the effective grade
is chosen so that

$$
\sin(\theta_{ab}) = \frac{h(d_b)-h(d_a)}{d_b-d_a}.
$$

Consequently, integrated gravitational work is exactly
$mg\,[h(d_b)-h(d_a)]$. Splitting at the original terrain boundaries also
preserves the nonlinear difference between traction and regenerative losses on
successive climbs and descents. Missing GPX elevations are interpolated by
route distance before grades are calculated.

## Live irradiance preparation

Race simulations resolve the configured local race date and seconds after
midnight into UTC. Before any optimizer evaluation, the app
fetches Solcast GHI at a bounded set of route-distance knots and freezes one
immutable snapshot. The standard Solcast endpoint serves one location per
request, so route spacing, location count, and a hard per-run request cap are
explicit configuration values.

Each Solcast GHI record is a mean over the interval ending at `period_end`.
Lookup therefore selects the period containing the simulation midpoint rather
than interpolating between end labels. GHI is linearly interpolated only in the
route-distance dimension between adjacent forecast locations. Completed
periods may come from live estimated actuals while future periods come from the
forecast endpoint. Missing temporal coverage is an error and is never replaced
with synthetic weather.

Base-route driving uses along-route interpolation. Optional-loop samples use
inverse-distance interpolation across the nearest prefetched forecast sites at
the loop GPX midpoint coordinates. This captures weather variation on extended
loops without spending additional Solcast transactions.

The optimizer and physics callbacks use only the prepared NumPy field; they do
not perform HTTP requests or parse timestamps. The same frozen snapshot is
reused for feasibility sweeps, numerical optimization, final simulation,
optional loops, checkpoint holds, and overnight charging.

## Optimization problem

For a free-distance scenario, the primary objective is

$$
\max_v \quad d_N,
$$

with a small final-SOC tie-break that cannot outweigh one metre of distance.
For a selected route, a deterministic sweep first finds the shortest feasible
constant-speed completion. A requested numerical optimizer may also test the
two immediately shorter, constant-infeasible durations under bounded iteration
caps. It then holds the selected distance and duration fixed and maximizes final
battery energy.

The bounded earlier-duration search improves the baseline but is not a proof
that no still-faster variable-speed profile exists. If completion is
impossible, the fallback returns the furthest pathwise-reserve-safe profile
found on a bounded constant-speed grid; it likewise does not claim a global
optimum.

All methods use the same physical constraints:

$$
\begin{aligned}
v_{min} &\le v_k \le v_{max}, \\
E_{bat,j} &\ge SOC_{min}E_{bat,max} && \text{for every simulated state }j, \\
d_N &\le d_{max} && \text{when a route limit applies}, \\
d_{target} &\le d_N \le d_{target}+\epsilon_d
&& \text{in route-completion mode}.
\end{aligned}
$$

Checking the reserve along the entire trajectory matters: adequate end-of-day
SOC does not make a profile feasible if the battery fell below reserve earlier.
Every returned candidate is re-simulated and checked rather than trusting a
solver's success flag alone.

## Available methods

- **Feasible Completion**: deterministic constant-speed route baseline.
- **SLSQP**: bounded, gradient-based constrained local optimization.
- **COBYLA**: derivative-free constrained local optimization.
- **Differential Evolution**: seeded population-based global search with a
  separate iteration cap for predictable GUI runs.
- **Exhaustive Grid**: complete enumeration on small benchmark problems. It
  raises an error when the requested grid is too large and never changes the
  horizon to make a run cheaper.

The exhaustive method is useful for verifying local/global methods on compact
cases. Numerically optimized route slices should normally use the deterministic
baseline, SLSQP, COBYLA, or Differential Evolution.

Race-day velocity-profile methods operate on either one adjacent control
interval or a GPS-to-GPS slice. GPS points are projected onto individual
official base-route segments before the route is sliced, which prevents an
input from snapping onto an artificial connector between GPX files. A
configured maximum snap distance rejects coordinates that are not plausibly on
the race route. GPS slices that cross an intermediate checkpoint or stage stop
are rejected so a velocity optimization cannot silently skip a mandatory hold.

The selected endpoint is a route cap. When it is unreachable within the
driving window or SOC reserve, the deterministic fallback compares safe
whole-timestep prefixes and returns the one with the most route progress. The
result records the predicted stopping latitude, longitude, and cumulative base
route distance. Starting SOC and driving-start time let the same planner be
rerun from live race state.

## Model limitations and calibration

This is a first-order strategy model, not yet a validated digital twin. The
vehicle parameters must be fitted against telemetry before race decisions rely
on absolute energy predictions. Future fidelity work includes motor efficiency
maps, pack voltage/current and charge-power limits, array incidence and
temperature effects, wind effects, and traffic/stop uncertainty.

The current optional-loop chooser is a transparent greedy planner based on
distance per elapsed second, not a proof of the globally best multi-control
loop sequence. The application deliberately does not build a multi-day tour;
checkpoint holds, new SOC, GPS position, and the next driving window are inputs
to the next planning run. Route-specific posted speed limits are not yet in the
GPX data, so the configured global speed bounds are planning assumptions.
Small gaps between adjacent control-area GPX files are treated as zero-distance
neutral joins: each segment's internal elevation work is preserved, but unknown
connector distance is not invented. The Official Route Book remains the source
of truth for those transitions.

![Implementation architecture](../architecture.svg)