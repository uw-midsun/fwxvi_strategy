# MSXVI Strategy
![](docs/architecture.svg)

## About
This repository contains the work of the Midnight Sun ~~Strategy team~~, including code for setting up and interacting with a simulator and optimization algorithms.

## FSGP & ASC
FSGP serves as a qualifying event for ASC. 

    Scoring is based on the highest overall official distance driven or laps completed over the duration of the event with ties being broken by the lowest overall official elapsed time or fastest lap" in other words maximising distance for a fixed time. 

If qualified, the objectives of ASC are the following:

    1. To complete the American Solar Challenge base route without trailering.
    2. To complete as many official miles as possible. (1st Tiebreaker)
    3. To complete the distance in the shortest elapsed time. (2nd Tiebreaker)

Successfully achieving these objectives hinges on two factors: 
- designing an efficient solar car (less power out)
- following an optimal race strategy

Race strategy boils down to a single question:

### **What speed should we drive at?**

We address this question by leveraging the route, weather, and solar irradiance data. 

## Simulator

The Python simulator models aerodynamic drag, rolling resistance, signed road
grade, propulsion and regenerative efficiency, auxiliary load, solar input, and
battery state of charge. ASC 2026 GPX elevation is integrated at route terrain
boundaries so coarse optimizer timesteps do not erase short climbs and descents.

## Optimizer

The app offers several complementary speed-profile methods:

- **Feasible Completion** performs a deterministic constant-speed sweep for a
  dependable route-completion baseline.
- **SLSQP** is the fast, gradient-based constrained optimizer.
- **COBYLA** is a derivative-free constrained local optimizer.
- **Differential Evolution** is a deterministic-seeded global search.
- **Exhaustive Grid** is a deliberately bounded correctness benchmark for small
  test problems; it refuses intractable full-race grids instead of silently
  shortening the horizon.

Every numerical method uses the same speed, distance, and pathwise minimum-SOC
checks, and returned candidates are simulated again before acceptance.
Race-day planning applies those methods to either one adjacent control interval
or a GPS-to-GPS slice of the official base route.

## Run from source

From the repository root:

Python 3.11 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m simulation.main
```

Windows developers can use the equivalent PowerShell commands, or install the
packaged desktop build described below.

The GUI defaults to the ASC 2026 route data in `data/asc_2026`, with a 9 AM
to 6 PM driving window, adjacent-control selection, an elevation tab, and live
Solcast GHI for the configured race date and Central-time route clock. It also
accepts start/end GPS coordinates, projects both onto the nearest official base
route segment, and plans only the forward route slice between them. Starting
SOC is configurable for plans made from the car's current race position. A GPS
slice cannot cross an intermediate mandatory control; that control must end the
run so its hold and updated state become inputs to the next plan.

Each run is intentionally bounded by the selected destination. If the car
cannot reach it within the driving window and SOC reserve, the planner returns
the furthest verified-safe partial profile and reports its predicted stopping
GPS coordinate. Control-to-control runs remain adjacent because intermediate
mandatory holds require their own timed planning step.

Configuration is split into **Run**, **Car**, and **Solar** tabs. The Car and
Solar tabs expose total mass, usable battery capacity, drag coefficient,
frontal area, rolling resistance, drivetrain and regenerative efficiencies,
auxiliary load, air density, array area, and panel efficiency. GUI values use
team-friendly kg, kWh, watts, square metres, and percentages; they are converted
to the simulator's SI units only after the complete settings snapshot passes
validation. Every one of these vehicle and array parameters is saved to
per-user persistent application storage as soon as it is edited and restored
on the next launch. On Windows this uses the current user's registry-backed Qt
settings, so installed and portable builds share the same values without
putting settings into the distributable folder. Stationary solar charging
during modeled mandatory holds and official control waits can also be enabled
or disabled from the Run tab.

All operator-facing speeds are shown in km/h. The **Speed check** scenario runs
the same longitudinal physics model at one slider-controlled constant speed,
then reports SOC loss in percentage points and Wh. It supports a zero-grade
flat track of a specified distance or a start/end GPS section snapped to the
official ASC route. Irradiance is always an explicit input: every check can use
a constant GHI value in W/m², while GPS checks can instead use a frozen Solcast
route forecast based on the date, time, API key, and sampling settings in the
Solar tab.

Run tests from the repository root:

```bash
pip install pytest
pytest test/ -v
```

## Live Solcast irradiance

Race-day runs prefetch GHI from Solcast before optimization. Forecasts are
sampled at a bounded set of route locations, frozen for the complete run, and
looked up locally by route distance, race day, and time. Solcast period means
are applied to their averaging intervals rather than treated as instantaneous
samples. If part of today's simulation has elapsed, recent live estimated
actuals are merged with the future forecast.

Set the race date, IANA timezone, forecast period, route-site spacing, and
per-run request cap in the GUI. The app reports the planned request count and
cache hits. Successful responses are cached for 15 minutes in the current
user's operating-system cache directory. Cache files contain weather responses
and non-secret request parameters, never the API key.

Solcast forecasts extend at most 14 days and live estimated actuals cover the
preceding seven days. Missing credentials, quota/rate errors, network errors,
or incomplete coverage stop the run with an explicit error; there is no
synthetic weather fallback. Unchecking **Live Solcast** is an explicit no-solar
mode and sets GHI to zero. Test CSV/YAML scenarios use their bundled irradiance
fixtures and never contact Solcast. See the
[Solcast API documentation](https://docs.solcast.com.au/) for account-specific
limits and product details.

### API-key storage

The **Solcast key** field in the GUI is masked and saves to the current user's
operating-system credential store (Windows Credential Manager on Windows). It
does not write the key into source files or the packaged application.

For local development only, copy `.env.example` to `.env` and set
`SOLCAST_API_KEY`. Local `.env` files are Git-ignored and excluded from source,
wheel, portable, and installer builds. An exported `SOLCAST_API_KEY` takes
precedence over the credential store and `.env` fallback.

Each teammate should use a credential authorized for their account/team use.
Do not distribute cached Solcast data or derived products outside the usage
rights of the team's Solcast subscription.

### Windows

Team members can install a per-user desktop build without Python or
administrator access. Download the installer or portable ZIP from the
**Windows distributable** GitHub Actions workflow. Developers can build both on
Windows with:

```powershell
.\packaging\windows\build.ps1
```

From WSL, run the native Windows build through the included wrapper:

```bash
./packaging/windows/build-from-wsl.sh --open
```

This uses Windows Python rather than attempting to cross-compile under Linux.
The runnable application and portable ZIP are written to the Windows user's
`Downloads\FWXVI-Strategy` folder. A setup installer is also produced when
Inno Setup 6 is installed on Windows. The portable ZIP is a shareable,
self-contained trial build: recipients extract the entire archive on a 64-bit
Windows machine and launch `FWXVI Strategy.exe`; they do not need Python or
administrator access. Per-user settings and Solcast credentials are not
included in the ZIP.

See [Windows installation and distribution](docs/windows-install.md) for the
installer, portable build, SmartScreen, and release instructions.

ASC 2026 checkpoint opening, earliest-release, checkpoint/loop close,
driving-resumption, Stage opening/close, and Stage start times are encoded from
the Official Route Book, with the Amarillo opening correction from Route
Bulletin #3. Official 30-minute checkpoint/Stage loop holds, 5-minute
post-loop holds, the 7:00 am–8:00 pm non-impound charging window, and the
9:00 am–6:00 pm nominal Tour day are enforced by the race-day planner. The
Official Route Book and later Route Bulletins remain the source of truth.

## Model status

The simulator now uses the standard first-order longitudinal road-load model:
aerodynamic drag, rolling resistance, signed grade force, drivetrain efficiency,
solar input, optional auxiliary load, and battery SOC integration. It is good
enough for strategy exploration, route timing, and comparing loop decisions.

It is not yet a calibrated race model. The configured minimum SOC is a team
safety reserve, not an assertion about the official ASC rules. The next
accuracy step is to fit mass, CdA, rolling resistance, drivetrain efficiency,
auxiliary load, and array output against telemetry from the car. A
higher-fidelity version should also add motor efficiency maps, pack
voltage/current limits, array incidence/temperature effects, wind effects,
traffic stops, route-specific posted speed limits, and official Route Book
timing data. The optional-loop chooser is currently greedy rather than a global
multi-control optimizer. Race-day state is advanced explicitly by starting a
new run from the current GPS point, time, and SOC; the app does not maintain a
multi-day tour timeline.
