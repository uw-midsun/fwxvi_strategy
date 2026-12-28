# MSXVI Strategy
## About
This repository contains the work of the Midnight Sun ~~Strategy team~~, including code for setting up and interacting with a simulator and optimization algorithms.

The code is split into one package per event:

- **`asc/`** is the desktop app that plans speeds along the American Solar
  Challenge route. The [ASC guide](docs/guides/asc.md) explains its architecture
  and math.
- **`fsgp/`** is the lap optimizer for the Formula Sun Grand Prix. The
  [FSGP guide](docs/guides/fsgp.md) explains its architecture and math. It is a
  Python library with no GUI. Its car values are placeholders, and the repository
  has no Ozarks International Raceway track data yet.

The sections below cover the `asc/` app.

## FSGP & ASC
FSGP serves as a qualifying event for ASC. 

    "Scoring is based on the highest overall official distance driven or laps completed over the duration of the event with ties being broken by the lowest overall official elapsed time or fastest lap"

The goal is to maximise distance in a fixed time.

If qualified, the objectives of ASC are the following:

    1. To complete the American Solar Challenge base route without trailering.
    2. To complete as many official miles as possible. (1st Tiebreaker)
    3. To complete the distance in the shortest elapsed time. (2nd Tiebreaker)

These objectives depend on two factors:
- designing an efficient solar car (less power out)
- following an optimal race strategy

Race strategy answers one question:

### **What speed should we drive at?**

We answer it with route, weather, and solar irradiance data.

## Run from source

You need Python 3.11 or newer. From the repository root, install the project and start
the app:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
python -m asc.main
```

Keep the `-e` flag. Without it, `pytest` tests an installed copy and ignores your code
changes.

Windows developers can use the equivalent PowerShell commands, or install the
packaged desktop build described below.

Run tests from the repository root:

```bash
pytest test/ -v
```

To read these docs as a website, with the API reference, run `mkdocs serve` and open
<http://127.0.0.1:8000>.

## Live Solcast irradiance

The app gets its sunlight forecast from Solcast as global horizontal irradiance
(GHI). GHI is the solar power that reaches one square metre of level ground.

Set the race date, IANA timezone, forecast period, route-site spacing, and
per-run request cap in the GUI. The app reports the planned request count and
cache hits. Successful responses are cached for 15 minutes in the current
user's operating-system cache directory. Cache files contain weather responses
and non-secret request parameters, never the API key.

Solcast forecasts extend at most 14 days and live estimated actuals cover the
preceding seven days. Missing credentials, quota/rate errors, network errors, or
incomplete coverage stop the run with an error. There is no synthetic weather
fallback.

If you clear **Use live Solcast forecast**, ASC route runs use zero GHI. The other two
scenarios ignore that checkbox. A **Speed check** uses its own **Irradiance source**
setting, which starts at a constant 800 W/m². Test files use the irradiance in the file
and never contact Solcast. See the [Solcast API
documentation](https://docs.solcast.com.au/) for account-specific limits and
product details.

### API-key storage

The **Solcast API key** field in the GUI is masked and saves to the current user's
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

See [Windows installation and distribution](docs/windows-install.md) for the
installer, portable build, SmartScreen, and release instructions.

The race-day planner enforces the ASC 2026 control times in `asc/route.py`. The Official
Route Book and later Route Bulletins remain the source of truth.

## Model status

The simulator is not yet a calibrated race model. The
[ASC guide](docs/guides/asc.md#model-limitations-and-calibration) lists what is missing.
