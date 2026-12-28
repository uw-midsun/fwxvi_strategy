# FWXVI Strategy

**Midnight Sun Team #24 -- MSXVI Strategy Simulation & Optimization**

This project provides the simulation and race strategy tools for the Midnight Sun solar car.

## Getting Started

You need Python 3.11 or newer. From the repository root, run:

```bash
# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install the project so that your code changes take effect
pip install -e ".[test]"

# Run the desktop app
python -m asc.main

# Run the tests
pytest test/ -v
```

To install the app on Windows without Python, see
[Windows installation](windows-install.md).

## API Reference

The ASC 2026 planner is documented on: [asc/](api/asc.md). The
[ASC guide](guides/asc.md) explains its architecture and math.

The FSGP 2027 lap optimizer is documented on: [fsgp/](api/fsgp.md). The
[FSGP guide](guides/fsgp.md) explains its architecture and math.
