# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller recipe for the FWXVI Strategy Windows desktop application."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata


ROOT = Path(SPECPATH).parents[1]

# Keep bundle inputs allowlisted. In particular, do not copy whole source
# directories that could later contain a local .env file, settings export,
# build-machine credential, or telemetry capture.
route_dir = ROOT / "data" / "asc_2026"
datas = [
    (str(path), "data/asc_2026") for path in sorted(route_dir.glob("*.gpx"))
]
datas += [
    (str(route_dir / "README.txt"), "data/asc_2026"),
    (str(ROOT / "test" / "test1.csv"), "test"),
    (str(ROOT / "test" / "test1.yaml"), "test"),
]

# keyring discovers some backends dynamically. Collect its built-in backends and
# distribution metadata so Windows Credential Manager remains available when
# running from the frozen application.
hiddenimports = collect_submodules("keyring.backends")
datas += copy_metadata("keyring")
datas += collect_data_files("tzdata")
hiddenimports += ["simulation.irradiance", "simulation.solcast"]

a = Analysis(
    [str(ROOT / "packaging" / "windows" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "PyQt6", "PySide6"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FWXVI Strategy",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    version=str(ROOT / "packaging" / "windows" / "version_info.txt"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="FWXVI Strategy",
)
