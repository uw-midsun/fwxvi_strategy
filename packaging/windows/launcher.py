"""Entrypoint used by the frozen Windows application."""

from __future__ import annotations

from multiprocessing import freeze_support
from pathlib import Path
import sys


if not getattr(sys, "frozen", False):
    # Allow direct source-tree smoke tests as well as PyInstaller analysis.
    repository_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repository_root))


def _smoke_test() -> int:
    """Verify critical imports and bundled route data without opening the GUI."""
    import keyring
    import matplotlib
    import numpy
    import requests
    import scipy
    from PyQt5.QtCore import QSettings, QT_VERSION_STR
    from zoneinfo import ZoneInfo

    from simulation.route import load_asc_2026_route
    from simulation.solcast import default_cache_dir

    route = load_asc_2026_route()
    if not route.base_segments:
        raise RuntimeError("The bundled ASC 2026 route has no base segments")
    if ZoneInfo("America/Chicago") is None:
        raise RuntimeError("The bundled race timezone could not be loaded")

    cache_dir = default_cache_dir().resolve()
    frozen_root = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)).resolve()
    install_root = Path(sys.executable).parent.resolve()
    if cache_dir == frozen_root or frozen_root in cache_dir.parents:
        raise RuntimeError("Forecast cache resolved inside the frozen application")
    if cache_dir == install_root or install_root in cache_dir.parents:
        raise RuntimeError("Forecast cache resolved inside the install directory")
    cache_dir.mkdir(parents=True, exist_ok=True)
    probe = cache_dir / ".write-test"
    probe.write_text("ok", encoding="utf-8")
    probe.unlink()
    if not Path(requests.certs.where()).is_file():
        raise RuntimeError("The packaged HTTPS CA bundle could not be resolved")

    settings = QSettings(
        QSettings.NativeFormat,
        QSettings.UserScope,
        "Midnight Sun Solar Car Team",
        "FWXVI Strategy",
    )
    probe_key = "packaging-smoke-test"
    settings.setValue(probe_key, "ok")
    settings.sync()
    if settings.status() != QSettings.NoError or settings.value(probe_key) != "ok":
        raise RuntimeError("Per-user persistent application settings are unavailable")
    settings.remove(probe_key)
    settings.sync()

    # Resolve the backend as well as importing keyring. In a frozen Windows
    # build, require the actual Credential Manager implementation rather than
    # keyring's non-functional fallback backend.
    backend = keyring.get_keyring()
    if sys.platform == "win32":
        from keyring.backends.Windows import WinVaultKeyring

        if not isinstance(backend, WinVaultKeyring):
            raise RuntimeError(
                "Windows Credential Manager backend could not be resolved; "
                f"got {type(backend).__name__}"
            )
    elif backend is None:
        raise RuntimeError("No keyring backend could be resolved")

    # Keep these names live so PyInstaller and static checks see the imports.
    versions = (
        numpy.__version__,
        scipy.__version__,
        matplotlib.__version__,
        QT_VERSION_STR,
    )
    if not all(versions):
        raise RuntimeError("A packaged runtime dependency has no version")
    return 0


def run() -> int:
    """Run a packaging smoke test or launch the desktop application."""
    freeze_support()
    if "--smoke-test" in sys.argv:
        try:
            return _smoke_test()
        except Exception as exc:  # pragma: no cover - exercised in frozen build
            failure_path = Path(sys.executable).with_name("smoke-test-error.txt")
            failure_path.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
            return 1

    from simulation.gui import main

    main()
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
