"""Cross-platform structural checks for Windows distribution files."""

from pathlib import Path
import os
import re
import stat
import tomllib


ROOT = Path(__file__).resolve().parents[1]
WINDOWS_PACKAGING = ROOT / "packaging" / "windows"


def test_project_defines_gui_entrypoint_and_build_extra():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert config["project"]["requires-python"] == ">=3.11"
    assert config["project"]["gui-scripts"]["fwxvi-strategy"] == ("simulation.gui:main")
    assert any(
        requirement.startswith("pyinstaller")
        for requirement in config["project"]["optional-dependencies"]["build"]
    )


def test_wheel_configuration_includes_asc_route_data():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = config["tool"]["setuptools"]["package-data"]

    assert "data.asc_2026" in package_data
    assert "*.gpx" in package_data["data.asc_2026"]
    for required_name in ("Seg1A.gpx", "Seg4H.gpx", "LoopA.gpx"):
        assert (ROOT / "data" / "asc_2026" / required_name).is_file()


def test_pyinstaller_manifest_is_allowlisted_and_keyring_aware():
    spec = (WINDOWS_PACKAGING / "fwxvi-strategy.spec").read_text(encoding="utf-8")

    assert 'collect_submodules("keyring.backends")' in spec
    assert 'copy_metadata("keyring")' in spec
    assert 'collect_data_files("tzdata")' in spec
    assert '"simulation.solcast"' in spec
    assert 'route_dir = ROOT / "data" / "asc_2026"' in spec
    assert 'route_dir.glob("*.gpx")' in spec
    assert 'route_dir / "README.txt"' in spec
    assert re.search(r'ROOT\s*/\s*"test"\s*/\s*"test1\.csv"', spec)
    assert re.search(r'ROOT\s*/\s*["\']\.env["\']', spec) is None
    assert re.search(r'ROOT\s*/\s*["\']credentials\.json["\']', spec) is None


def test_installer_is_per_user_and_recursively_copies_bundle():
    installer = (WINDOWS_PACKAGING / "installer.iss").read_text(encoding="utf-8")

    assert "PrivilegesRequired=lowest" in installer
    assert "{localappdata}\\Programs\\{#AppName}" in installer
    assert "recursesubdirs" in installer
    assert "createallsubdirs" in installer


def test_windows_file_versions_match_project_version():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = config["project"]["version"]
    installer = (WINDOWS_PACKAGING / "installer.iss").read_text(encoding="utf-8")
    version_info = (WINDOWS_PACKAGING / "version_info.txt").read_text(encoding="utf-8")

    assert f'#define AppVersion "{version}"' in installer
    assert f'StringStruct("FileVersion", "{version}")' in version_info
    assert f'StringStruct("ProductVersion", "{version}")' in version_info


def test_windows_build_never_packages_secret_files():
    build_script = (WINDOWS_PACKAGING / "build.ps1").read_text(encoding="utf-8")

    assert '$_.Name -eq ".env"' in build_script
    assert '$_.Name -like ".env.*"' in build_script
    assert '"settings.json", "credentials.json"' in build_script
    assert "Refusing to distribute secret-bearing files" in build_script
    assert "isinstance(backend, WinVaultKeyring)" in build_script


def test_frozen_smoke_requires_windows_credential_manager_on_windows():
    launcher = (WINDOWS_PACKAGING / "launcher.py").read_text(encoding="utf-8")

    assert 'sys.platform == "win32"' in launcher
    assert "from keyring.backends.Windows import WinVaultKeyring" in launcher
    assert "isinstance(backend, WinVaultKeyring)" in launcher
    assert 'ZoneInfo("America/Chicago")' in launcher
    assert "default_cache_dir().resolve()" in launcher
    assert "requests.certs.where()" in launcher
    assert "QSettings.NativeFormat" in launcher
    assert "Per-user persistent application settings are unavailable" in launcher


def test_source_manifest_keeps_blank_template_but_excludes_local_secrets():
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")

    assert "exclude .env\n" in manifest
    assert "exclude .env.*\n" in manifest
    assert manifest.index("include .env.example") > manifest.index("exclude .env.*")


def test_windows_builder_accepts_any_supported_python_three_launcher():
    build_script = (WINDOWS_PACKAGING / "build.ps1").read_text(encoding="utf-8")

    assert '$BootstrapArgs = @("-3")' in build_script
    assert "sys.version_info >= (3, 11)" in build_script


def test_portable_archive_is_checked_for_a_root_executable():
    build_script = (WINDOWS_PACKAGING / "build.ps1").read_text(encoding="utf-8")

    assert "[System.IO.Compression.ZipFile]::OpenRead" in build_script
    assert '$_.FullName -eq "FWXVI Strategy.exe"' in build_script
    assert "portable ZIP does not contain FWXVI Strategy.exe" in build_script


def test_wsl_builder_delegates_to_windows_and_exports_a_runnable_app():
    wrapper_path = WINDOWS_PACKAGING / "build-from-wsl.sh"
    wrapper = wrapper_path.read_text(encoding="utf-8")
    staging = (WINDOWS_PACKAGING / "build-from-wsl.ps1").read_text(encoding="utf-8")

    if os.name != "nt":
        assert wrapper_path.stat().st_mode & stat.S_IXUSR
    assert "wslpath" in wrapper
    assert "powershell.exe" in wrapper
    assert "--require-installer" in wrapper
    assert "$env:TEMP" in staging
    assert "robocopy.exe" in staging
    assert '".env.*"' in staging
    assert '"venv"' in staging
    assert '"fwxvi_telemetry_client"' in staging
    assert '"FWXVI Strategy.exe"' in staging
    assert ".fwxvi-strategy-build" in staging
    assert "Remove-Item -LiteralPath $StagingRoot" in staging


def test_windows_workflow_runs_tests_before_building_release_artifacts():
    workflow = (ROOT / ".github" / "workflows" / "windows-build.yml").read_text(
        encoding="utf-8"
    )

    test_position = workflow.index("python -m pytest -q")
    build_position = workflow.index("packaging\\windows\\build.ps1")
    assert "QT_QPA_PLATFORM: offscreen" in workflow
    assert (
        "cache-dependency-path: |\n"
        "            requirements.txt\n"
        "            pyproject.toml"
    ) in workflow
    assert test_position < build_position
