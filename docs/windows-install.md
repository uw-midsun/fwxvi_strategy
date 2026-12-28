# Windows installation and distribution

FWXVI Strategy is distributed as a per-user installer and as a portable ZIP.
Both contain the 64-bit desktop application, Python runtime, Qt runtime, optimizer
libraries, ASC 2026 route files, and the sample scenarios. Teammates do not need
to install Python.

## Install a team build

1. Download the `FWXVI-Strategy-Windows-...` artifact from the repository's
   **Windows distributable** GitHub Actions run.
2. Extract the artifact and run `FWXVI-Strategy-Setup-<version>.exe`.
3. Keep the default per-user install location. Administrator access is not
   required. A Start menu shortcut is created automatically.
4. Enter the Solcast key through the application's settings. Saved keys use
   Windows Credential Manager and are not written into the installation.
5. Confirm the race date and `America/Chicago` timezone, then leave **Use live
   Solcast forecast** checked. The first run needs outbound HTTPS access to
   `api.solcast.com.au`. Later runs may reuse the short-lived per-user cache.

The installer is not currently code-signed, so Windows SmartScreen may display
an **Unknown publisher** warning. Verify that the installer came from the team
repository before choosing **Run anyway**. A project code-signing certificate
should be added before distributing the application outside the team.

The portable ZIP can be extracted anywhere and launched with
`FWXVI Strategy.exe`. Credential storage still uses the current Windows user's
Credential Manager, and vehicle parameters use that user's persistent
registry-backed application settings. Neither is stored in or shared with the
ZIP.

The three outputs shown by a complete local build are:

- `FWXVI Strategy/` is the unpacked runnable application used for smoke testing.
- `FWXVI-Strategy-Portable-<version>.zip` is the same application packaged for
  sharing.
- `FWXVI-Strategy-Setup-<version>.exe` is the optional per-user installer.

The portable ZIP is intended to be given to teammates or other approved
testers. They must extract the whole archive before launching the EXE and keep
all extracted files together. It targets 64-bit Windows, and the same
SmartScreen warning applies.

## Build on Windows

The build must run on Windows, because PyInstaller does not cross-compile Windows
executables from Linux or macOS.

Prerequisites:

- 64-bit Python 3.11 or newer (Python 3.11 is used for official builds)
- Inno Setup 6, unless only the portable ZIP is needed
- PowerShell 5.1 or newer

From the repository root, run:

```powershell
.\packaging\windows\build.ps1
```

The script creates an isolated `.build-venv`, installs the declared project and
build dependencies, creates a one-folder PyInstaller application, verifies the
frozen route loader, Central timezone data, HTTPS CA bundle, writable per-user
forecast cache, and Credential Manager backend, rejects secret-like files, and
writes artifacts to `installer-output`.

To build only the portable ZIP:

```powershell
.\packaging\windows\build.ps1 -SkipInstaller
```

## Build from WSL

PyInstaller still runs natively on Windows. The WSL wrapper invokes Windows
PowerShell and Windows Python through WSL interoperability. It stages a clean,
secret-free source copy on the Windows filesystem, builds and smoke-tests it,
then removes the temporary source tree.

Prerequisites:

- WSL interoperability enabled (`powershell.exe` must run from the WSL shell)
- 64-bit Python 3.11 or newer installed on Windows
- Inno Setup 6 on Windows only when a setup installer is required

From the repository root in WSL:

```bash
./packaging/windows/build-from-wsl.sh --open
```

By default, finished files are copied to
`C:\Users\<you>\Downloads\FWXVI-Strategy`. The directly runnable application is
`FWXVI Strategy\FWXVI Strategy.exe`. Keep the entire application folder
together because the EXE uses the adjacent bundled runtime files. The portable
ZIP is created on every successful build. If Inno Setup is available, the same
command also creates `FWXVI-Strategy-Setup-<version>.exe`.

Useful variants:

```bash
# Build the runnable app and portable ZIP without Inno Setup.
./packaging/windows/build-from-wsl.sh --skip-installer

# Fail unless a setup installer can be created.
./packaging/windows/build-from-wsl.sh --require-installer

# Choose another Windows-accessible output directory.
./packaging/windows/build-from-wsl.sh --output /mnt/c/Users/me/Desktop/FWXVI
```

The wrapper excludes `.env` files, credential exports, virtual environments,
previous build outputs, and the local telemetry checkout from its Windows
staging copy. Its Windows build environment is cached under
`%USERPROFILE%\.fwxvi-strategy-build`, so subsequent builds can reuse installed
dependencies without triggering Microsoft Store Python's Local AppData path
virtualization.

Do not add `.env`, an API key, or a local settings export to the PyInstaller data
list. The application reads secrets at runtime. Release artifacts contain no
build-machine credentials.

## Install as a Python application

Developers can also install the package and its GUI launcher into a virtual
environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
fwxvi-strategy
```

The `-e` flag makes the launcher run the code in your repository folder. Without it,
the launcher ignores your code changes and the **Test file** tab has no files to run.
