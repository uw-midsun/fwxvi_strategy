[CmdletBinding()]
param(
    [string]$PythonCommand = "",
    [string]$BuildEnvironment = "",
    [switch]$SkipInstaller
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$RepositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $RepositoryRoot

if (-not $PythonCommand) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $PythonCommand = "py"
        $BootstrapArgs = @("-3")
    }
    elseif (Get-Command python -ErrorAction SilentlyContinue) {
        $PythonCommand = "python"
        $BootstrapArgs = @()
    }
    else {
        throw "Python 3.11 or newer was not found. Install 64-bit Python and try again."
    }
}
else {
    $BootstrapArgs = @()
}

if (-not $BuildEnvironment) {
    $BuildEnvironment = Join-Path $RepositoryRoot ".build-venv"
}
else {
    $BuildEnvironment = [System.IO.Path]::GetFullPath($BuildEnvironment)
}
$BuildPython = Join-Path $BuildEnvironment "Scripts\python.exe"
if (-not (Test-Path $BuildPython)) {
    & $PythonCommand @BootstrapArgs -m venv $BuildEnvironment
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create the isolated build environment."
    }
}

& $BuildPython -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 'Python 3.11 or newer is required')"
if ($LASTEXITCODE -ne 0) {
    throw "The selected Python is older than 3.11."
}

& $BuildPython -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) {
    throw "Could not update the Windows build tools."
}

& $BuildPython -m pip install --editable ".[build]"
if ($LASTEXITCODE -ne 0) {
    throw "Could not install the application and its build dependencies."
}

& $BuildPython -c "import keyring; from keyring.backends.Windows import WinVaultKeyring; backend = keyring.get_keyring(); raise SystemExit(0 if isinstance(backend, WinVaultKeyring) else f'Expected Windows Credential Manager, got {type(backend).__name__}')"
if ($LASTEXITCODE -ne 0) {
    throw "The Windows Credential Manager keyring backend is unavailable."
}

& $BuildPython -m PyInstaller --noconfirm --clean "packaging\windows\fwxvi-strategy.spec"
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed to build FWXVI Strategy."
}

$ApplicationDirectory = Join-Path $RepositoryRoot "dist\FWXVI Strategy"
$ApplicationExe = Join-Path $ApplicationDirectory "FWXVI Strategy.exe"
if (-not (Test-Path $ApplicationExe)) {
    throw "The expected application executable was not produced."
}

$SecretFiles = Get-ChildItem -Path $ApplicationDirectory -Recurse -Force -File |
    Where-Object {
        $_.Name -eq ".env" -or
        $_.Name -like ".env.*" -or
        $_.Name -in @("settings.json", "credentials.json")
    }
if ($SecretFiles) {
    $Names = ($SecretFiles.FullName -join ", ")
    throw "Refusing to distribute secret-bearing files: $Names"
}

$SmokeTest = Start-Process -FilePath $ApplicationExe -ArgumentList "--smoke-test" -Wait -PassThru
if ($SmokeTest.ExitCode -ne 0) {
    $SmokeError = Join-Path $ApplicationDirectory "smoke-test-error.txt"
    if (Test-Path $SmokeError) {
        $Failure = Get-Content $SmokeError -Raw
        throw "The frozen application smoke test failed: $Failure"
    }
    throw "The frozen application smoke test failed with exit code $($SmokeTest.ExitCode)."
}

$OutputDirectory = Join-Path $RepositoryRoot "installer-output"
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null

$AppVersion = & $BuildPython -c "import pathlib, tomllib; print(tomllib.loads(pathlib.Path('pyproject.toml').read_text(encoding='utf-8'))['project']['version'])"
if ($LASTEXITCODE -ne 0 -or -not $AppVersion) {
    throw "Could not read the application version from pyproject.toml."
}
$AppVersion = $AppVersion.Trim()

$PortableArchive = Join-Path $OutputDirectory "FWXVI-Strategy-Portable-$AppVersion.zip"
if (Test-Path $PortableArchive) {
    Remove-Item -Force $PortableArchive
}
Compress-Archive -Path (Join-Path $ApplicationDirectory "*") -DestinationPath $PortableArchive -CompressionLevel Optimal
Add-Type -AssemblyName System.IO.Compression.FileSystem
$Archive = [System.IO.Compression.ZipFile]::OpenRead($PortableArchive)
try {
    $PortableExecutable = $Archive.Entries |
        Where-Object { $_.FullName -eq "FWXVI Strategy.exe" } |
        Select-Object -First 1
    if (-not $PortableExecutable) {
        throw "The portable ZIP does not contain FWXVI Strategy.exe at its root."
    }
}
finally {
    $Archive.Dispose()
}

if (-not $SkipInstaller) {
    $InnoCommand = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($InnoCommand) {
        $InnoCompiler = $InnoCommand.Source
    }
    else {
        $InnoCompiler = Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"
    }

    if (-not (Test-Path $InnoCompiler)) {
        throw "Inno Setup 6 was not found. Install it or rerun with -SkipInstaller."
    }

    & $InnoCompiler "/DAppVersion=$AppVersion" "packaging\windows\installer.iss"
    if ($LASTEXITCODE -ne 0) {
        throw "Inno Setup failed to build the installer."
    }
}

Write-Host "Windows artifacts are ready in $OutputDirectory"
