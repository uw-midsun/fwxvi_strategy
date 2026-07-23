[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$SourceRoot,
    [string]$OutputDirectory = "",
    [string]$PythonCommand = "",
    [switch]$SkipInstaller,
    [switch]$RequireInstaller,
    [switch]$OpenOutput
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

if ($SkipInstaller -and $RequireInstaller) {
    throw "SkipInstaller and RequireInstaller cannot be used together."
}
if (-not (Test-Path -LiteralPath (Join-Path $SourceRoot "pyproject.toml"))) {
    throw "SourceRoot is not an FWXVI Strategy repository: $SourceRoot"
}

if (-not $OutputDirectory) {
    $OutputDirectory = Join-Path $env:USERPROFILE "Downloads\FWXVI-Strategy"
}
$OutputDirectory = [System.IO.Path]::GetFullPath($OutputDirectory)

$InnoCommand = Get-Command ISCC.exe -ErrorAction SilentlyContinue
if ($InnoCommand) {
    $InnoCompiler = $InnoCommand.Source
}
else {
    $InnoCompiler = Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"
}
$InnoAvailable = Test-Path -LiteralPath $InnoCompiler
if ($RequireInstaller -and -not $InnoAvailable) {
    throw (
        "Inno Setup 6 is required for a setup EXE but was not found. " +
        "Install it on Windows, or omit --require-installer to build the runnable app."
    )
}
$EffectiveSkipInstaller = $SkipInstaller -or -not $InnoAvailable
if (-not $SkipInstaller -and -not $InnoAvailable) {
    Write-Warning (
        "Inno Setup 6 was not found. Building the directly runnable application " +
        "and portable ZIP without a setup installer."
    )
}

$StagingRoot = Join-Path $env:TEMP (
    "FWXVI-Strategy-WSL-" + [Guid]::NewGuid().ToString("N")
)
New-Item -ItemType Directory -Path $StagingRoot | Out-Null

try {
    Write-Host "Staging WSL source on the Windows filesystem: $StagingRoot"
    $Robocopy = Join-Path $env:SystemRoot "System32\robocopy.exe"
    $ExcludedDirectories = @(
        ".git",
        ".venv",
        "venv",
        ".build-venv",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        "build",
        "dist",
        "installer-output",
        "site",
        "fwxvi_telemetry_client"
    )
    $RobocopyArguments = @(
        $SourceRoot,
        $StagingRoot,
        "/E",
        "/COPY:DAT",
        "/DCOPY:DAT",
        "/R:2",
        "/W:1",
        "/XJ",
        "/NFL",
        "/NDL",
        "/NJH",
        "/NJS",
        "/NP",
        "/XD"
    ) + $ExcludedDirectories + @(
        "/XF",
        ".env",
        ".env.*",
        "settings.json",
        "credentials.json"
    )
    & $Robocopy @RobocopyArguments
    if ($LASTEXITCODE -gt 7) {
        throw "Could not stage the repository from WSL (robocopy exit code $LASTEXITCODE)."
    }

    $BuildScript = Join-Path $StagingRoot "packaging\windows\build.ps1"
    if (-not (Test-Path -LiteralPath $BuildScript)) {
        throw "The staged Windows build script is missing."
    }
    $BuildParameters = @{}
    if ($PythonCommand) {
        $BuildParameters["PythonCommand"] = $PythonCommand
    }
    # Microsoft Store Python virtualizes some Local AppData writes, which can
    # make the requested venv path differ from the path reported by Python.
    # A user-profile cache avoids that redirect and remains reusable.
    $CachedBuildEnvironment = Join-Path $env:USERPROFILE (
        ".fwxvi-strategy-build\windows-venv"
    )
    $BuildParameters["BuildEnvironment"] = $CachedBuildEnvironment
    if ($EffectiveSkipInstaller) {
        $BuildParameters["SkipInstaller"] = $true
    }

    Write-Host "Running the native Windows PyInstaller build..."
    & $BuildScript @BuildParameters

    $BuiltApplication = Join-Path $StagingRoot "dist\FWXVI Strategy"
    $BuiltExecutable = Join-Path $BuiltApplication "FWXVI Strategy.exe"
    if (-not (Test-Path -LiteralPath $BuiltExecutable)) {
        throw "The Windows build completed without producing FWXVI Strategy.exe."
    }

    New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
    $DestinationApplication = Join-Path $OutputDirectory "FWXVI Strategy"
    if (Test-Path -LiteralPath $DestinationApplication) {
        Remove-Item -LiteralPath $DestinationApplication -Recurse -Force
    }
    Copy-Item -LiteralPath $BuiltApplication -Destination $DestinationApplication -Recurse

    $StagedArtifacts = Join-Path $StagingRoot "installer-output"
    Get-ChildItem -LiteralPath $StagedArtifacts -File | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $OutputDirectory -Force
    }

    $RunnableExecutable = Join-Path $DestinationApplication "FWXVI Strategy.exe"
    Write-Host ""
    Write-Host "Windows build complete."
    Write-Host "Runnable application: $RunnableExecutable"
    Write-Host "Portable/install artifacts: $OutputDirectory"
    if (-not $EffectiveSkipInstaller) {
        $SetupExecutable = Get-ChildItem -LiteralPath $OutputDirectory -Filter "FWXVI-Strategy-Setup-*.exe" |
            Sort-Object LastWriteTime -Descending |
            Select-Object -First 1
        if ($SetupExecutable) {
            Write-Host "Setup installer: $($SetupExecutable.FullName)"
        }
    }

    if ($OpenOutput) {
        Start-Process explorer.exe -ArgumentList $OutputDirectory
    }
}
finally {
    Set-Location $env:TEMP
    if (Test-Path -LiteralPath $StagingRoot) {
        Remove-Item -LiteralPath $StagingRoot -Recurse -Force
    }
}
