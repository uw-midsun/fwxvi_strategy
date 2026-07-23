#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Build the Windows application from a WSL shell by using Windows build tools.

Usage:
  ./packaging/windows/build-from-wsl.sh [options]

Options:
  --output PATH       Windows or WSL path for finished artifacts.
                      Default: the Windows user's Downloads/FWXVI-Strategy.
  --python COMMAND    Windows Python command or executable path.
  --skip-installer    Build the runnable app and portable ZIP only.
  --require-installer Fail unless Inno Setup is installed and a setup EXE is built.
  --open              Open the output directory in Windows Explorer when done.
  -h, --help          Show this help.

Without either installer flag, a setup EXE is built when Inno Setup is found;
otherwise the build continues with the directly runnable app and portable ZIP.
EOF
}

fail() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

command -v wslpath >/dev/null 2>&1 || fail "wslpath was not found; run this script inside WSL."
command -v powershell.exe >/dev/null 2>&1 || fail "Windows PowerShell interoperability is unavailable in this WSL instance."

output_path=""
python_command=""
skip_installer=0
require_installer=0
open_output=0

while (($#)); do
    case "$1" in
        --output)
            (($# >= 2)) || fail "--output requires a path."
            output_path=$2
            shift 2
            ;;
        --python)
            (($# >= 2)) || fail "--python requires a Windows command or path."
            python_command=$2
            shift 2
            ;;
        --skip-installer)
            skip_installer=1
            shift
            ;;
        --require-installer)
            require_installer=1
            shift
            ;;
        --open)
            open_output=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            fail "unknown option: $1"
            ;;
    esac
done

if ((skip_installer && require_installer)); then
    fail "--skip-installer and --require-installer cannot be used together."
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repository_root=$(cd -- "$script_dir/../.." && pwd)
windows_script="$script_dir/build-from-wsl.ps1"
[[ -f "$windows_script" ]] || fail "missing Windows staging script: $windows_script"

source_windows=$(wslpath -w "$repository_root")
script_windows=$(wslpath -w "$windows_script")

arguments=(
    -NoLogo
    -NoProfile
    -NonInteractive
    -ExecutionPolicy Bypass
    -File "$script_windows"
    -SourceRoot "$source_windows"
)

if [[ -n "$output_path" ]]; then
    if [[ "$output_path" =~ ^[A-Za-z]:[\\/] || "$output_path" == \\\\* ]]; then
        output_windows=$output_path
    else
        output_windows=$(wslpath -w "$(realpath -m "$output_path")")
    fi
    arguments+=(-OutputDirectory "$output_windows")
fi
if [[ -n "$python_command" ]]; then
    arguments+=(-PythonCommand "$python_command")
fi
if ((skip_installer)); then
    arguments+=(-SkipInstaller)
fi
if ((require_installer)); then
    arguments+=(-RequireInstaller)
fi
if ((open_output)); then
    arguments+=(-OpenOutput)
fi

printf 'Starting Windows build from WSL...\n'
powershell.exe "${arguments[@]}"
