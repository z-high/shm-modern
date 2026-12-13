#!/usr/bin/env bash
set -euo pipefail

# One-command fresh-system setup for shm-modern:
#   1. Create .venv (Python 3.12 via uv when available, else python3.12 / python3)
#   2. Install Python dependencies (requirements.txt + editable shm_app package)
#   3. Build NonLinLoc (Vel2Grid, Grid2Time, NLLoc) into .venv/bin (unless --no-nonlinloc)
#   4. Verify imports and bundled sh/ reference data

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${REPO_ROOT}/.venv"
INSTALL_NONLINLOC=1
PYTHON_SPEC=""

usage() {
    cat <<'EOF'
Usage: bash scripts/setup.sh [options]

Options:
  --no-nonlinloc    Skip compiling NonLinLoc (Vel2Grid, Grid2Time, NLLoc)
  --python <bin>    Specify Python executable or version (e.g. python3.12 or 3.12)
  -h, --help        Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-nonlinloc)
            INSTALL_NONLINLOC=0
            shift
            ;;
        --python)
            if [[ $# -lt 2 ]]; then
                echo "Error: --python requires an argument." >&2
                exit 1
            fi
            PYTHON_SPEC="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: Unknown option '$1'" >&2
            usage >&2
            exit 1
            ;;
    esac
done

echo "==> Setting up shm-modern in ${REPO_ROOT}"

if command -v uv >/dev/null 2>&1; then
    PY_TARGET="${PYTHON_SPEC:-3.12}"
    echo "==> Creating virtual environment with uv (Python ${PY_TARGET})..."
    uv venv --python "${PY_TARGET}" "${VENV_DIR}"
    echo "==> Installing Python dependencies with uv..."
    uv pip install --python "${VENV_DIR}/bin/python" -r "${REPO_ROOT}/requirements.txt"
    uv pip install --python "${VENV_DIR}/bin/python" --no-deps -e "${REPO_ROOT}"
else
    PY_BIN=""
    if [[ -n "${PYTHON_SPEC}" ]]; then
        PY_BIN="$(command -v "${PYTHON_SPEC}" || true)"
    elif command -v python3.12 >/dev/null 2>&1; then
        PY_BIN="$(command -v python3.12)"
    elif command -v python3 >/dev/null 2>&1; then
        PY_BIN="$(command -v python3)"
    fi

    if [[ -z "${PY_BIN}" ]]; then
        echo "Error: No suitable Python (>= 3.10) found in PATH." >&2
        exit 1
    fi

    "${PY_BIN}" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || {
        echo "Error: Python >= 3.10 is required (found $("${PY_BIN}" --version 2>&1))." >&2
        exit 1
    }

    echo "==> Creating virtual environment with ${PY_BIN}..."
    "${PY_BIN}" -m venv "${VENV_DIR}"
    "${VENV_DIR}/bin/python" -m pip install --upgrade pip
    echo "==> Installing Python dependencies with pip..."
    "${VENV_DIR}/bin/pip" install -r "${REPO_ROOT}/requirements.txt"
    "${VENV_DIR}/bin/pip" install --no-deps -e "${REPO_ROOT}"
fi

if [[ "${INSTALL_NONLINLOC}" -eq 1 ]]; then
    MISSING_TOOLS=()
    for tool in git gcc make; do
        if ! command -v "${tool}" >/dev/null 2>&1; then
            MISSING_TOOLS+=("${tool}")
        fi
    done

    if [[ "${#MISSING_TOOLS[@]}" -gt 0 ]]; then
        echo ""
        echo "WARNING: Skipping NonLinLoc build because required tools are missing: ${MISSING_TOOLS[*]}" >&2
        echo "  Debian/Ubuntu: sudo apt install git build-essential" >&2
        echo "  Fedora/RHEL:   sudo dnf install git gcc make" >&2
        echo "  Arch Linux:    sudo pacman -S git base-devel" >&2
        echo "  After installing them, run: bash scripts/install_nonlinloc.sh" >&2
    else
        echo "==> Building NonLinLoc (Vel2Grid, Grid2Time, NLLoc)..."
        bash "${REPO_ROOT}/scripts/install_nonlinloc.sh" "${VENV_DIR}/bin"
    fi
else
    echo "==> Skipping NonLinLoc build (--no-nonlinloc)"
fi

echo "==> Verifying installation..."
"${VENV_DIR}/bin/python" - <<'PY'
import os
import shutil
import shm_app

for mod in ("PyQt6", "numpy", "scipy", "obspy", "matplotlib", "pyrocko", "SKHASH"):
    __import__(mod)

print(f"SHM_DEFAULT_ROOT: {shm_app.SHM_DEFAULT_ROOT}")
statinf = os.path.join(shm_app.SHM_DEFAULT_ROOT, "inputs", "STATINF.DAT")
if not os.path.isfile(statinf):
    raise SystemExit(f"Missing bundled reference file: {statinf}")

nll_bins = [name for name in ("Vel2Grid", "Grid2Time", "NLLoc") if shutil.which(name)]
print(f"NonLinLoc binaries in PATH: {nll_bins or 'none (using TauP/Geiger fallback)'}")
PY

echo ""
echo "Setup complete!"
echo "  Launch GUI:         ${REPO_ROOT}/shm"
echo "  Launch with sample: ${REPO_ROOT}/shm --example"
echo "  Launch CLI:         ${REPO_ROOT}/shc"
