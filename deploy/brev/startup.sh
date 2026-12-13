#!/bin/bash
# Brev launchable startup script: install the published package, register a Jupyter kernel, and fetch the public
# repository so the notebooks and example inputs are on disk. Public resources only: no deploy key, no container
# runtime. The model bundle downloads from Hugging Face the first time it is used.
#
# Paste this into the launchable's setup script in the Brev console, or point the console at its raw URL:
#   https://raw.githubusercontent.com/RosettaCommons/RFD4-Proteina/main/deploy/brev/startup.sh
#
# Optional environment: REPO_URL (default: the public GitHub repository, over HTTPS), REPO_DIR
# (default: $HOME/RFD4-Proteina), CUDA_EXTRA (all-cuda13 or all-cuda12; default: chosen from the driver).
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/RosettaCommons/RFD4-Proteina.git}"
REPO_DIR="${REPO_DIR:-$HOME/RFD4-Proteina}"

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | UV_NO_MODIFY_PATH=1 sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# The driver's CUDA major picks the extra; the two are mutually exclusive.
if [ -z "${CUDA_EXTRA:-}" ]; then
    CUDA_MAJOR=""
    if command -v nvidia-smi >/dev/null 2>&1; then
        CUDA_MAJOR="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9][0-9]*\).*/\1/p' | head -1 || true)"
    fi
    if [ "${CUDA_MAJOR:-0}" -ge 13 ]; then CUDA_EXTRA=all-cuda13; else CUDA_EXTRA=all-cuda12; fi
fi

# Notebooks and example inputs; the tutorials look for the repository root upwards from their own folder.
[ -d "$REPO_DIR/.git" ] || git clone --depth 1 "$REPO_URL" "$REPO_DIR"

# The tutorials expect the environment at $REPO_DIR/.venv.
[ -x "$REPO_DIR/.venv/bin/python" ] || uv venv --python 3.12 "$REPO_DIR/.venv"
uv pip install --python "$REPO_DIR/.venv/bin/python" --torch-backend=auto "rfd4-proteina[$CUDA_EXTRA]" ipykernel py3Dmol "certifi>=2026.10.19"
"$REPO_DIR/.venv/bin/python" -m ipykernel install --user --name rfd4-proteina --display-name "RFD4-Proteina (.venv)"

if ! grep -q "export CLUSTER=local" "$HOME/.bashrc" 2>/dev/null; then
    echo "export CLUSTER=local" >> "$HOME/.bashrc"
fi

echo ">>> Ready. In JupyterLab open $REPO_DIR/docs/examples/ and choose the kernel \"RFD4-Proteina (.venv)\"."
