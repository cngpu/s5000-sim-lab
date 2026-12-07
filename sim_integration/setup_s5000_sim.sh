#!/usr/bin/env bash
# Reproducible S5000 (MTT S5000 / mp_31 / MUSA 5.2.0) setup for
# warp-musa -> mujoco_warp 3.10.0.3 -> mjlab 1.5.3 + rsl-rl 5.4.0
#
# Never mutates the vendor PyTorch/MUSA virtualenv; creates an isolated overlay venv.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WARP_DIR="${WARP_DIR:-${ROOT_DIR}/warp}"
VENV_DIR="${VENV_DIR:-${ROOT_DIR}/.venv-s5000-sim}"
VENDOR_VENV="${VENDOR_VENV:-/root/.virtualenvs/sglang-default}"
MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
WP_MUSA_ARCH="${WP_MUSA_ARCH:-mp_31}"

echo "[1/4] Creating isolated Python 3.10 overlay venv at ${VENV_DIR}"
python3 -m venv "${VENV_DIR}"
SITE_PKGS="$("${VENV_DIR}/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"

# Expose vendor torch / torch_musa / torchada without mutating VENDOR_VENV
VENDOR_SITE="$("${VENDOR_VENV}/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
cat > "${SITE_PKGS}/s5000-torch-musa.pth" <<EOF
${VENDOR_SITE}
EOF

echo "[2/4] Installing Python 3.10-compatible MuJoCo / MuJoCo Warp / MjLab / RSL-RL stack"
"${VENV_DIR}/bin/pip" install --upgrade pip
"${VENV_DIR}/bin/pip" install \
  "numpy==1.26.4" \
  "mujoco==3.10.0" \
  "mujoco-warp==3.10.0.3" \
  "rsl-rl-lib==5.4.0" \
  "tensordict==0.15.6" \
  "viser==1.0.30" \
  "mjviser==0.0.14" \
  "tyro" \
  "tensorboard"
# Install mjlab without pulling NVIDIA warp-lang or mismatched torch
"${VENV_DIR}/bin/pip" install --no-deps "mjlab==1.5.3"
# Ensure upstream NVIDIA warp-lang is not shadowing warp-musa
"${VENV_DIR}/bin/pip" uninstall -y warp-lang >/dev/null 2>&1 || true

echo "[3/4] Applying MjLab 1.5.3 headless MUSA patch"
PATCH_FILE="${SCRIPT_DIR}/patches/mjlab-v1.5.3-musa-headless.patch"
if patch -d "${SITE_PKGS}" -p2 --dry-run -s < "${PATCH_FILE}"; then
  patch -d "${SITE_PKGS}" -p2 < "${PATCH_FILE}"
elif patch -d "${SITE_PKGS}" -p2 --reverse --dry-run -s < "${PATCH_FILE}"; then
  echo "MjLab MUSA patch already applied."
else
  echo "ERROR: MjLab MUSA patch failed dry-run against ${SITE_PKGS}" >&2
  exit 1
fi

echo "[4/4] Installing native warp-musa (${WP_MUSA_ARCH})"
PREBUILT_WHL="$(find "${ROOT_DIR}/dist" -maxdepth 1 -name 'warp_lang-*musa*.whl' 2>/dev/null | head -n 1 || true)"
if [[ -n "${PREBUILT_WHL}" && "${FORCE_BUILD:-0}" != "1" ]]; then
  echo "Installing prebuilt wheel: ${PREBUILT_WHL}"
  "${VENV_DIR}/bin/pip" install --no-deps --force-reinstall "${PREBUILT_WHL}"
  echo "Done! Run smoke verification (zero PYTHONPATH needed) with:"
  echo "  MUSA_VISIBLE_DEVICES=0 MUJOCO_GL=disable WARP_CACHE_PATH=/tmp/warp-cache \\"
  echo "  LD_LIBRARY_PATH=\"${MUSA_HOME}/lib:\${LD_LIBRARY_PATH:-}\" \\"
  echo "  \"${VENV_DIR}/bin/python\" \"${SCRIPT_DIR}/run_mjlab_s5000_smoke.py\" --mode all"
else
  echo "Building from source at ${WARP_DIR} (set FORCE_BUILD=0 with dist/*.whl to skip)"
  export MUSA_HOME WP_MUSA_ARCH
  export PATH="${MUSA_HOME}/bin:${PATH}"
  export LD_LIBRARY_PATH="${MUSA_HOME}/lib:${LD_LIBRARY_PATH:-}"
  (
    cd "${WARP_DIR}"
    "${VENV_DIR}/bin/python" build_lib.py --musa --no-standalone
  )
  echo "Done! Run smoke verification with:"
  echo "  MUSA_VISIBLE_DEVICES=0 MUJOCO_GL=disable WARP_CACHE_PATH=/tmp/warp-cache \\"
  echo "  LD_LIBRARY_PATH=\"${MUSA_HOME}/lib:\${LD_LIBRARY_PATH:-}\" \\"
  echo "  PYTHONPATH=\"${WARP_DIR}\" \"${VENV_DIR}/bin/python\" \"${SCRIPT_DIR}/run_mjlab_s5000_smoke.py\" --mode all"
fi
