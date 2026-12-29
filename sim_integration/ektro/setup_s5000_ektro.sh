#!/usr/bin/env bash
# Isolated Python 3.10 overlay for MUSA 5.2 / mp_31. Run from a staged checkout.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
vendor="${VENDOR_VENV:-/root/.virtualenvs/sglang-default}"
venv="${VENV_DIR:-$root/.venv-s5000-ektro}"
patchfile="$root/sim_integration/patches/mjlab-v1.5.3-musa-headless.patch"
wheels=("$root"/dist/warp_lang-*musa52.mp31*.whl)
wheel="${WARP_WHEEL:-${wheels[0]}}"
vendor_site="$vendor/lib/python3.10/site-packages"
[[ -d "$vendor_site/torch_musa" && -f "$wheel" && -f "$patchfile" ]] || {
    echo "Need vendor torch_musa, mp_31 Warp wheel (WARP_WHEEL) and mjlab patch" >&2
    exit 1
}
[[ ! -e "$venv" ]] || { echo "Choose a fresh VENV_DIR ($venv exists)" >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1
uv venv --seed --python "${PYTHON310:-/usr/bin/python3.10}" "$venv"
install=(uv pip install --python "$venv/bin/python")
env -u UV_INDEX_URL -u UV_DEFAULT_INDEX -u UV_INDEX -u UV_EXTRA_INDEX_URL \
    "${install[@]}" --no-deps --default-index https://dl.mthreads.com/repo/api/pypi/pypi/simple/ \
    ektro-lang==1.0.0 mujoco-ektro==3.10.0
"${install[@]}" --no-deps "$wheel" mujoco-warp==3.10.0.3 mjlab==1.5.3 \
    rsl-rl-lib==5.4.0 tensordict==0.15.6 gymnasium-robotics==1.4.2
"${install[@]}" numpy==1.26.4 mujoco==3.10.0 viser==1.0.30 mjviser==0.0.14 \
    tyro==1.0.17 tensorboard==2.22.0 sympy==1.14.0 prettytable==3.18.0 \
    mediapy==1.2.6 onnxscript==0.5.4 'etils[epath]' pyvers==0.2.2 cloudpickle==3.1.3 GitPython==3.2.1
site="$venv/lib/python3.10/site-packages"
patch --batch -d "$site" -p2 < "$patchfile"
# Match the vendor venv's system dependencies without executing vendor .pth hooks.
printf '%s\n' "$vendor_site" /usr/local/lib/python3.10/dist-packages /usr/lib/python3/dist-packages \
    > "$site/s5000-vendor.pth"
echo "Ready: $venv/bin/python"
