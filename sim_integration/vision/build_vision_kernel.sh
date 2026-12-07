#!/usr/bin/env bash
# Build native MTT S5000 (mp_31) SMEM-BVH raycast shared library using mcc 5.2.0
# and perform llvm-nm ELF ABI safety audit.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${SCRIPT_DIR}/musa_bvh_raycast.mu"
OUT_SO="${1:-${SCRIPT_DIR}/libmusa_bvh_raycast_mp31.so}"
ARCH="${MUSA_VISION_ARCH:-mp_31}"
MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
MCC="${MUSA_HOME}/bin/mcc"
BUNDLER="${MUSA_HOME}/bin/clang-offload-bundler"
LLVM_NM="${MUSA_HOME}/bin/llvm-nm"

if [[ ! -x "${MCC}" ]]; then
    echo "ERROR: mcc not found at ${MCC}" >&2
    exit 1
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/musa_vision_build.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

FATBIN="${TMP_DIR}/musa_bvh_raycast.musafb"
DEV_ELF="${TMP_DIR}/musa_bvh_raycast_${ARCH}.elf"
TMP_SO="${TMP_DIR}/libmusa_bvh_raycast_${ARCH}.so"

# Step 1: Compile device code with proven mp_31 flags from Hsch22/cycles_musa.
# Note: NEVER pass global -mtgpu-maxregcnt (miscompiles on mp_31).
"${MCC}" --musa-device-only -std=c++17 \
    --offload-arch="${ARCH}" \
    -O3 \
    -mllvm -mtgpu-max-attr-reg=8 \
    -fno-signed-zeros \
    -fno-strict-aliasing \
    -mllvm -misched=mtgpu-max-ilp \
    -mllvm -simplifycfg-hoist-common=false \
    -c "${SRC}" \
    -o "${FATBIN}"

# Step 2: Unbundle device ELF and audit ABI symbols with llvm-nm -C.
if [[ -x "${BUNDLER}" && -x "${LLVM_NM}" ]]; then
    "${BUNDLER}" --unbundle -type=o \
        -targets="host-x86_64-unknown-linux,musa-mtgpu-mt-musa--${ARCH}" \
        -inputs="${FATBIN}" \
        -outputs="/dev/null,${DEV_ELF}"

    echo "=== ELF Device Symbol Audit (${ARCH}) ==="
    "${LLVM_NM}" -C "${DEV_ELF}" | grep -E " [Tt] " | grep -vE "(_trap_handler|command[0-9]|mainloop|HandlerEnd|saveContext|recover_regs|dump_temp_reg|read_temp_using_cr|write_temp|BB[0-9])" || true

    # Fail build if any non-inlined device function takes/returns bool (i1 ABI hazard on mp_31).
    BAD_BOOL="$("${LLVM_NM}" -C "${DEV_ELF}" | grep -E " [Tt] " | grep -E "\bbool\b" | grep -v "kernel<" || true)"
    if [[ -n "${BAD_BOOL}" ]]; then
        echo "ERROR: Non-inlined device symbol with bool signature detected!" >&2
        echo "${BAD_BOOL}" >&2
        exit 2
    fi
fi

# Step 3: Compile host wrapper embedding the mp_31 fatbin into a shared library.
mkdir -p "$(dirname "${OUT_SO}")"
"${MCC}" --musa-host-only -std=c++17 -shared -fPIC \
    --offload-arch="${ARCH}" \
    -O3 \
    -Xclang -fcuda-include-gpubinary -Xclang "${FATBIN}" \
    "${SRC}" \
    -o "${TMP_SO}" \
    -L"${MUSA_HOME}/lib" -Wl,-rpath,"${MUSA_HOME}/lib" -lmusart

mv -f "${TMP_SO}" "${OUT_SO}"
echo "Built native ${ARCH} vision kernel -> ${OUT_SO}"
