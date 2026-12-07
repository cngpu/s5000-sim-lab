#!/usr/bin/env bash
# Reproducible standalone wheel builder for warp-musa on Moore Threads MTT S5000
# (mp_31 / MUSA 5.2.0 / Ubuntu 22.04 Python 3.10+).
#
# Builds a zero-compile pip-installable wheel:
#   warp_lang-<base_ver>+<local_ver>-py3-none-<manylinux>_x86_64.whl
#
# Key packaging properties:
# - Never mutates WARP_SRC (stages into a clean temporary directory).
# - Ensures warp/bin/warp.so has RUNPATH including $ORIGIN and $MUSA_HOME/lib
#   so `import warp` works without setting LD_LIBRARY_PATH.
# - Drops duplicate warp/bin/libwarp.so symlink (Linux context.py loads warp.so
#   directly), avoiding packing two copies of the 22MB shared library.
# - Packs all warp/native/** headers (including cuBQL/** and nanovdb/**) needed
#   by libmtrtc.so / mcc JIT compilation at runtime.
# - Relaxes staging Requires-Python to >=3.10 so pip on Ubuntu 22.04 Python 3.10
#   accepts the wheel cleanly while preserving warp.config.version == wp_version().

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

WARP_SRC="${WARP_SRC:-${ROOT_DIR}/warp}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/dist}"
MUSA_HOME="${MUSA_HOME:-/usr/local/musa}"
WP_MUSA_ARCH="${WP_MUSA_ARCH:-mp_31}"
ARCH_TAG="${WP_MUSA_ARCH//_/}"
MUSA_TAG="${MUSA_TAG:-musa52}"
LOCAL_VERSION="${LOCAL_VERSION:-${MUSA_TAG}.${ARCH_TAG}}"
MANYLINUX_TAG="${MANYLINUX_TAG:-manylinux_2_35}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
REBUILD_NATIVE="${REBUILD_NATIVE:-0}"
KEEP_WORK_DIR="${KEEP_WORK_DIR:-0}"

if [[ ! -d "${WARP_SRC}/warp" ]]; then
  echo "ERROR: WARP_SRC does not look like a warp repo: ${WARP_SRC}" >&2
  exit 1
fi

WORK_DIR="${WORK_DIR:-$(mktemp -d /tmp/warp-musa-wheel.XXXXXX)}"
cleanup() {
  if [[ "${KEEP_WORK_DIR}" != "1" && -n "${WORK_DIR:-}" && -d "${WORK_DIR}" ]]; then
    rm -rf "${WORK_DIR}"
  fi
}
trap cleanup EXIT

STAGE_DIR="${WORK_DIR}/src"
mkdir -p "${STAGE_DIR}" "${OUT_DIR}"

echo "[1/5] Staging warp-musa source from ${WARP_SRC} -> ${STAGE_DIR}"
tar -C "${WARP_SRC}" \
  --exclude='.git' \
  --exclude='build' \
  --exclude='dist' \
  --exclude='*.egg-info' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='*.o' \
  --exclude='*.a' \
  --exclude='*.obj' \
  --exclude='core_*.mudmp' \
  -cf - . | tar -C "${STAGE_DIR}" -xf -

WARP_SO="${STAGE_DIR}/warp/bin/warp.so"
if [[ "${REBUILD_NATIVE}" == "1" || ! -f "${WARP_SO}" ]]; then
  echo "[2/5] Building native warp-musa (${WP_MUSA_ARCH})..."
  mkdir -p "${STAGE_DIR}/warp/bin"
  (
    cd "${STAGE_DIR}"
    export MUSA_HOME WP_MUSA_ARCH
    export PATH="${MUSA_HOME}/bin:${PATH}"
    export LD_LIBRARY_PATH="${MUSA_HOME}/lib:${LD_LIBRARY_PATH:-}"
    "${PYTHON_BIN}" build_lib.py --musa --no-standalone
  )
else
  echo "[2/5] Using precompiled native library: ${WARP_SO}"
fi

if [[ ! -f "${WARP_SO}" ]]; then
  echo "ERROR: Missing compiled ${WARP_SO}" >&2
  exit 1
fi

# Remove any object/archive artifacts produced if REBUILD_NATIVE=1 ran above.
find "${STAGE_DIR}/warp/native" -type f \( -name '*.o' -o -name '*.a' -o -name '*.obj' -o -name '*.mudmp' \) -delete

# Remove libwarp.so symlink/copy to avoid bundling warp.so twice in the wheel.
# On Linux, warp/_src/context.py loads os.path.join(bin_path, "warp.so") directly.
if [[ -L "${STAGE_DIR}/warp/bin/libwarp.so" || -f "${STAGE_DIR}/warp/bin/libwarp.so" ]]; then
  rm -f "${STAGE_DIR}/warp/bin/libwarp.so"
fi

echo "[3/5] Verifying ELF RUNPATH and shared library dependencies on warp.so"
DESIRED_RPATH="\$ORIGIN:${MUSA_HOME}/lib"
CURRENT_RPATH="$(readelf -d "${WARP_SO}" | sed -n 's/.*(\(RPATH\|RUNPATH\)).*\[\(.*\)\]/\2/p' | head -n 1 || true)"
if [[ "${CURRENT_RPATH}" != *'$ORIGIN'* || "${CURRENT_RPATH}" != *"${MUSA_HOME}/lib"* ]]; then
  echo "Patching RUNPATH on warp.so: '${CURRENT_RPATH}' -> '${DESIRED_RPATH}'"
  if ! command -v patchelf >/dev/null 2>&1; then
    echo "ERROR: patchelf is required to patch RUNPATH on ${WARP_SO}" >&2
    exit 1
  fi
  patchelf --set-rpath "${DESIRED_RPATH}" "${WARP_SO}"
else
  echo "RUNPATH already verified: [${CURRENT_RPATH}]"
fi

if env -u LD_LIBRARY_PATH ldd "${WARP_SO}" | grep -q "not found"; then
  echo "ERROR: Unresolved shared library dependencies without LD_LIBRARY_PATH:" >&2
  env -u LD_LIBRARY_PATH ldd "${WARP_SO}" >&2
  exit 1
fi

echo "[4/5] Preparing staging wheel metadata and recursive warp/native/** package_data"
"${PYTHON_BIN}" - "${STAGE_DIR}" "${LOCAL_VERSION}" <<'PY'
import pathlib
import re
import sys

stage_dir = pathlib.Path(sys.argv[1])
local_version = sys.argv[2].strip()

# 1. Append PEP 440 local version identifier to VERSION.md (keep warp/config.py untouched
#    so runtime wp_version() check against warp.so continues to match base version).
version_file = stage_dir / "VERSION.md"
base_version = version_file.read_text(encoding="utf-8").strip().split("+", 1)[0]
wheel_version = f"{base_version}+{local_version}" if local_version else base_version
version_file.write_text(wheel_version + "\n", encoding="utf-8")
print(f"  Wheel version: {wheel_version} (native base version: {base_version})")

# 2. Relax requires-python in staging pyproject.toml from >=3.11 to >=3.10 for Ubuntu 22.04.
pyproject_file = stage_dir / "pyproject.toml"
pyproject_text = pyproject_file.read_text(encoding="utf-8")
new_pyproject, n = re.subn(
    r'^(requires-python\s*=\s*)"[^"]+"',
    r'\1">=3.10"',
    pyproject_text,
    count=1,
    flags=re.MULTILINE,
)
if n != 1:
    raise RuntimeError("Failed to update requires-python in staging pyproject.toml")
pyproject_file.write_text(new_pyproject, encoding="utf-8")
print("  Staging pyproject.toml requires-python set to >=3.10")

# 3. Expand setup.py package_data to recursively include ONLY runtime JIT headers/bitcode
#    under warp/native/** (excluding .o/.a/.cpp/.cu build inputs and intermediates).
warp_pkg_dir = stage_dir / "warp"
jit_exts = {".h", ".hpp", ".cuh", ".inc", ".inl", ".bc"}
native_files = sorted(
    p.relative_to(warp_pkg_dir).as_posix()
    for p in (warp_pkg_dir / "native").rglob("*")
    if p.is_file()
    and not p.name.startswith(".")
    and "__pycache__" not in p.parts
    and p.suffix.lower() in jit_exts
)
print(f"  Collected {len(native_files)} JIT header/bitcode files under warp/native/**")

setup_file = stage_dir / "setup.py"
setup_text = setup_file.read_text(encoding="utf-8")
anchor = '            "native/nanovdb/*.h",'
if anchor not in setup_text:
    raise RuntimeError("Expected native/nanovdb/*.h entry in staging setup.py")

# Also remove source-only globs (native/*.cpp, native/*.cu) so wheel stays minimal.
setup_text = re.sub(r'^\s*"native/\*\.(?:cpp|cu)",\n', "", setup_text, flags=re.MULTILINE)
extra_lines = "\n".join(f'            "{rel}",' for rel in native_files)
setup_text = setup_text.replace(anchor, extra_lines, 1)
setup_file.write_text(setup_text, encoding="utf-8")
PY

echo "[5/5] Building wheel (platform=linux-x86_64, manylinux=${MANYLINUX_TAG})"
WHEEL_TMP_DIR="${WORK_DIR}/dist"
mkdir -p "${WHEEL_TMP_DIR}"
(
  cd "${STAGE_DIR}"
  if "${PYTHON_BIN}" -c "import build" >/dev/null 2>&1; then
    "${PYTHON_BIN}" -m build --wheel --no-isolation \
      --outdir "${WHEEL_TMP_DIR}" \
      -C--build-option=-Plinux-x86_64 \
      -C--build-option=-M"${MANYLINUX_TAG}"
  else
    "${PYTHON_BIN}" setup.py bdist_wheel \
      --platform linux-x86_64 \
      --manylinux "${MANYLINUX_TAG}" \
      --dist-dir "${WHEEL_TMP_DIR}"
  fi
)

BUILT_WHL="$(find "${WHEEL_TMP_DIR}" -maxdepth 1 -name 'warp_lang-*.whl' | head -n 1)"
if [[ -z "${BUILT_WHL}" || ! -f "${BUILT_WHL}" ]]; then
  echo "ERROR: Wheel build did not produce warp_lang-*.whl" >&2
  exit 1
fi

FINAL_WHL="${OUT_DIR}/$(basename "${BUILT_WHL}")"
cp -f "${BUILT_WHL}" "${FINAL_WHL}"

echo "Verifying built wheel contents: ${FINAL_WHL}"
"${PYTHON_BIN}" - "${FINAL_WHL}" <<'PY'
import sys
import zipfile

whl_path = sys.argv[1]
with zipfile.ZipFile(whl_path) as zf:
    names = set(zf.namelist())

required = [
    "warp/__init__.py",
    "warp/bin/warp.so",
    "warp/native/builtin.h",
    "warp/native/warp.h",
    "warp/native/cuBQL/bvh.h",
    "warp/native/cuBQL/queries/triangleData/math/boxTriangleIntersections.h",
    "warp/native/nanovdb/NanoVDB.h",
]
missing = [r for r in required if r not in names]
if missing:
    raise RuntimeError(f"Wheel is missing required entries: {missing}")

if "warp/bin/libwarp.so" in names:
    raise RuntimeError("Wheel unexpectedly contains duplicate warp/bin/libwarp.so")

stray_artifacts = sorted(
    n for n in names if n.endswith((".o", ".a", ".obj", ".mudmp", ".pyc"))
)
if stray_artifacts:
    raise RuntimeError(f"Wheel contains stray build artifacts ({len(stray_artifacts)}): {stray_artifacts[:5]}")

meta_names = [n for n in names if n.endswith(".dist-info/METADATA")]
if len(meta_names) != 1:
    raise RuntimeError(f"Expected 1 METADATA file, found {meta_names}")

with zipfile.ZipFile(whl_path) as zf:
    meta = zf.read(meta_names[0]).decode("utf-8")
    for line in meta.splitlines():
        if line.startswith(("Name:", "Version:", "Requires-Python:", "Requires-Dist:")):
            if "extra ==" not in line:
                print(" ", line)

native_h = [n for n in names if n.startswith("warp/native/") and n.endswith(".h")]
print(f"  Verified {len(names)} total files, {len(native_h)} headers under warp/native/**, 1 warp.so binary")
PY

echo "=== Build Complete ==="
ls -lh "${FINAL_WHL}"
sha256sum "${FINAL_WHL}"
