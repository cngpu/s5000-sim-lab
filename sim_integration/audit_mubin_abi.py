#!/usr/bin/env python3
"""Automated MUSA .mubin / .fatbin ELF ABI & register/spill auditor for Warp-MUSA.

Checks compiled MUSA ELF device binaries (e.g. in WARP_CACHE_PATH) for known
MUSA 5.2 / mcc 5.2.0 / mp_31 (MTT S5000) compiler and ABI hazards:

1. Non-inlined device functions taking or returning ``bool`` (``i1``) across
   call boundaries (``ret zeroext i1`` miscompilation).
2. Non-inlined device functions with large argument lists or trailing 64-bit
   pointer / ``wp::array_t`` arguments spilled past register argument slots
   (triggers MUSA error 700 / 716).
3. High kernel register pressure (``temp_reg_count >= 240``) combined with
   private memory spilling (``private_memory_size > 0``), which triggers
   ``700 ILLEGAL_ADDRESS`` on ``mp_31``.
4. Excessive private/local stack spilling or non-inlined call sites reported in
   the ELF ``MTGPU`` ``.note`` MessagePack metadata.

Uses only the Python standard library and ``llvm-nm -C`` (defaulting to
``/usr/local/musa/bin/llvm-nm``).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from typing import Any


ELF_MAGIC = b"\x7fELF"
SHT_NOTE = 7
MTGPU_NOTE_OWNER = "MTGPU"
MTGPU_NOTE_TYPE = 0x40

_BB_LABEL_RE = re.compile(r"^(?:BB\d+_\d+|\.L.*|\$L.*)$")
_TRAP_HANDLER_LABEL_RE = re.compile(
    r"^(?:_trap_handler|HandlerEnd|saveContext|recover_regs|mainloop|"
    r"do_command(?:\d+|s)?|command\d+_\w+|dump_temp_reg|read_temp_using_cr|"
    r"write_temp_(?:done|using_cr)|trap_\w+)$"
)
_KERNEL_SUFFIXES = (
    "_cuda_kernel_forward",
    "_cuda_kernel_backward",
    "_ConstCalcProg",
)


# ---------------------------------------------------------------------------
# Minimal pure-Python MessagePack decoder (for MTGPU .note metadata)
# ---------------------------------------------------------------------------

class _MsgPackReader:
    __slots__ = ("buf", "pos", "end")

    def __init__(self, buf: bytes) -> None:
        self.buf = buf
        self.pos = 0
        self.end = len(buf)

    def _read(self, n: int) -> bytes:
        nxt = self.pos + n
        if nxt > self.end:
            raise ValueError(f"Truncated msgpack stream at offset {self.pos}")
        out = self.buf[self.pos : nxt]
        self.pos = nxt
        return out

    def decode(self) -> Any:
        b = self._read(1)[0]
        if b <= 0x7F:
            return b
        if b >= 0xE0:
            return b - 0x100
        if 0x80 <= b <= 0x8F:
            return self._read_map(b & 0x0F)
        if 0x90 <= b <= 0x9F:
            return self._read_array(b & 0x0F)
        if 0xA0 <= b <= 0xBF:
            return self._read(b & 0x1F).decode("utf-8", errors="replace")
        if b == 0xC0:
            return None
        if b == 0xC2:
            return False
        if b == 0xC3:
            return True
        if b == 0xC4:
            return self._read(self._read(1)[0])
        if b == 0xC5:
            return self._read(struct.unpack(">H", self._read(2))[0])
        if b == 0xC6:
            return self._read(struct.unpack(">I", self._read(4))[0])
        if b == 0xCA:
            return struct.unpack(">f", self._read(4))[0]
        if b == 0xCB:
            return struct.unpack(">d", self._read(8))[0]
        if b == 0xCC:
            return self._read(1)[0]
        if b == 0xCD:
            return struct.unpack(">H", self._read(2))[0]
        if b == 0xCE:
            return struct.unpack(">I", self._read(4))[0]
        if b == 0xCF:
            return struct.unpack(">Q", self._read(8))[0]
        if b == 0xD0:
            return struct.unpack(">b", self._read(1))[0]
        if b == 0xD1:
            return struct.unpack(">h", self._read(2))[0]
        if b == 0xD2:
            return struct.unpack(">i", self._read(4))[0]
        if b == 0xD3:
            return struct.unpack(">q", self._read(8))[0]
        if b == 0xD9:
            return self._read(self._read(1)[0]).decode("utf-8", errors="replace")
        if b == 0xDA:
            return self._read(struct.unpack(">H", self._read(2))[0]).decode("utf-8", errors="replace")
        if b == 0xDB:
            return self._read(struct.unpack(">I", self._read(4))[0]).decode("utf-8", errors="replace")
        if b == 0xDC:
            return self._read_array(struct.unpack(">H", self._read(2))[0])
        if b == 0xDD:
            return self._read_array(struct.unpack(">I", self._read(4))[0])
        if b == 0xDE:
            return self._read_map(struct.unpack(">H", self._read(2))[0])
        if b == 0xDF:
            return self._read_map(struct.unpack(">I", self._read(4))[0])
        # Ext types
        ext_sizes = {0xD4: 1, 0xD5: 2, 0xD6: 4, 0xD7: 8, 0xD8: 16}
        if b in ext_sizes:
            _ext_type = self._read(1)
            return self._read(ext_sizes[b])
        if b == 0xC7:
            n = self._read(1)[0]
            _ext_type = self._read(1)
            return self._read(n)
        if b == 0xC8:
            n = struct.unpack(">H", self._read(2))[0]
            _ext_type = self._read(1)
            return self._read(n)
        if b == 0xC9:
            n = struct.unpack(">I", self._read(4))[0]
            _ext_type = self._read(1)
            return self._read(n)
        raise ValueError(f"Unsupported msgpack tag 0x{b:02x} at offset {self.pos - 1}")

    def _read_array(self, count: int) -> list[Any]:
        return [self.decode() for _ in range(count)]

    def _read_map(self, count: int) -> dict[Any, Any]:
        out: dict[Any, Any] = {}
        for _ in range(count):
            k = self.decode()
            v = self.decode()
            out[k] = v
        return out


def parse_mtgpu_note(elf_bytes: bytes) -> list[dict[str, Any]]:
    """Extract kernel metadata dictionaries from ELF64 MTGPU .note section."""
    if len(elf_bytes) < 64 or elf_bytes[:4] != ELF_MAGIC:
        return []
    ei_class = elf_bytes[4]
    ei_data = elf_bytes[5]
    if ei_class != 2 or ei_data != 1:  # ELF64 little-endian
        return []

    e_shoff = struct.unpack_from("<Q", elf_bytes, 40)[0]
    e_shentsize, e_shnum = struct.unpack_from("<HH", elf_bytes, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64:
        return []

    kernels: list[dict[str, Any]] = []
    for idx in range(e_shnum):
        sh_base = e_shoff + idx * e_shentsize
        if sh_base + 64 > len(elf_bytes):
            break
        sh_type = struct.unpack_from("<I", elf_bytes, sh_base + 4)[0]
        if sh_type != SHT_NOTE:
            continue
        sh_offset, sh_size = struct.unpack_from("<QQ", elf_bytes, sh_base + 24)
        sec = elf_bytes[sh_offset : sh_offset + sh_size]
        pos = 0
        while pos + 12 <= len(sec):
            namesz, descsz, ntype = struct.unpack_from("<III", sec, pos)
            pos += 12
            name_raw = sec[pos : pos + namesz]
            pos += (namesz + 3) & ~3
            desc = sec[pos : pos + descsz]
            pos += (descsz + 3) & ~3
            owner = name_raw.rstrip(b"\x00").decode("utf-8", errors="replace")
            if owner == MTGPU_NOTE_OWNER and ntype == MTGPU_NOTE_TYPE and desc:
                try:
                    meta = _MsgPackReader(desc).decode()
                    if isinstance(meta, dict) and isinstance(meta.get("mtgpu.kernels"), list):
                        kernels.extend(k for k in meta["mtgpu.kernels"] if isinstance(k, dict))
                except Exception:
                    pass
    return kernels


# ---------------------------------------------------------------------------
# C++ signature & companion .cu parsing for non-inlined device functions
# ---------------------------------------------------------------------------

def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    depth_angle = 0
    depth_paren = 0
    depth_bracket = 0
    start = 0
    for i, ch in enumerate(text):
        if ch == "<":
            depth_angle += 1
        elif ch == ">" and depth_angle > 0:
            depth_angle -= 1
        elif ch == "(":
            depth_paren += 1
        elif ch == ")" and depth_paren > 0:
            depth_paren -= 1
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]" and depth_bracket > 0:
            depth_bracket -= 1
        elif ch == sep and depth_angle == 0 and depth_paren == 0 and depth_bracket == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_demangled_sig(sym: str) -> tuple[str | None, str, list[str]]:
    """Parse demangled C++ symbol into (return_type_or_none, func_name, params)."""
    # Find outermost parameter list (...) at the end (ignoring trailing qualifiers like const)
    s = sym.strip()
    s = re.sub(r"\s+(?:const|volatile|noexcept)\s*$", "", s)
    if not s.endswith(")"):
        return None, s, []
    depth = 0
    open_idx = -1
    for i in range(len(s) - 1, -1, -1):
        ch = s[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
            if depth == 0:
                open_idx = i
                break
    if open_idx < 0:
        return None, s, []

    prefix = s[:open_idx].strip()
    param_str = s[open_idx + 1 : -1].strip()
    params = [] if (not param_str or param_str == "void") else _split_top_level(param_str)

    # Check if prefix has a return type before the function name (e.g. template functions).
    # Walk backwards over template args <...> to find the space separating return type from name.
    ret_type: str | None = None
    func_name = prefix
    depth_angle = 0
    split_pos = -1
    for i in range(len(prefix) - 1, -1, -1):
        ch = prefix[i]
        if ch == ">":
            depth_angle += 1
        elif ch == "<" and depth_angle > 0:
            depth_angle -= 1
        elif ch.isspace() and depth_angle == 0:
            # Avoid splitting inside "operator ()" or "operator <"
            before = prefix[:i].rstrip()
            if before.endswith("operator"):
                continue
            split_pos = i
            break
    if split_pos >= 0:
        ret_type = prefix[:split_pos].strip()
        func_name = prefix[split_pos + 1 :].strip()

    return ret_type, func_name, params


def _extract_cu_return_types(cu_path: Path) -> dict[str, str]:
    """Scan companion Warp .cu source for static device function return types."""
    ret_map: dict[str, str] = {}
    if not cu_path.is_file():
        return ret_map
    try:
        text = cu_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ret_map

    # Matches Warp codegen:
    # static [WP_NOINLINE|WP_FORCEINLINE] CUDA_CALLABLE[_DEVICE|_BASE] <ret_type> <name>(
    pat = re.compile(
        r"(?m)^\s*static\s+(?:(?:WP_NOINLINE|WP_FORCEINLINE|inline|__device__|__host__|CUDA_CALLABLE(?:_DEVICE|_BASE)?)\s+)+"
        r"([A-Za-z_][\w:<>,\s*&]*?)\s+([A-Za-z_]\w*)\s*\("
    )
    for m in pat.finditer(text):
        rtype = " ".join(m.group(1).split())
        fname = m.group(2)
        ret_map.setdefault(fname, rtype)
    return ret_map


def _is_bool_type(t: str | None) -> bool:
    if not t:
        return False
    cleaned = re.sub(r"\b(?:const|volatile|static|inline)\b", "", t).strip()
    return cleaned == "bool"


def _is_pointer_or_array_arg(p: str) -> bool:
    if "*" in p or "&" in p:
        return True
    if "array_t<" in p or "indexedarray_t<" in p or "fabricarray_t<" in p:
        return True
    return False


def _estimate_param_reg_slots(p: str) -> int:
    """Rough lower-bound 32-bit argument register slot count for mp_31 ABI heuristics."""
    if "array_t<" in p or "indexedarray_t<" in p:
        # wp::array_t<T> holds data ptr + grad ptr + shape + strides + ndim (>= 10 regs)
        return 10
    if "*" in p or "&" in p or "double" in p or "int64" in p or "uint64" in p or "long" in p:
        return 2
    if "mat_t<" in p:
        return 9
    if "vec_t<4" in p or "quat_t<" in p:
        return 4
    if "vec_t<3" in p:
        return 3
    if "vec_t<2" in p:
        return 2
    return 1


# ---------------------------------------------------------------------------
# Audit data structures & core logic
# ---------------------------------------------------------------------------

@dataclass
class Hazard:
    severity: str  # "CRITICAL", "WARN", "INFO"
    code: str
    binary: str
    symbol: str
    detail: str


@dataclass
class KernelStats:
    name: str
    temp_regs: int
    attr_regs: int
    shared_regs: int
    private_bytes: int
    shared_bytes: int
    call_flag: bool
    has_barrier: bool
    num_args: int


@dataclass
class DeviceFuncInfo:
    symbol: str
    name: str
    return_type: str | None
    num_params: int
    num_ptr_or_array_params: int
    est_arg_slots: int
    has_bool_return: bool
    bool_param_indices: list[int]
    trailing_ptr_indices: list[int]


@dataclass
class BinaryAudit:
    path: str
    size_bytes: int
    kernels: list[KernelStats] = field(default_factory=list)
    noninlined_funcs: list[DeviceFuncInfo] = field(default_factory=list)
    hazards: list[Hazard] = field(default_factory=list)


def _find_llvm_nm(override: str | None) -> str:
    if override:
        return override
    musa_nm = "/usr/local/musa/bin/llvm-nm"
    if os.path.isfile(musa_nm) and os.access(musa_nm, os.X_OK):
        return musa_nm
    found = shutil.which("llvm-nm")
    if found:
        return found
    raise FileNotFoundError(
        "Could not locate llvm-nm (checked /usr/local/musa/bin/llvm-nm and PATH). "
        "Pass --llvm-nm /path/to/llvm-nm."
    )


def _is_device_elf(path: Path) -> bool:
    """Return True if path is an ELF binary whose e_machine is not host x86-64/ARM64."""
    try:
        with open(path, "rb") as fh:
            hdr = fh.read(20)
        if len(hdr) < 20 or hdr[:4] != ELF_MAGIC:
            return False
        endian = "<" if hdr[5] == 1 else ">"
        e_machine = struct.unpack(endian + "H", hdr[18:20])[0]
        # Skip host x86-64 (62) and AArch64 (183) shared objects / host .o files.
        return e_machine not in (62, 183)
    except OSError:
        return False


def _discover_binaries(paths: list[str]) -> list[Path]:
    exts = {".fatbin", ".mubin", ".o", ".elf", ".so"}
    results: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            rp = p.resolve()
            if rp not in seen and _is_device_elf(rp):
                seen.add(rp)
                results.append(rp)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if not child.is_file() or child.suffix.lower() not in exts:
                    continue
                rp = child.resolve()
                if rp in seen:
                    continue
                if _is_device_elf(rp):
                    seen.add(rp)
                    results.append(rp)
    return results


def _companion_cu_path(bin_path: Path) -> Path:
    # Warp names cache binaries <stem>.mp31.fatbin alongside <stem>.cu
    name = bin_path.name
    m = re.sub(r"\.mp\d+\.(?:fatbin|mubin)$", ".cu", name)
    if m != name:
        return bin_path.with_name(m)
    return bin_path.with_suffix(".cu")


def audit_binary(
    bin_path: Path,
    llvm_nm: str,
    *,
    reg_warn: int,
    reg_crit: int,
    spill_warn: int,
    spill_crit: int,
    max_ptr_args: int,
    max_total_args: int,
) -> BinaryAudit:
    elf_bytes = bin_path.read_bytes()
    result = BinaryAudit(path=str(bin_path), size_bytes=len(elf_bytes))

    # 1. Decode MTGPU .note kernel metadata (registers, private spills, call_flag)
    kernel_names: set[str] = set()
    for km in parse_mtgpu_note(elf_bytes):
        kname = str(km.get(".name", "<unnamed>"))
        kernel_names.add(kname)
        cc_name = km.get(".const_calc_kernel")
        if cc_name:
            kernel_names.add(str(cc_name))
        if kname == "_trap_handler":
            continue

        kstats = KernelStats(
            name=kname,
            temp_regs=int(km.get(".temp_reg_count", 0) or 0),
            attr_regs=int(km.get(".attr_reg_count", 0) or 0),
            shared_regs=int(km.get(".shared_reg_count", 0) or 0),
            private_bytes=int(km.get(".private_memory_size", 0) or 0),
            shared_bytes=int(km.get(".shared_memory_size", 0) or 0),
            call_flag=bool(km.get(".call_flag", False)),
            has_barrier=bool(km.get(".has_barrier", False)),
            num_args=len(km.get(".args", [])) if isinstance(km.get(".args"), list) else 0,
        )
        result.kernels.append(kstats)

        if kstats.temp_regs >= reg_crit and kstats.private_bytes > 0:
            result.hazards.append(
                Hazard(
                    severity="CRITICAL",
                    code="HIGH_REG_WITH_SPILL",
                    binary=str(bin_path),
                    symbol=kname,
                    detail=(
                        f"temp_regs={kstats.temp_regs} (>= {reg_crit}) with "
                        f"private_spill={kstats.private_bytes} B (mp_31 Error 700 hazard)"
                    ),
                )
            )
        elif kstats.private_bytes >= spill_crit:
            result.hazards.append(
                Hazard(
                    severity="CRITICAL",
                    code="HIGH_PRIVATE_SPILL",
                    binary=str(bin_path),
                    symbol=kname,
                    detail=(
                        f"private_spill={kstats.private_bytes} B (>= {spill_crit} B), "
                        f"temp_regs={kstats.temp_regs}"
                    ),
                )
            )
        elif kstats.private_bytes >= spill_warn:
            result.hazards.append(
                Hazard(
                    severity="WARN",
                    code="PRIVATE_SPILL",
                    binary=str(bin_path),
                    symbol=kname,
                    detail=(
                        f"private_spill={kstats.private_bytes} B (>= {spill_warn} B), "
                        f"temp_regs={kstats.temp_regs}"
                    ),
                )
            )
        elif kstats.temp_regs >= reg_warn:
            result.hazards.append(
                Hazard(
                    severity="WARN",
                    code="HIGH_TEMP_REGS",
                    binary=str(bin_path),
                    symbol=kname,
                    detail=f"temp_regs={kstats.temp_regs} (>= {reg_warn}), private_spill={kstats.private_bytes} B",
                )
            )

        if kstats.call_flag:
            result.hazards.append(
                Hazard(
                    severity="WARN",
                    code="KERNEL_HAS_DEVICE_CALL",
                    binary=str(bin_path),
                    symbol=kname,
                    detail=f"kernel issues non-inlined device call (.call_flag=true), temp_regs={kstats.temp_regs}",
                )
            )

    # 2. Run llvm-nm -C --defined-only to inspect non-inlined device functions
    proc = subprocess.run(
        [llvm_nm, "-C", "--defined-only", str(bin_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        result.hazards.append(
            Hazard(
                severity="WARN",
                code="LLVM_NM_ERROR",
                binary=str(bin_path),
                symbol="",
                detail=proc.stderr.strip() or f"llvm-nm exited with {proc.returncode}",
            )
        )
        return result

    cu_returns = _extract_cu_return_types(_companion_cu_path(bin_path))

    for line in proc.stdout.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        _addr, sym_type, sym_name = parts
        if sym_type not in {"t", "T", "w", "W"}:
            continue
        if _BB_LABEL_RE.match(sym_name) or _TRAP_HANDLER_LABEL_RE.match(sym_name):
            continue
        if sym_name in kernel_names or sym_name.endswith(_KERNEL_SUFFIXES):
            continue

        ret_type, func_name, params = _parse_demangled_sig(sym_name)
        bare_name = func_name.split("::")[-1].split("<")[0]
        if ret_type is None and bare_name in cu_returns:
            ret_type = cu_returns[bare_name]

        bool_ret = _is_bool_type(ret_type)
        bool_args = [i for i, p in enumerate(params) if _is_bool_type(p)]
        ptr_indices = [i for i, p in enumerate(params) if _is_pointer_or_array_arg(p)]
        est_slots = 0
        trailing_ptr_indices: list[int] = []
        for i, p in enumerate(params):
            if _is_pointer_or_array_arg(p) and est_slots >= 8:
                trailing_ptr_indices.append(i)
            est_slots += _estimate_param_reg_slots(p)

        info = DeviceFuncInfo(
            symbol=sym_name,
            name=func_name,
            return_type=ret_type,
            num_params=len(params),
            num_ptr_or_array_params=len(ptr_indices),
            est_arg_slots=est_slots,
            has_bool_return=bool_ret,
            bool_param_indices=bool_args,
            trailing_ptr_indices=trailing_ptr_indices,
        )
        result.noninlined_funcs.append(info)

        if bool_ret:
            result.hazards.append(
                Hazard(
                    severity="CRITICAL",
                    code="NONINLINED_BOOL_RETURN",
                    binary=str(bin_path),
                    symbol=sym_name,
                    detail=f"non-inlined device function returns '{ret_type}' (mp_31 i1 ABI bug)",
                )
            )
        if bool_args:
            result.hazards.append(
                Hazard(
                    severity="CRITICAL",
                    code="NONINLINED_BOOL_ARG",
                    binary=str(bin_path),
                    symbol=sym_name,
                    detail=f"non-inlined device function takes bool at param indices {bool_args} (mp_31 i1 ABI bug)",
                )
            )
        if (
            trailing_ptr_indices
            or len(ptr_indices) >= max_ptr_args
            or len(params) >= max_total_args
        ):
            result.hazards.append(
                Hazard(
                    severity="CRITICAL",
                    code="NONINLINED_TRAILING_PTR_OR_LARGE_ARGS",
                    binary=str(bin_path),
                    symbol=sym_name,
                    detail=(
                        f"params={len(params)}, ptr/array_params={len(ptr_indices)}, "
                        f"est_reg_slots={est_slots}, trailing_ptr_indices={trailing_ptr_indices} "
                        f"(mp_31 Error 700/716 stack-arg pointer ABI bug)"
                    ),
                )
            )
        elif not (bool_ret or bool_args):
            result.hazards.append(
                Hazard(
                    severity="INFO",
                    code="NONINLINED_DEVICE_FUNC",
                    binary=str(bin_path),
                    symbol=sym_name,
                    detail=f"non-inlined device function (params={len(params)}, est_reg_slots={est_slots})",
                )
            )

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="+",
        help="WARP_CACHE_PATH directories or individual .fatbin/.mubin/.o ELF files to audit.",
    )
    parser.add_argument("--llvm-nm", default=None, help="Path to llvm-nm binary.")
    parser.add_argument("--reg-warn", type=int, default=200, help="Warn when temp_regs >= N.")
    parser.add_argument("--reg-crit", type=int, default=240, help="Critical when temp_regs >= N with spill.")
    parser.add_argument("--spill-warn", type=int, default=256, help="Warn when private spill >= N bytes.")
    parser.add_argument("--spill-crit", type=int, default=1024, help="Critical when private spill >= N bytes.")
    parser.add_argument("--max-ptr-args", type=int, default=4, help="Flag non-inlined funcs with >= N ptr/array args.")
    parser.add_argument("--max-total-args", type=int, default=8, help="Flag non-inlined funcs with >= N total args.")
    parser.add_argument("--all-kernels", action="store_true", help="Print resource table for every audited kernel.")
    parser.add_argument("--json", dest="json_out", default=None, help="Optional JSON report output path.")
    parser.add_argument(
        "--fail-on-hazard",
        action="store_true",
        help="Exit non-zero if any CRITICAL hazard is detected.",
    )
    args = parser.parse_args(argv)

    llvm_nm = _find_llvm_nm(args.llvm_nm)
    binaries = _discover_binaries(args.paths)
    if not binaries:
        print("No ELF .fatbin/.mubin/.o binaries found in given path(s).", file=sys.stderr)
        return 2

    audits: list[BinaryAudit] = []
    for bp in binaries:
        audits.append(
            audit_binary(
                bp,
                llvm_nm,
                reg_warn=args.reg_warn,
                reg_crit=args.reg_crit,
                spill_warn=args.spill_warn,
                spill_crit=args.spill_crit,
                max_ptr_args=args.max_ptr_args,
                max_total_args=args.max_total_args,
            )
        )

    total_kernels = sum(len(a.kernels) for a in audits)
    total_noninlined = sum(len(a.noninlined_funcs) for a in audits)
    all_hazards = [h for a in audits for h in a.hazards]
    crit = [h for h in all_hazards if h.severity == "CRITICAL"]
    warn = [h for h in all_hazards if h.severity == "WARN"]
    info = [h for h in all_hazards if h.severity == "INFO"]

    print(
        f"=== MUSA ELF ABI & Spill Audit ===\n"
        f"Binaries scanned : {len(audits)}\n"
        f"Kernels inspected: {total_kernels}\n"
        f"Non-inlined funcs: {total_noninlined}\n"
        f"Hazards          : {len(crit)} CRITICAL, {len(warn)} WARN, {len(info)} INFO"
    )

    if args.all_kernels:
        print("\n--- Kernel Resource Summary (sorted by private_bytes, temp_regs) ---")
        rows = []
        for a in audits:
            bname = Path(a.path).name
            for k in a.kernels:
                rows.append((k.private_bytes, k.temp_regs, k.attr_regs, k.shared_bytes, k.call_flag, k.name, bname))
        rows.sort(reverse=True)
        print(f"{'priv_B':>7} {'treg':>5} {'areg':>5} {'smem_B':>7} {'call':>5}  kernel (binary)")
        for priv, treg, areg, smem, call_f, kname, bname in rows:
            print(f"{priv:7d} {treg:5d} {areg:5d} {smem:7d} {str(call_f):>5}  {kname} ({bname})")
    else:
        # Always show top-10 heaviest kernels by spill/regs
        rows = []
        for a in audits:
            bname = Path(a.path).name
            for k in a.kernels:
                rows.append((k.private_bytes, k.temp_regs, k.attr_regs, k.shared_bytes, k.call_flag, k.name, bname))
        rows.sort(reverse=True)
        if rows:
            print("\n--- Top Kernels by Spill / Register Usage ---")
            print(f"{'priv_B':>7} {'treg':>5} {'areg':>5} {'smem_B':>7} {'call':>5}  kernel (binary)")
            for priv, treg, areg, smem, call_f, kname, bname in rows[:15]:
                print(f"{priv:7d} {treg:5d} {areg:5d} {smem:7d} {str(call_f):>5}  {kname} ({bname})")

    if crit or warn:
        print("\n--- Detected Hazards (CRITICAL / WARN) ---")
        for h in crit + warn:
            print(f"[{h.severity}] {h.code}: {Path(h.binary).name} :: {h.symbol}\n    {h.detail}")

    if args.json_out:
        payload = {
            "summary": {
                "binaries": len(audits),
                "kernels": total_kernels,
                "noninlined_funcs": total_noninlined,
                "critical": len(crit),
                "warn": len(warn),
                "info": len(info),
            },
            "audits": [asdict(a) for a in audits],
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report to {args.json_out}")

    if args.fail_on_hazard and crit:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
