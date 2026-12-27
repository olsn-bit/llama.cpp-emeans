#!/usr/bin/env python3
"""Windows PE gfx1031 AMDHSA kernel spill & occupancy auditor (zero-spill gate).

Extracts embedded ROCm/HIP offload bundles from ggml-hip.dll, runs llvm-readobj
--notes on each gfx1031 hsaco, and reports unique kernels deduplicated by
mangled name.
"""
import os
import re
import struct
import subprocess
import sys
import tempfile

DEFAULT_LLVM_READOBJ = os.environ.get(
    "LLVM_READOBJ",
    r"C:\bld\strata2\.rocm-win\Lib\site-packages\_rocm_sdk_devel\lib\llvm\bin\llvm-readobj.exe",
)
BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
TARGET_RE = re.compile(
    r"em_|mul_mat_f32|gated_delta_net|flash_attn_tile|flash_attn_ext_vec|mul_mat_vec_q|mul_mat_q|cache_fill"
)
GATE_BASE_RE = re.compile(r"em_|gated_delta_net|cache_fill")
F16_Q8_TYPE_RE = re.compile(r"ggml_type(?:1|8)E")


def is_gate_kernel(name: str) -> bool:
    """Roland/E-Means + active RDNA2 gate: em_*, gated_delta_net, cache_fill, flash_attn_tile f16/q8_0."""
    if GATE_BASE_RE.search(name):
        return True
    return "flash_attn_tile" in name and bool(F16_Q8_TYPE_RE.search(name))


def _parse_notes(text: str):
    """Parse llvm-readobj --notes output into one dict per kernel note."""
    kernels = []
    cur = None

    def flush():
        nonlocal cur
        if cur and cur.get("name"):
            kernels.append(cur)
        cur = None

    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("- ."):
            flush()
            cur = {"name": "", "vgpr": 0, "sgpr": 0, "lds": 0, "scratch": 0}
            continue
        if cur is None:
            continue
        if line.startswith(".name:"):
            cur["name"] = line.split(":", 1)[1].strip()
        elif line.startswith(".vgpr_count:"):
            cur["vgpr"] = int(line.split(":", 1)[1].strip())
        elif line.startswith(".sgpr_count:"):
            cur["sgpr"] = int(line.split(":", 1)[1].strip())
        elif line.startswith(".group_segment_fixed_size:"):
            cur["lds"] = int(line.split(":", 1)[1].strip())
        elif line.startswith(".private_segment_fixed_size:"):
            cur["scratch"] = int(line.split(":", 1)[1].strip())
    flush()
    return kernels


def audit_dll(dll_path: str, arch: str = "gfx1031", filter_re: str = TARGET_RE.pattern,
              llvm_readobj: str = DEFAULT_LLVM_READOBJ):
    with open(dll_path, "rb") as f:
        data = f.read()
    pos = 0
    n = len(data)
    kernels = []

    with tempfile.TemporaryDirectory() as td:
        idx = 0
        while pos < n:
            hit = data.find(BUNDLE_MAGIC, pos)
            if hit == -1:
                break
            off = hit + len(BUNDLE_MAGIC)
            if off + 8 > n:
                break
            num_entries = struct.unpack_from("<Q", data, off)[0]
            off += 8
            max_end = off
            for _ in range(num_entries):
                if off + 24 > n:
                    break
                e_off, e_size, t_len = struct.unpack_from("<QQQ", data, off)
                off += 24
                if off + t_len > n:
                    break
                triple = data[off : off + t_len].decode("utf-8", errors="replace")
                off += t_len
                end = hit + e_off + e_size
                if end > max_end:
                    max_end = end
                if arch in triple and e_size > 0 and end <= n:
                    p = os.path.join(td, f"b_{idx}.hsaco")
                    with open(p, "wb") as out:
                        out.write(data[hit + e_off : end])
                    idx += 1
                    res = subprocess.run([llvm_readobj, "--notes", p], capture_output=True, text=True)
                    kernels.extend(_parse_notes(res.stdout))
            pos = max(hit + len(BUNDLE_MAGIC), max_end)

    # Deduplicate by mangled name, keeping the worst-case resource footprint.
    unique = {}
    for k in kernels:
        name = k["name"]
        prev = unique.get(name)
        if prev is None:
            unique[name] = dict(k)
        else:
            prev["vgpr"] = max(prev["vgpr"], k["vgpr"])
            prev["sgpr"] = max(prev["sgpr"], k["sgpr"])
            prev["lds"] = max(prev["lds"], k["lds"])
            prev["scratch"] = max(prev["scratch"], k["scratch"])

    pat = re.compile(filter_re)
    matched = [k for k in unique.values() if pat.search(k["name"])]
    spilled = [k for k in matched if k["scratch"] > 0]
    gate_matched = [k for k in matched if is_gate_kernel(k["name"])]
    gate_spilled = [k for k in gate_matched if k["scratch"] > 0]
    print(f"Total gfx1031 kernels: {len(unique)} | Audited target kernels: {len(matched)} | Spilled (scratch>0): {len(spilled)}")
    print(
        f"Roland/E-Means + Active RDNA2 Gate (em_*, gated_delta_net, cache_fill, flash_attn_tile f16/q8_0): "
        f"{len(gate_spilled)}/{len(gate_matched)} spilled"
    )
    print(
        f"All Target Kernels (incl. upstream bf16/f8_e4m3/q4_0/mmq): "
        f"{len(spilled)}/{len(matched)} spilled"
    )
    for k in sorted(spilled, key=lambda x: (-x["scratch"], x["name"])):
        tag = "GATE" if is_gate_kernel(k["name"]) else "OTHER"
        print(f"  [{tag} SPILL {k['scratch']:5d}B | VGPR={k['vgpr']:3d} | LDS={k['lds']:5d}] {k['name'][:110]}")
    if not gate_spilled:
        print("ZERO_SPILL_GATE_PASS")


if __name__ == "__main__":
    dll = sys.argv[1] if len(sys.argv) > 1 else "build/bin/ggml-hip.dll"
    audit_dll(dll)
