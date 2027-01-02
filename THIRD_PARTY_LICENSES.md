# Third-Party Licenses & Provenance Policy (Roland Engine, `olsn-bit/roland-engine`, v0.6.4+)

**Hard policy:** Only **MIT** and **Apache-2.0** licensed code may be ported, vendored, or adapted into this repository. Any repository with `NOASSERTION`, `NONE`, GPL/LGPL, or unclear licensing is strictly **concept-only** (zero copied code, clean-room reimplementation only).

Roland is a derivative of `ggml-org/llama.cpp` and is distributed under the MIT License (see root `LICENSE`, which retains the upstream copyright notice `Copyright (c) 2023-2026 The ggml authors`). All upstream copyright and permission notices are preserved.

## Permitted Upstream & Third-Party Sources (MIT / Apache-2.0)

| Project / Component | License | Upstream URL / Reference | Status in Repo |
|---|---|---|---|
| `ggml-org/llama.cpp` | MIT | https://github.com/ggml-org/llama.cpp | Upstream base engine; rebased to `b7eeced21` (`#34505`, Phase 1 Step 1.1) |
| `llama.cpp` PR `#30966` (`--moe-cache-mib`) | MIT | `ggml-org/llama.cpp#30966` | Merged upstream |
| `llama.cpp` PR `#31669` (`rs_replay`) | MIT | `ggml-org/llama.cpp#31669` | Merged upstream |
| `llama.cpp` PR `#27342` (`draft-dflash`) | MIT | `ggml-org/llama.cpp#27342` | Merged upstream |
| `llama.cpp` PR `#33626` (Qwen4 support) | MIT | `ggml-org/llama.cpp#33626` | Merged upstream |
| `s1mply-parad0x1cal/llama-cpp-navi21-optimizations` | MIT | https://github.com/s1mply-parad0x1cal/llama-cpp-navi21-optimizations | Ported patches `0001, 0003, 0004, 0006, 0007, 0008, 0009, 0014` (Phase 1 Step 1.2) |
| `GianniDPC/llamacpp-rocm-smithy` | MIT | https://github.com/GianniDPC/llamacpp-rocm-smithy | Reference for `SMITHY_CONFIG` runtime override (Phase 1 Step 1.2) |
| `Matthew-Matta/hybrid-suffix-speculative-decoding` | MIT | https://github.com/Matthew-Matta/hybrid-suffix-speculative-decoding | Ported 0-VRAM C++ Blumer Suffix Automaton cascade in `common/speculative.cpp` (Phase 1 Step 1.4) |
| `freriadoc/Avalon` | MIT | https://github.com/freriadoc/Avalon | External Phase 0 benchmark baseline only (not vendored) |

## Explicitly Excluded / Concept-Only Sources (Zero Code Copied)

- `seppia` (`NOASSERTION` / `NONE`) - concept-only, zero copied code.
- `moe-autopilot` (`NOASSERTION` / `NONE`) - concept-only, zero copied code.
- `memoriaru` (`NOASSERTION` / `NONE`) - concept-only, zero copied code.
- `9070XT-EXL3` (`NOASSERTION` / `NONE`) - concept-only, zero copied code.
- `stew675/llama-cpp-rdna-boosts` - RDNA3/4 WMMA-only; not applicable to `gfx1031` (RDNA2 has no WMMA).

## License Texts

- MIT License: See root `LICENSE` in this repository (upstream `ggml-org/llama.cpp` notice plus Roland modifications).
- Apache-2.0 License: https://www.apache.org/licenses/LICENSE-2.0
