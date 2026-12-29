# Roland (`llama.cpp-emeans`)

**Roland** is a prebuilt and source-ready [`llama.cpp`](https://github.com/ggml-org/llama.cpp) inference engine fork featuring native **E-Means** quantization kernels for **AMD (HIP/ROCm) and NVIDIA (CUDA)** GPUs, plus CPU fallback. *(Repository URL remains `llama.cpp-emeans` so existing release links keep working.)*

- **Mostly plug-and-play binaries:** Windows AMD, Windows NVIDIA, and Linux NVIDIA releases bundle GPU runtime libraries (standard GPU drivers only — no SDK install). **Linux AMD requires a system ROCm 10.2 install.**
- **Automatic VRAM scaling & parallel Direct I/O:** Built-in GPU expert caching and automatic Direct I/O loading (`32 MiB` slices, `8` threads) let large Mixture-of-Experts models run cleanly at long context on 12 GB–24 GB consumer GPUs as well as full-VRAM workstations.
- **Broad consumer AMD coverage (`win-rocm`):** Built for `gfx1030`–`gfx1032`, `gfx1100`–`gfx1102`, `gfx1151`, `gfx1200`, and `gfx1201`.
- **Standard OpenAI-compatible API:** Works out of the box with the built-in web UI, Open WebUI, Cline, OpenCode, `pi`, and any OpenAI-compatible client.

---

## Headline Results (`v0.6.4-emeans`, RX 6700 XT 12 GB)

Run directly with zero manual offload flags (`NemoChonk-Nano-95B`):

| Quant | Context / Batch | Prompt (`pp`) | Decode (`tg`) | Cold Load |
| --- | --- | --- | --- | --- |
| `EM-SMP` | `128K -b 4096` | `605 t/s` | `29.1 t/s` | `30.9 s` *(down from `121.6 s` `mmap` — `3.94x`)* |
| `EM-SMP` | `256K -b 4096` | `526 t/s` | `28.6 t/s` | `30.9 s` |
| `EM-Compact` | `256K -b 4096` | `536 t/s` | `29.6 t/s` | `~28.4 s` |

- Chunked DSA indexer frees `1.86 GiB` of compute VRAM at `256K -b 4096` (`6,756` → `4,896 MiB`).
- Auto Direct I/O beats `mmap` on both prompt processing (`+16.6%`) and decode (`+1.7%`).

---

## Download Latest Release

Get the latest prebuilt archive from **[GitHub Releases (`v0.6.4-emeans`)](https://github.com/olsn-bit/llama.cpp-emeans/releases/latest)**:

| OS | GPU | Archive | Runtime | Server Binary |
| --- | --- | --- | --- | --- |
| Windows (x64) | **NVIDIA** | `llama-emeans-v0.6.4-emeans-win-cuda-12.8-x64.zip` | Self-contained | `.\llama-server.exe` |
| Windows (x64) | **AMD** | `llama-emeans-v0.6.4-emeans-win-rocm-x64.zip` | Self-contained | `.\bin\llama-server.exe` |
| Linux (x64) | **NVIDIA** | `llama-emeans-v0.6.4-emeans-ubuntu-cuda-12.8-x64.tar.zst` | Self-contained | `./llama-server` |
| Linux (x64) | **AMD** | `llama-emeans-v0.6.4-emeans-ubuntu-rocm-x64.tar.zst` | System ROCm 10.2 | `./llama-server` |

---

## Supported Models (Hugging Face)

| Model | Format | Highlights | Link |
| --- | --- | --- | --- |
| **NemoChonk-Nano-95B-A7B-Preview** | Single `.gguf` | `EM-MX8` (`44.55 GB`), `EM-SMP` (`41.33 GB`), `EM-Compact` (`37.81 GB`) | **[`olnnn/NemoChonk-Nano-95B-EMEANS`](https://huggingface.co/olnnn/NemoChonk-Nano-95B-EMEANS)** |
| **Qwen4-35B-A3B** | Single `.gguf` + Vision | `EM-Q8` → `EM-MIX` (`19.9–40.4 GiB`), optional `LAD` speculative drafter & vision | **[`olnnn/Qwen4-35B-A3B-EMEANS`](https://huggingface.co/olnnn/Qwen4-35B-A3B-EMEANS)** |
| **Inkling-2-Mini** | `.emns` + metadata stub | `EM-Q3` → `EM-Q2_XXS` (`5.89–9.20 GiB`), optional 4-bit vision | **[`olnnn/Inkling-2-Mini-EMEANS`](https://huggingface.co/olnnn/Inkling-2-Mini-EMEANS)** |

---

## Quick Start

1. Download and extract the release archive for your OS and GPU.
2. Download a `.gguf` model from **Supported Models** above *(for `Inkling-2-Mini`, see its card for `.emns` + `EMEANS_MODEL`)*.
3. Launch `llama-server` *(swap binary path per the Downloads table; auto-fits VRAM on 12 GB+ GPUs)*:

```bash
# Linux (or .\llama-server.exe / .\bin\llama-server.exe on Windows)
./llama-server -m <model>.gguf -ngl 99 -c 32768 -fa on -np 1 --port 8080
```

4. Open **`http://127.0.0.1:8080`** in your browser, or point any OpenAI-compatible client at **`http://127.0.0.1:8080/v1`**.

---

## Build from Source

```bash
git clone https://github.com/olsn-bit/llama.cpp-emeans.git
cd llama.cpp-emeans

# NVIDIA (CUDA)
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server llama-cli llama-bench -j

# AMD (ROCm / HIP)
cmake -B build -DGGML_HIP=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server llama-cli llama-bench -j
```

For general `llama.cpp` CLI flags, API endpoints, and build options, see [`docs/build.md`](docs/build.md) and [`tools/server/README.md`](tools/server/README.md).

---

## License & Credits

MIT License — built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp).
