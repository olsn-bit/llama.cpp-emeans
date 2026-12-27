# llama.cpp-emeans

Prebuilt and source-ready [`llama.cpp`](https://github.com/ggml-org/llama.cpp) inference engine with native **E-Means** quantization kernels for **AMD and NVIDIA** GPUs (plus CPU fallback).

- **Plug-and-play binaries:** Windows and Linux releases include GPU runtime libraries — standard GPU drivers only (no CUDA Toolkit or ROCm SDK install required).
- **Automatic VRAM scaling:** Built-in GPU expert caching lets large Mixture-of-Experts models run smoothly on 12 GB–24 GB consumer GPUs as well as full-VRAM workstations.
- **Standard OpenAI-compatible API:** Works out of the box with the built-in web UI, Open WebUI, Cline, OpenCode, `pi`, and any OpenAI-compatible client.

---

## Download Latest Release

Get the latest prebuilt archive from **[GitHub Releases (`v0.6.1-emeans`)](https://github.com/olsn-bit/llama.cpp-emeans/releases/latest)**:

| OS | GPU | Archive | Server Binary |
| --- | --- | --- | --- |
| Windows (x64) | **NVIDIA** | `llama-emeans-v0.6.1-emeans-win-cuda-12.4-x64.zip` | `.\llama-server.exe` |
| Windows (x64) | **AMD** | `llama-emeans-v0.6.1-emeans-win-rocm-x64.zip` | `.\bin\llama-server.exe` |
| Linux (x64) | **NVIDIA** | `llama-emeans-v0.6.1-emeans-ubuntu-cuda-12.8-x64.tar.gz` | `./llama-server` |
| Linux (x64) | **AMD** | `llama-emeans-v0.6.1-emeans-ubuntu-rocm-x64.tar.gz` | `./llama-server` |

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
2. Download a `.gguf` model from **Supported Models** above.
3. Launch `llama-server` *(swap binary path per the Downloads table; see each model card for tight-VRAM or vision flags)*:

```bash
# Linux (or .\llama-server.exe / .\bin\llama-server.exe on Windows)
./llama-server -m <model>.gguf -ngl 99 -c 32768 -fa on --port 8080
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
