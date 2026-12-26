# Caldera

[![Hugging Face Collection](https://img.shields.io/badge/Hugging%20Face-Caldera%20Models-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000)](https://huggingface.co/collections/yassinsolim/caldera-models) [![Hugging Face Profile](https://img.shields.io/badge/Hugging%20Face-yassinsolim-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000)](https://huggingface.co/yassinsolim)

A single-binary, zero-dependency AMD ROCm/HIP inference engine and OpenAI-compatible server for large language models, built for AMD Radeon GPUs (RDNA 4, RDNA 3.5, RDNA 3, and RDNA 2) on Linux and Windows.

Forked from [Basalt](https://github.com/jesdga95/basalt), with custom HIP/WMMA kernels, RDNA 2/3/3.5/4 multi-architecture support, calibrated NVFP4 and sub-4-bit STQ packs, and an embedded web chat UI.

<p align="center">
  <img src="docs/img/frontend.gif" alt="Caldera built-in web UI" width="760">
</p>

## What Caldera Adds Over Upstream

- **Native AMD ROCm/HIP backend** across **RDNA 4** (`gfx1201`, `gfx1200`), **RDNA 3.5** (`gfx1151`, `gfx1150`), **RDNA 3** (`gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`), and **RDNA 2** (`gfx1030`, `gfx1031`, `gfx1032`) on Linux and Windows.
- **Architecture-tuned HIP kernels**: native RDNA 4 FP8/FP4 WMMA prefill, RDNA 3 adaptive `BN=256` WMMA tiling, and RDNA 2 `v_dot2_f32_f16` register-tiled GEMMs + direct LDS FlashAttention + coalesced FP8 decode.
- **Verified `Qwen3.8-Flash-Next` (`122B-A10B` MoE) on HIP**: fixed hyper-connection 8-bit fallback and agent-scope cross-CU atomics so 122B hybrid GPU+DRAM inference runs coherently across 16-32 GB Radeon cards.
- **2.6x-3.0x lower host DRAM on 16 GB cards**: `Qwen4-35B-A3B` (`STQ-3.000bpw-16GB`) fits completely in 16 GB VRAM (`15.3-15.5 GiB` VRAM, `8.1-9.4 GiB` DRAM) with no expert streaming thrash.

## Supported GPUs

| Family | Targets | Tested Hardware | Status |
| --- | --- | --- | --- |
| **RDNA 4** | `gfx1201`, `gfx1200` | Radeon AI PRO R9700 (32 GB), RX 9070 XT (16 GB), RX 9060 XT (16 GB) | Full support (Linux + Windows) |
| **RDNA 3.5** | `gfx1151`, `gfx1150` | Ryzen AI 9 HX 370 / Radeon 890M, Strix Halo | Supported (UMA iGPU) |
| **RDNA 3** | `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103` | RX 7900 XTX (24 GB), RX 7900 XT (20 GB), RX 7800 XT (16 GB); `gfx1102` (RX 7600 / 7600 XT) and `gfx1103` (Radeon 780M iGPU) share the RDNA 3 WMMA path | Full support (`gfx1102`/`gfx1103` community-tested) |
| **RDNA 2** | `gfx1030` (`gfx1031`, `gfx1032` in `hip-rdna2`) | Radeon PRO V620 (32 GB), RX 6800 / 6800 XT / 6900 XT (`gfx1030`); RX 6700 XT (`gfx1031`) and RX 6600 XT (`gfx1032`) build targets included | Supported on `gfx1030` (Gemma 4, Inkling 2) |

## Benchmarks at a Glance

Measured on real AMD Radeon GPUs with `bin/basalt-bench` (`pp4096` / `pp16384` prompt tok/s, `tg` speculative decode tok/s, Peak VRAM and Peak DRAM). Full tables: **[Multi-GPU Benchmarks](docs/benchmarks/index.md)** | **[vs Radiance](docs/benchmarks/vs-radiance.md)** | **[vs Strata](docs/benchmarks/vs-strata.md)** | **[vs llama.cpp](docs/benchmarks/vs-llamacpp.md)** | **[Precision & Quality](docs/precision/index.md)**.

| GPU | Model / Pack | pp4096 | pp16384 | tg (conv / struct) | Peak VRAM | Peak DRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Radeon AI PRO R9700 (32 GB) | `Qwen4-35B-A3B` (`NVFP4`) | **6,478** | **7,081** | **115 / 320** | 22.86 GiB | 7.76 GiB |
| Radeon RX 9070 XT (16 GB) | `Qwen4-35B-A3B` (`STQ 3-bit`) | **4,435** | **6,309** | **159 / 322** | 15.54 GiB | 9.38 GiB |
| Radeon RX 7900 XTX (24 GB) | `Qwen4-35B-A3B` (`NVFP4`) | **4,113** | **5,831** | **158 / 336** | 19.77 GiB | 9.05 GiB |
| Radeon RX 7800 XT (16 GB) | `Qwen4-35B-A3B` (`STQ 3-bit`) | **2,734** | **3,603** | **131 / 254** | 15.51 GiB | 8.08 GiB |
| Radeon RX 9060 XT (16 GB) | `Qwen4-35B-A3B` (`STQ 3-bit`) | **2,301** | **3,236** | **60 / 181** | 15.34 GiB | 8.64 GiB |
| Ryzen AI 9 HX 370 (890M) | `Qwen4-35B-A3B` (`STQ 3-bit`) | **439** | **507** | **29 / 57** | UMA | 8.19 GiB |
| Radeon AI PRO R9700 (32 GB) | `Qwen3.8-Flash-Next` (`UD-IQ1_S`) | **315** | **403** | **68 / 82** | 29.83 GiB | 20.85 GiB |
| Radeon RX 7900 XTX (24 GB) | `Qwen3.8-Flash-Next` (`UD-IQ1_S`) | **383** | **506** | **67 / 83** | 23.97 GiB | 26.44 GiB |
| Radeon RX 9070 XT (16 GB) | `Qwen3.8-Flash-Next` (`UD-IQ1_S`) | **267** | **389** | **55 / 70** | 15.91 GiB | 34.93 GiB |

On 16 GB Radeon cards (`RX 9070 XT`, `RX 7800 XT`), Caldera runs **+44% to +67% faster prefill**, **1.7x to 3.7x faster decode**, and uses **2.6x to 3.0x less Peak DRAM** than Strata `0.1.83` (`8.1-9.4 GiB` vs `23.9-24.1 GiB`). See [docs/benchmarks/vs-strata.md](docs/benchmarks/vs-strata.md) and [docs/benchmarks/vs-llamacpp.md](docs/benchmarks/vs-llamacpp.md).

### Where Caldera Fits vs Other AMD Engines

- **16 GB VRAM and lower-RAM hosts:** Caldera's main advantage today is fitting `Qwen4-35B-A3B` (`STQ-3.000bpw-16GB`) completely in 16 GB VRAM with `8.1-9.4 GiB` host DRAM, avoiding the 24+ GiB RAM expert streaming seen with larger Q4 packs, plus native multi-arch HIP/WMMA kernels (RDNA 2/3/3.5/4) and speculative decode in one zero-dependency binary.
- **Hybrid 122B (`UD-IQ1_S`) tradeoff:** The `Qwen3.8-Flash-Next` (`UD-IQ1_S`) pack is tuned to fit a 122B MoE on 16-32 GB cards without 64-128 GB of system RAM. On 24 GB+ GPUs with plenty of host RAM, larger quants (`IQ4_XS` / `Q3`) on engines such as Strata, Avalon, or Radiance can deliver higher raw prompt-processing throughput.
- **vs Radiance (`2.10.1`, Linux ROCm 7.2):** Radiance leads in raw RDNA 4 prefill (`11.2-12.1K` vs `4.4-7.1K tok/s`) and non-speculative/general decode (`144-154` / `212-224 tok/s`), while Caldera uses **4.1x-5.0x less host DRAM** (`7.8-9.4 GiB` vs `38.6-38.8 GiB`), stays within `6%` on RDNA 3 16K prefill (`3,603` vs `3,830 tok/s`), leads on structured speculative decode (`254-322 tok/s`), and supports both Linux and Windows out of the box. See [docs/benchmarks/vs-radiance.md](docs/benchmarks/vs-radiance.md).

## Quick Start

### Linux (ROCm 6.3+ / 7.x / Core SDK 10.x)

Requires CMake 3.30+, Ninja, and `hipcub`/`rocprim` headers (on Ubuntu 24.04 you can install newer CMake and Ninja without root via `pipx install cmake` and `pipx install ninja`; minimal ROCm Core SDK installs may need `hipcub` and `rocprim` installed into a prefix on `CMAKE_PREFIX_PATH`).

The fastest way to build for your local GPU (auto-detects your `gfx*` target via `rocminfo`):

```sh
git clone https://github.com/yassinsolim/caldera.git
cd caldera
./scripts/install.sh
```

Or use a CMake workflow preset (`hip-rdna4`, `hip-rdna35`, `hip-rdna3`, `hip-rdna2`, or `hip-all-rdna`):

```sh
cmake --workflow --preset hip-rdna4
```

Manual CMake build (pass `-DBASALT_HIP_ARCHES`; `-DAMDGPU_TARGETS` is also accepted as an alias):

```sh
cmake -S . -B build -G Ninja -DBASALT_BACKEND=HIP -DBASALT_MODELS=all -DBASALT_HIP_ARCHES="gfx1201;gfx1200;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1030"
cmake --build build --target basalt basalt-bench basalt-device -j
```

Run the server and open `http://127.0.0.1:8080`:

```sh
./build/bin/basalt serve models/Qwen4-35B-A3B-STQ-3.000bpw-16GB.caldera --port 8080
```

### Windows (AMD HIP SDK)

```powershell
cmake -S . -B build -G Ninja -DBASALT_BACKEND=HIP -DBASALT_MODELS=all -DBASALT_HIP_ARCHES="gfx1201;gfx1100"
cmake --build build --target basalt basalt-bench basalt-device
.\build\bin\basalt.exe serve models\Qwen4-35B-A3B-STQ-3.000bpw-16GB.caldera --port 8080
```

See [docs/building.md](docs/building.md) and [docs/running.md](docs/running.md) for full build flags, CLI options, and API usage.

## Models

Pre-packed `.caldera` and `.basalt` models are available in the **[Caldera Models Hugging Face Collection](https://huggingface.co/collections/yassinsolim/caldera-models)** (and on [@yassinsolim](https://huggingface.co/yassinsolim) / upstream `basalt-engine` packs). `.caldera` is the default extension, and existing `.basalt` files remain supported with full backwards compatibility (same `BASALTMF` container format). See [docs/model-file.md](docs/model-file.md) for how packs are built and verified.

| Model | Params (Active) | Recommended Pack | Min VRAM | Docs | Precision |
| --- | --- | --- | ---: | --- | --- |
| **Qwen4-35B-A3B** | 35B (3B MoE) | `STQ-3.000bpw-16GB` / `NVFP4` | 16 / 24 GB | [Model](docs/models/qwen4-35b-a3b.md) | [Quality](docs/precision/qwen4-35b-a3b.md) |
| **Qwen3.8-Flash-Next** | 122B (10B MoE) | `UD-IQ1_S` (hybrid GPU+DRAM) | 16 GB + 36 GB RAM | [Model](docs/models/qwen38-flash-next.md) | [Quality](docs/precision/qwen38-flash-next.md) |
| **Gemma-4-26B-A4B** | 26B (4B MoE) | `NVFP4-F8` | 16 GB | [Model](docs/models/gemma4.md) | [Quality](docs/precision/gemma4.md) |
| **Gemma-4-12B** | 12B Dense | `F8` | 16 GB | [Model](docs/models/gemma4.md) | [Quality](docs/precision/gemma4.md) |
| **Qwen3.8-27B** | 27B Dense | `QUASAR-NVFP4` | 24 GB | [Model](docs/models/qwen38-27b.md) | [Quality](docs/precision/qwen38-27b.md) |
| **Inkling-2-Mini** | MoE | `NVFP4-MX8` | 16 GB | [Model](docs/models/inkling2.md) | [Quality](docs/precision/inkling2.md) |
| **All Supported Models** | - | DeepSeek, GLM, HY4, ERNIE, Qwen 3.6 | - | [Index](docs/models/index.md) | [Index](docs/precision/index.md) |

## Video

Multimodal vision and video input is supported through the OpenAI-compatible API and built-in web UI (FFmpeg CPU frame decode on HIP). See [docs/running.md#video](docs/running.md#video).

## Documentation

- [Building Caldera](docs/building.md) | [Running & API](docs/running.md) | [Platforms](docs/platforms.md)
- [Multi-GPU Benchmarks](docs/benchmarks/index.md) | [vs Radiance](docs/benchmarks/vs-radiance.md) | [vs Strata](docs/benchmarks/vs-strata.md) | [vs llama.cpp](docs/benchmarks/vs-llamacpp.md)
- [Precision & Quality](docs/precision/index.md) | [Model Files (.caldera / .basalt)](docs/model-file.md) | [About](docs/about.md)
- [Community](docs/community.md) | [Contributing](CONTRIBUTING.md) | [Security](SECURITY.md)

## Contributing

Bug reports, GPU test reports (especially RDNA 2, RDNA 3.5, and Windows HIP), and kernel PRs are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and [GitHub Discussions](https://github.com/yassinsolim/caldera/discussions).

## Credits

Caldera builds directly on the work of the open-source local inference community:

- **[Basalt](https://github.com/jesdga95/basalt)** (MIT): upstream inference engine, `.basalt` pack format, server, and model adapters.
- **[Strata](https://github.com/Niko1221/Strata)** (MIT): the project Basalt forked.
- **[Infernix](https://github.com/Wallawalla47/Infernix)** (Apache-2.0): adapted inference kernels.
- **[ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT): quantization formats and foundational kernels.
- **[NInfer](https://github.com/Neroued/ninfer)** (Apache-2.0): adapted FP8, int8, and expert kernels.

Model checkpoints and packs belong to their respective authors under the licenses on their model cards. See [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) for full third-party notices.

## License

MIT License. See [LICENSE](LICENSE).
