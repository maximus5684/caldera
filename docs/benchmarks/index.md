# Caldera Multi-GPU Benchmarks

All numbers below were measured on real AMD Radeon hardware with `bin/caldera-bench` (tokens/second). Columns report prompt processing at 4K and 16K (`pp4096`, `pp16384`), token generation on conversational and structured fixtures (`tg conv`, `tg struct`), and **Peak VRAM** / **Peak DRAM** where logged.

```sh
bin/caldera-bench models/Qwen4-35B-A3B-NVFP4.caldera
```

- **[Caldera vs Radiance (ROCm)](vs-radiance.md)**: head-to-head `Qwen4-35B-A3B` prefill, decode (spec ON / OFF), Peak VRAM, and Peak DRAM across RDNA 4 (`R9700`, `RX 9070 XT`) and RDNA 3 (`RX 7800 XT`).
- **[Caldera vs Strata (ROCm/HIP)](vs-strata.md)**: head-to-head `Qwen4-35B-A3B` throughput, Peak VRAM, and Peak DRAM across RDNA 4, RDNA 3, RDNA 3.5, and RDNA 2.
- **[Caldera vs llama.cpp (ROCm/HIP)](vs-llamacpp.md)**: head-to-head prefill and decode across RDNA 4, RDNA 3, RDNA 3.5, and RDNA 2.

- **[Precision and Quality](../precision/index.md)**: perplexity, KL divergence, and pack quality benchmarks.

## Qwen3.8-Flash-Next (`UD-IQ1_S`, 122B-A10B MoE)

Coherent greedy generation and `basalt-bench` throughput verified across RDNA 4 and RDNA 3 with hybrid GPU + host expert streaming:

| GPU | Arch | VRAM | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) | Peak VRAM (GiB) | Peak DRAM (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Radeon AI PRO R9700 | `gfx1201` | 32 GB | 315 | 403 | 68 | 82 | 29.83 | 20.85 |
| Radeon RX 9070 XT | `gfx1201` | 16 GB | 267 | 389 | 55 | 70 | 15.91 | 34.93 |
| Radeon RX 7900 XTX | `gfx1100` | 24 GB | 383 | 506 | 67 | 83 | 23.97 | 26.44 |
| Radeon RX 7800 XT | `gfx1101` | 16 GB | 286 | 362 | 41 | 53 | 15.23 | 33.30 |

See [docs/models/qwen38-flash-next.md](../models/qwen38-flash-next.md) and [docs/precision/qwen38-flash-next.md](../precision/qwen38-flash-next.md).

## Qwen4-35B-A3B (Memory Footprint + Throughput)

Measured with Peak VRAM and Peak DRAM instrumentation (speculative decoding ON / `--spec 0`):

| GPU | Arch | Pack | Spec | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) | Peak VRAM (GiB) | Peak DRAM (GiB) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Radeon AI PRO R9700 (32 GB) | `gfx1201` | `NVFP4` | ON | 6,478 | 7,081 | 115 (63.6%) | 320 (93.5%) | 22.86 | 7.76 |
| Radeon AI PRO R9700 (32 GB) | `gfx1201` | `NVFP4` | 0 | 6,265 | 7,016 | 90 | 91 | 22.16 | 7.50 |
| Radeon RX 9070 XT (16 GB) | `gfx1201` | `STQ-3.000bpw-16GB` | ON | 4,435 | 6,309 | 159 (66.4%) | 322 (93.7%) | 15.54 | 9.38 |
| Radeon RX 9070 XT (16 GB) | `gfx1201` | `STQ-3.000bpw-16GB` | 0 | 4,170 | 5,242 | 89 | 87 | 14.96 | 9.10 |
| Radeon RX 9060 XT (16 GB) | `gfx1200` | `STQ-3.000bpw-16GB` | ON | 2,301 | 3,236 | 60 (66.5%) | 181 (93.1%) | 15.34 | 8.64 |
| Radeon RX 9060 XT (16 GB) | `gfx1200` | `STQ-3.000bpw-16GB` | 0 | 2,241 | 3,188 | 25 | 25 | 14.81 | 8.28 |
| Radeon RX 7900 XTX (24 GB) | `gfx1100` | `NVFP4` | ON | 4,113 | 5,831 | 158 (65.6%) | 336 (93.6%) | 19.77 | 9.05 |
| Radeon RX 7900 XTX (24 GB) | `gfx1100` | `NVFP4` | 0 | 3,924 | 5,607 | 92 | 90 | 19.15 | 8.76 |
| Radeon RX 7800 XT (16 GB) | `gfx1101` | `STQ-3.000bpw-16GB` | ON | 2,734 | 3,603 | 131 (67.7%) | 254 (93.9%) | 15.51 | 8.08 |
| Radeon RX 7800 XT (16 GB) | `gfx1101` | `STQ-3.000bpw-16GB` | 0 | 2,574 | 3,448 | 80 | 79 | 14.85 | 7.77 |
| Ryzen AI 9 HX 370 / 890M | `gfx1150` | `STQ-3.000bpw-16GB` | ON | 439 | 507 | 29 (65.6%) | 57 (93.7%) | UMA | 8.19 |

## Per-GPU Model Suites

### RDNA 4 (`gfx1201`) - Radeon RX 9070 XT 16 GB (Windows 11, HIP SDK)

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 5,377 (pk 5,501) | 4,721 | - | - |
| Gemma-4-26B-A4B-it-NVFP4-F8 | 7,762 (pk 7,806) | 6,777 | 166 (pk 184.4) | - |
| Inkling-2-Mini-NVFP4-MX8 | 4,376 | 4,292 | 84 | - |
| Qwen4-35B-A3B-STQ-3.000bpw-16GB | - | 7,041 | - | 385 |
| Qwen4-35B-A3B-NVFP4 | - | 8,213 | - | 367 |

### RDNA 4 (`gfx1201`) - Radeon RX 9070 XT 16 GB (Linux, ROCm 7.2)

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 4,867 | 4,293 | 89.3 | 155.3 |
| Gemma-4-26B-A4B-it-NVFP4-F8 | 6,181 | 5,581 | 155.8 | 139.5 |
| Inkling-2-Mini-NVFP4-MX8 | 3,872 | OOM (16K KV) | 81.7 | 152.3 |
| Qwen4-35B-A3B-STQ-3.000bpw-16GB | 3,838 | 5,886 | 155.1 | 307.4 |
| Qwen4-35B-A3B-NVFP4 | 6,870 | 7,657 | 142.0 | 295.1 |
| Qwen3.8-Flash-Next-UD-IQ1_S | 267 | 389 | 55 | 70 |

### RDNA 4 (`gfx1201`) - Radeon AI PRO R9700 32 GB (Linux, ROCm 7.2)

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 4,821 | 4,256 | 89.4 | 148.8 |
| Gemma-4-26B-A4B-it-NVFP4-F8 | 6,969 | 6,155 | 142.3 | 144.2 |
| Inkling-2-Mini-NVFP4-MX8 | 4,105 | 4,114 | 90.7 | 188.9 |
| Qwen3.8-27B-QUASAR-NVFP4 | 1,139 | 1,133 | 58.6 | 173.2 |
| Qwen4-35B-A3B-STQ-3.000bpw-16GB | 1,456 | 4,266 | 127.7 | 303.8 |
| Qwen4-35B-A3B-NVFP4 | 7,189 | 7,241 | 161.3 | 318.4 |
| Qwen3.8-Flash-Next-UD-IQ1_S | 315 | 403 | 68 | 82 |

### RDNA 4 (`gfx1200`) - Radeon RX 9060 XT 16 GB (Linux, ROCm 7.x)

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 2,624 | 2,286 | 52.2 | 88.4 |
| Gemma-4-26B-A4B-it-NVFP4-F8 | 3,784 | 3,379 | 68.8 | 89.7 |
| Inkling-2-Mini-NVFP4-MX8 | 1,373 | 2,230 | 49.9 | 131.8 |
| Qwen4-35B-A3B-STQ-3.000bpw-16GB | 2,435 | 3,556 | 79.0 | 186.6 |
| Qwen4-35B-A3B-NVFP4 | 4,034 | 4,196 | 75.0 | 122.9 |

### RDNA 3 (`gfx1100`) - Radeon RX 7900 XTX 24 GB (Linux, ROCm 7.2)

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 2,698 | 2,295 | 74.5 | 68.0 |
| Gemma-4-26B-A4B-it-NVFP4-F8 | 5,538 | 4,543 | 158.6 | 138.4 |
| Inkling-2-Mini-NVFP4-MX8 | 3,993 | 4,004 | 97.7 | 222.3 |
| Qwen3.8-27B-QUASAR-NVFP4 | 1,113 | 1,137 | 55.5 | 173.1 |
| Qwen4-35B-A3B-STQ-3.000bpw-16GB | 4,069 | 5,833 | 169.6 | 347.0 |
| Qwen4-35B-A3B-NVFP4 | 4,113 | 5,831 | 158.0 | 336.0 |
| Qwen3.8-Flash-Next-UD-IQ1_S | 383 | 506 | 67 | 83 |

### RDNA 3 (`gfx1100`) - Radeon RX 7900 XT 20 GB (Linux, ROCm 7.1)

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) |
| --- | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 2,597 | 2,175 | - |
| Gemma-4-26B-A4B-it-NVFP4-F8 | 5,413 | 4,323 | 146.4 |
| Inkling-2-Mini-NVFP4-MX8 | 3,918 | 3,620 | - |
| Qwen3.8-27B-QUASAR-NVFP4 | 1,188 | - | - |
| Qwen4-35B-A3B-STQ-3.000bpw-16GB | 3,852 | 5,269 | 181 (pk 189.4) |

### RDNA 3 (`gfx1101`) - Radeon RX 7800 XT 16 GB (Linux, ROCm 7.x)

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 1,697 | 1,426 | 51.1 | 47.4 |
| Gemma-4-26B-A4B-it-NVFP4-F8 | 3,604 | 2,867 | 105.6 | 92.8 |
| Inkling-2-Mini-NVFP4-MX8 | 1,983 | 2,589 | 81.1 | 171.4 |
| Qwen4-35B-A3B-STQ-3.000bpw-16GB | 2,867 | 3,644 | 135.1 | 268.8 |
| Qwen4-35B-A3B-NVFP4 | 322 | 293 | 131.3 | 273.7 |
| Qwen3.8-Flash-Next-UD-IQ1_S | 286 | 362 | 41 | 53 |

### RDNA 3.5 (`gfx1150`) - Ryzen AI 9 HX 370 / Radeon 890M (Linux, ROCm 7.x)

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 369 | 313 | 12.2 | 11.3 |
| Qwen4-35B-A3B-STQ-3.000bpw-16GB | 439 | 507 | 29 | 57 |

### RDNA 2 (`gfx1030`) - Radeon PRO V620 32 GB (Linux, ROCm 7.0.1)

Same RDNA 2 ISA as Radeon RX 6700 XT, RX 6800, RX 6800 XT, and RX 6900 XT. Uses native `v_dot2_f32_f16` register-tiled prefill GEMMs, NVFP4 MoE, direct LDS FlashAttention, and coalesced 4-lane FP8 decode kernels.

| Model | pp4096 (tok/s) | pp16384 (tok/s) | tg conv (tok/s) | tg struct (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Gemma-4-12B-it-F8 | 944 | - | 41.8 | 53.2 |
| Gemma-4-26B-A4B-it-NVFP4-F8 | 2,029-2,146 | 1,298 | - | 84.1 |
| Inkling-2-Mini-NVFP4-MX8 | - | - | 43.4 | - |

## Quantization Quality vs Speed (Qwen4-35B-A3B, WikiText-2)

Evaluated on `wiki.test.raw` (20 chunks x 512 tokens = 10,240 tokens, 5,120 scored) on a 32 GB Radeon AI PRO R9700:

| Engine / Quant | PPL | KLD vs `Q4_K_M` | Top-1 | Footprint / Placement |
| --- | ---: | ---: | ---: | --- |
| `llama.cpp Q4_K_M` (reference) | `7.3780` | `0.0000` | `100.0%` | Spills to CPU (`91.4 s/pass`) |
| **Caldera `NVFP4`** | **`7.4048`** (`+0.45%`) | **`0.0922`** (half of `IQ3_XXS`) | **`87.78%`** | Fits 100% in VRAM (`19.6 GiB`) |
| **Caldera `STQ-3.0bpw` (16 GB)** | `7.6582` | **`0.1442`** (`-21%` vs `IQ3_XXS`) | **`85.00%`** | Fits in 16 GB (`14.1 GiB`) |
| `llama.cpp IQ3_XXS` | `7.6187` | `0.1821` | `83.31%` | `26.0 GiB` VRAM |

## Concurrent Serving Throughput (N = 1, 2, 4, 8 on 32 GB Radeon AI PRO R9700)

Aggregate output tok/s (`~600`-token prompt, `128` output tokens, `basalt serve` with HTTP/1.1 chunked SSE vs `llama-server` ROCm/HIP `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -np 8`):

| Model (`Caldera` vs `llama-server`) | N=1 | N=2 | N=4 | N=8 | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`Gemma-4-12B`** (`F8` vs `Q8_0`) | **`66.5`** vs `33.0` (`2.02x`) | **`99.7`** vs `58.8` (`1.70x`) | **`132.8`** vs `58.0` (`2.29x`) | **`155.7`** vs `147.2` (`1.06x`) | `13.1-14.1` vs `13.8-13.9 GiB` |
| **`Gemma-4-26B-A4B`** (`NVFP4-F8` vs `Q4_K_M`) | **`94.9`** vs `78.4` (`1.21x`) | **`146.2`** vs `118.6` (`1.23x`) | **`135.9`** vs `110.4` (`1.23x`) | `160.4` vs **`209.2`** (`0.77x`) | **`15.9-16.6`** vs `17.5-17.6 GiB` |
