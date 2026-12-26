# Contributing to Caldera

Caldera is a local LLM inference engine for AMD Radeon RDNA 2, RDNA 3, RDNA 3.5, and RDNA 4 GPUs on Linux (ROCm) and Windows (HIP SDK). Every rule below keeps its models fast and correct across those targets.

## Scope

- **HIP on AMD Radeon GPUs:** Supported targets are RDNA 4 (`gfx1200`, `gfx1201`), RDNA 3.5 (`gfx1150`, `gfx1151`), RDNA 3 (`gfx1100`, `gfx1101`, `gfx1102`), and RDNA 2 (`gfx1030`, `gfx1031`, `gfx1032`). No CPU-only main path (CPU fallback is fine where the GPU path is the default, such as MoE experts held in system RAM or `--vision cpu`).
- **Linux (ROCm 7.x+) and Windows 10/11 (AMD HIP SDK 7.x+) on x86-64 are supported.** Verify platform-neutrality on both OSes when touching host or platform code.
- **Engine code is platform-neutral.** No OS or compiler names and no raw OS calls outside the platform layer; add any missing seam there with both a Linux and a Windows body. See [platforms](docs/platforms.md).
- **Engine log lines carry their level.** Stderr output goes through `include/basalt/log.hpp` (`basalt::log::info`, `warn`, or `error`). A warning is a fallback or degraded path, an error is a failure or refusal, and everything else is info. `tools/check_stderr_logging.sh` fails if engine code writes to stderr anywhere else.
- **One fast path.** No per-user tuning flags or alternative kernels selected at run time. A change that wins replaces the old path; a change that does not win is not merged. Diagnostic flags are off by default.
- **No shims and no dead code.** A removed or renamed flag, option, field, or code path is removed cleanly with no alias or fallback. Delete unused code in its own commit.
- **Defaults are measured.** A default or automatic heuristic changes only after a measured run on the target hardware.
- **No environment-variable knobs** for engine behavior (aside from standard runtime selectors like `HIP_VISIBLE_DEVICES`). Engine settings are command-line flags or config entries.
- **Decode comes first.** A prefill gain must not regress decode speed; every prefill change reports decode numbers too.

## Code structure

- **Shared code is model-agnostic.** It sees a model only through the adapter, a model's own code stays in `src/models/<model>`, and a change for one model leaves the others' output and speed intact. See [adding a model](docs/architecture/adding-a-model.md).
- **Logic exists once.** What two models share lives in shared code parameterized by model dimensions.
- **One serving loop** runs every request of every model; a model plugs into it rather than forking it. See [persistent serving](docs/architecture/serving.md).
- **The engine does the work, the server serves.** Tokenizing and per-request work run in C++. `serve/` handles HTTP routing, streaming, and UI without model-specific logic.
- **Build structure: no slow TU.** Keep individual kernel translation units small and modular. A `.cu`/`.hip` file must not include another kernel implementation file (`tools/check_cu_includes.sh` enforces this with `tools/cu_includes.allow`).

## Adding GPUs, models, and kernels

- **Adding a GPU target (`gfx*`):**
  1. Add the target to `CMakePresets.json`, `CMakeLists.txt` (`BASALT_HIP_ARCHES`), and `scripts/install.sh` / `scripts/install.ps1` if needed.
  2. Gate ISA-specific instructions (for example WMMA on RDNA 3/3.5/4 vs `v_dot2_f32_f16` on RDNA 2) behind explicit architecture guards in the HIP kernels.
  3. Verify with `bin/caldera doctor`, kernel parity tests, and `bin/caldera-bench` on real hardware.
- **Adding a model:**
  1. Implement the model adapter under `src/models/<model>/` and register it in `cmake/models.cmake` and `src/models/registry.cpp`.
  2. Keep shared code model-agnostic and document the pack layout under `docs/model-file/` and `docs/models/`.
  3. Note on catalog packs: Caldera's official catalog only ships verified upstream `.caldera` and `.basalt` packs. Users can convert local GGUF or EXL3 checkpoints with `tools/convert/convert.py` (see [docs/model-file.md](docs/model-file.md)).
- **Adding or optimizing a kernel:**
  1. Keep kernels as `__device__` stage functions with thin `__global__` wrappers.
  2. Provide a parity test, a microbenchmark, and an ABBA `caldera-bench` run on target hardware.

## What every change must include

1. **A parity test** for every new or changed kernel: random inputs plus real model geometry, compared against (a) the current kernel it replaces and (b) a double-precision CPU reference. Report max absolute and relative error against both, and verify invariance across batch/window width and token position.
2. **A profile.** Report microbench numbers (us per call and achieved GB/s or TFLOP/s against theoretical bytes or FLOPs) and end-to-end `bin/caldera-bench` numbers (`pp4096`, `pp16384`, `tg conv`, `tg struct`, ms per decode window, and passes/s).
3. **A quality check:**
   - **Bitwise-neutral changes:** run the greedy-identity check against the baseline build with expert tiers pinned.
   - **Changed numerics:** run the [quality suite](docs/precision/quality-suite.md) against the BF16 reference in paired mode. Report mean KLD, top-1 agreement, and PPL ratio with error bars, and update the relevant `docs/precision/` page.
   - **Activation precision:** decode never runs 4-bit activations (W4A4). MoE decode experts use 8-bit (`q8_1`) or 16-bit activations.
4. **Benchmark hygiene:**
   - State the GPU model, `gfx*` target, OS, ROCm or HIP SDK version, and GPU power limit (W).
   - Run A/B comparisons in alternating ABBA order on the same machine and session with expert placement pinned identically in both builds.
   - Use cold runs of the real engine at realistic placement (no SSD-spilled headline claims).

## Commits and pull requests

- Use small, logical commits with `area: what it does` titles. Each commit must build.
- Keep comments and docs concise and stateless: explain what the code does and why. No internal hostnames, private paths, or personal serving configs.
- Ported or adapted work keeps original authors in `Co-Authored-By` lines.
- Search open PRs and issues before opening a new PR to avoid duplicate work.
- Fill `.github/PULL_REQUEST_TEMPLATE.md` in full. Write `n/a` and the reason in any section that does not apply.

## Community benchmark runs

You can contribute benchmark rows from your Radeon hardware to `docs/community/runs/` (see [community runs](docs/community.md)):

1. Stop any running Caldera server so the GPU is idle, then run:
   ```sh
   bin/caldera-bench --community --model PACK --submitter YourName
   ```
   Set `HIP_VISIBLE_DEVICES=0` for a single-card run on multi-GPU systems.
2. Review the generated JSON under `docs/community/runs/`, then validate formatting with:
   ```sh
   python3 tools/check_benchmarks.py --fix docs/community
   ```
3. Commit the new or updated JSON file and open a pull request. The `community` workflow validates the submission automatically.

## License

Caldera is MIT licensed. It is ported and optimized from [jesdga95/basalt](https://github.com/jesdga95/basalt) (MIT), which is based on [Strata](https://github.com/Niko1221/Strata) (MIT). By contributing, you agree your contribution is licensed under the same terms. See `LICENSE` and `THIRD_PARTY_LICENSES`.
