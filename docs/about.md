# What is Caldera

Caldera is a local LLM inference engine for AMD Radeon RDNA 2, RDNA 3, RDNA 3.5, and RDNA 4 GPUs on Linux (ROCm) and Windows (HIP SDK). It runs mixture-of-experts and dense `.caldera` (and `.basalt`) models on a single Radeon GPU, keeping MoE experts that do not fit in VRAM in system RAM, and optionally across multiple GPUs in peer or split mode. The server exposes OpenAI-compatible (`/v1/chat/completions`, `/v1/models`) and Anthropic-compatible (`/v1/messages`) HTTP APIs alongside a built-in web UI.

Each model is one `.caldera` (or `.basalt`) file; [models](models/index.md) lists the supported architectures and [model-file](model-file.md) documents the pack format. To start, see the [README](../README.md), [running](running.md), and [configuration](configuration/index.md).

## Origin and attribution

Caldera is ported and optimized for AMD Radeon GPUs by Yassin Soliman ([@yassinsolim](https://github.com/yassinsolim)) and [contributors](https://github.com/yassinsolim/caldera/graphs/contributors).

It is ported from [Basalt](https://github.com/jesdga95/basalt) (MIT), founded by Jesus Gulfo ([@jesdga95](https://github.com/jesdga95)), which started as a fork of [Strata](https://github.com/Niko1221/Strata) (MIT) and adapts work from other open-source projects. See the README's Credits and `THIRD_PARTY_LICENSES` for full notices.

## Where to find Caldera

- Code and releases: [github.com/yassinsolim/caldera](https://github.com/yassinsolim/caldera)
- Models: [Caldera Models on Hugging Face](https://huggingface.co/collections/yassinsolim/caldera-models-6b207be73ce4a32cf3c4767b)
- Contributing: [CONTRIBUTING.md](https://github.com/yassinsolim/caldera/blob/main/CONTRIBUTING.md)

Caldera is MIT-licensed.
