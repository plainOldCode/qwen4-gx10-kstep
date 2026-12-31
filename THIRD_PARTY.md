# Source and reuse notes

These notes apply to the files published here. This project uses an external Docker image, model files and a pinned upstream recipe. Each remains subject to its own terms. Review those terms before acquiring, modifying or distributing any of them. The local build directory is excluded from version control.

## Code and tools

| Source | How it is used | License and notices |
|---|---|---|
| [myllmbox Qwen4 recipe](https://github.com/myllmbox/qwen4-35B-A3B-recipe) and [v1.4 image](https://hub.docker.com/r/myllmbox/qwen4-35b-a3b-vllm) | External GB10 runtime and one input to the local assembly step | No blanket license for redistributing the recipe and combined image was verified. No image or complete image source files are included. Use only a lawfully obtained copy. |
| [Alssndr0 Spark vLLM](https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm/tree/44dfead5961608b434cd9916aa183d81d35cdf1a) | The single Spark recipe, scheduler, custom kernels, weight layout and speculative decoding formed the starting point. This version changes the runtime, TP layout, cache behavior, proposals, verification and scheduling. | [Apache-2.0](https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm/blob/44dfead5961608b434cd9916aa183d81d35cdf1a/LICENSE) and [upstream NOTICE](licenses/Alssndr0-NOTICE). Upstream also credits its [prefill port](https://github.com/Alssndr0/qwen38-flash-coder). |
| [vLLM](https://github.com/vllm-project/vllm/blob/main/LICENSE), [Humming](https://github.com/vllm-project/humming/blob/main/LICENSE), [FlashInfer](https://github.com/flashinfer-ai/flashinfer/blob/main/LICENSE) | Local edits for TP=2, GDN, QSA, W13 synchronization and graph selection | The respective projects use Apache-2.0 at repository level. Bundled third-party files can have other terms. The vLLM package in the tested image reported `0.1.dev26393+gf247de72b`. The image config ID pins this build. |
| [sfxnz disk cache](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark/blob/main/kernels/cutedsl_disk_cache.py) | Alssndr0's cache port is assembled from the pinned input | © 2026 sfxnz. Preserve the [file-level MIT terms](licenses/sfxnz-MIT.txt). |
| [yi-sudo LangFix](https://github.com/yi-sudo/qwen4-langfix) | Adapted scoring to the target head with a language gate. The v4 tensor is acquired separately and checked. | [Apache-2.0 repository](https://github.com/yi-sudo/qwen4-langfix/blob/main/LICENSE). No tensor is published here. |
| [tool-eval-bench](https://github.com/SeraphimSerapis/tool-eval-bench/tree/5e7fb1f1e) | Original 109-scenario scoring, prompt ancestry and mock tool protocol | © 2026 SeraphimSerapis, [MIT](licenses/tool-eval-bench-MIT.txt). This release includes aggregate scores and service-side instructions. It excludes the scenario suite, raw answers, trace database and third-party decision datasets. |

## Model inputs

- [Qwen team](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) are the model lineage credited in Alssndr0's NOTICE. The [RadixArk target](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and [karwin7664 Korean and English DFlash2 B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) cards identify Apache-2.0. Revisions and checksums are in [engine.json](config/engine.json) and [weights.json](config/weights.json).
- The [weights-1 release](https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm/releases/tag/weights-1) contains modified dense, head and routed expert weights. Its authors describe these as Apache-2.0 derivatives in their [NOTICE](licenses/Alssndr0-NOTICE). The default RadixArk drafter mentioned in that notice is not required here.
- The original proposal vocabulary comes from the pinned Alssndr0 recipe. The local generator adds Hangul entries, a 257-index supplement and Latin entries. It checks the packed IDs and script mask. No model tensors or training text are included.

## Further references

Earlier comparisons used [sojufx](https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe), [DGPP](https://github.com/HawkBearPig/dgpp) and [NVIDIA FP4-Local](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local). Alssndr0 credits [MiaAI-Lab sparkDash](https://github.com/MiaAI-Lab/sparkDash) for its benchmark port. The measurement protocol in this repository is independent.

Keep the [Apache license](LICENSE), [NOTICE](NOTICE), applicable upstream attribution, per-file notices and change records when redistributing covered material. For each edited target the assembly plan records the change, preserves existing notices and writes a local companion notice. This license covers the contributors' own work and applicable Apache-licensed material only. It does not grant rights to the entire generated directory. See [Apache section 4](https://www.apache.org/licenses/LICENSE-2.0#redistribution) and [GitHub licensing guidance](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository).
