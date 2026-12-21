# Muse Glimmer 1.5 30B on a 16 GB GPU

**Which GGUF should I run on a 16 GB RTX card?** I’d start with Unsloth **UD-IQ2_XXS** when the GPU also drives the desktop. It saved 732 MiB in target weights over **UD-IQ2_XS**, enough on this machine to keep all 53 target layers and all six Meta DFlash-2 layers on the RTX 4080 SUPER at 128K. XS is worth trying if you have room. In the earlier coding study it had slightly higher aggregate decode throughput, and the accuracy ranking changed with the seed.

[Download the kit](https://github.com/evanking12/muse-glimmer-16gb/archive/refs/heads/main.zip) · [Benchmark data](data/) · [Full XS vs XXS dataset](https://huggingface.co/datasets/realmistaking/muse-glimmer-1.5-30b-ud-iq2-xs-vs-xxs-16gb) · [Methods](METHODS.md)

## Run it on Linux with NVIDIA CUDA

This builds a pinned upstream [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/e09483ccbf39153b8b8825586cb5d0bf7006d7dc) server. You need Bash, Python 3.10+, Git, curl, CMake, Ninja, a compatible C++ compiler, an NVIDIA driver and the CUDA toolkit. The build defaults to Ada SM 89. Set `CUDA_ARCH` for a different card. Allow about 13 GiB for one target and the draft, plus space for the build. The downloads are pinned by SHA-256 and subject to each model publisher's terms.

```bash
git clone https://github.com/evanking12/muse-glimmer-16gb.git
cd muse-glimmer-16gb
./build.sh
python3 muse.py fetch xxs
python3 muse.py serve xxs
```

In another terminal, send a request to the local OpenAI-compatible endpoint.

```bash
curl -sS http://127.0.0.1:18195/v1/chat/completions \
  -H 'Content-Type: application/json' -d @example.json
```

The sample asks for a coding solution using the combined instruction from the study. The server itself imposes no extra coding prompt. Set the output allowance in your client. The example uses 4,096 tokens including reasoning.

**To switch to XS**, stop the first server with Ctrl+C, then use `python3 muse.py fetch xs` and `python3 muse.py serve xs`. Use `--plain` with fetch, serve or bench to omit DFlash-2. To reduce memory pressure, try `python3 muse.py serve xxs --ctx 65536`. If your model files are already downloaded, point `MODEL_DIR` at their directory. `LLAMA_SERVER` selects an existing compatible executable.

| Setting | Both public launchers |
|---|---|
| Target | [UD-IQ2_XS](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/2dd5a0f81302c37277e463196ef0f0fe71d331ee/Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf) or [UD-IQ2_XXS](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/blob/2dd5a0f81302c37277e463196ef0f0fe71d331ee/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf) |
| Draft | [Meta DFlash-2 Q4_K](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/916bf4e6737f6e99751310a7d4c569f21da516aa/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf), stock gate 0.35, up to 15 proposals |
| Reasoning | Medium, no separate reasoning cap |
| KV cache | Global Q4_1, sliding window F16, draft F16 |
| Context | 131,072 total tokens, one slot, no context shifting |
| Batch / microbatch | 2,048 / 128, Flash Attention enabled |
| Listen address | 127.0.0.1:18195 |

Print the full flags with `python3 muse.py command xxs`. Verify that the startup log shows 53/53 target layers and, when drafting, 6/6 draft layers on GPU. The input embedding may be CPU-mapped. Check for `DFlash target features via device buffer` if you want draft features to stay on the GPU. The server disables automatic fitting to keep the settings explicit. A busy display can consume enough memory to prevent launch.

## How fast is the public build?

The following table uses synthetic prompts, cold prompt caches and exactly 256 generated tokens. Values are **prefill / decode in tokens per second**. One measurement per cell, in a single-user setup. Results depend on the input and on how often the target accepts the draft.

| Input tokens | XXS + DFlash | XXS alone | XS + DFlash¹ | XS alone |
|---:|---:|---:|---:|---:|
| 15,959 | 1,814 / 119.0 | 1,809 / 49.3 | 1,698 / 134.8 | 1,758 / 46.5 |
| 31,949 | 1,751 / 114.0 | 1,734 / 45.5 | 1,572 / 113.2 | 1,740 / 44.1 |
| 63,890 | 1,637 / 98.9 | 1,619 / 41.9 | 1,566 / 141.7 | 1,630 / 40.1 |
| 79,880 | 1,584 / 112.1 | 1,587 / 40.4 | 1,507 / 126.1 | 1,566 / 37.5 |

¹ XS kept all layers on the GPU, but the server reported a failed 260 MiB DFlash feature-buffer allocation and used host copies. XXS used the device buffer. Check the feature path in the log alongside the offload count.

**If XS falls back to host copies**, try `python3 muse.py serve xs --batch 512`. On a separate [31,949-token check](data/xs-batch512.csv), the smaller logical batch kept the 65 MiB feature buffer on GPU with the microbatch unchanged at 128. Free memory varies with desktop activity.

[Raw durations, prompt hashes, accepted guesses and token counts](data/long-prompts.csv) · [VRAM and build details](data/environment.json)

![At 79,880 input tokens, DFlash improves decoding more than total request time on both quantizations.](long-prompt.png)

For a quick check, stop the existing server first. The benchmark starts a private local server for the requested model and shuts it down when finished.

```bash
python3 muse.py bench xxs --lengths 15959
python3 muse.py bench xxs > my-xxs.csv
python3 muse.py bench xxs --plain > my-xxs-plain.csv
```

Repeat with `xs` after downloading it. The benchmark also accepts the launcher's port, context, batch and microbatch options. Only compare runs that have the same prompt hash, sampling and output length. Use the no-draft pair to see how much of your decode rate comes from speculative decoding.

## Why use smaller weights?

On this 16 GB GPU, smaller target weights leave space for the draft and growing context. A larger target without a draft is a different tradeoff. This study does not compare accuracy against the Unsloth Q4_K_XL file, evaluate SIP traces, or measure an AMD card.

### Separate quality study with custom adaptive verification

These are the earlier natural-length results. The private lab controller chose 3, 5, 8 or 16 verification rows. The public launcher above uses the stock confidence gate. To see the earlier stock controls, filter [summary.csv](data/summary.csv) to `five_way18` and select `xs-stock` or `xxs-stock`.

| 58 matched task/seed pairs | XS | XXS |
|---|---:|---:|
| Target GPU allocation | 10,412 MiB | 9,679 MiB |
| Median of session minimum free VRAM | 60 MiB | 773 MiB |
| Original grader | 42/58 | 42/58 |
| Reviewed passes | 46/58 | 45/58 |
| Reviewed accuracy with equal weight per task | 80% | 80% |
| Aggregate engine decode | 97.47 tok/s | 95.13 tok/s |
| Median completion | 47.12 s | 46.85 s |

These 58 pairs covered 40 distinct tasks. A second seed on 18 coding questions reversed the leader. Treat the equal-task tie as descriptive. The [field guide](METHODS.md) explains the grading corrections and the two timing conventions. Run `python3 verify.py` to check the CSV hashes, recompute the primary comparison and validate the long-prompt measurements without loading a model.

## Comparing another GPU

Report the exact GGUF revision, engine commit and backend, offload counts, context, KV formats, microbatch and whether the draft ran. Include the CSV with its prompt hashes. A same-input run on another backend is particularly useful. Keep model files and private server logs out of reports.
