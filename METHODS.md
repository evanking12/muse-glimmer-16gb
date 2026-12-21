# What was measured

## Public launcher speed test

The December 21, 2026 run uses an unmodified build of [ggml-org/llama.cpp at e09483c](https://github.com/ggml-org/llama.cpp/tree/e09483ccbf39153b8b8825586cb5d0bf7006d7dc). See [build.sh](build.sh) and [data/environment.json](data/environment.json). All four profiles use the same GPU, one warm server at a time and one request at a time. No quality grade is taken from this timing test.

1. Fetch the target and draft with `python3 muse.py fetch xxs` or `python3 muse.py fetch xs`. Fetch verifies their size and SHA-256, including files already on disk. Download terms are determined by the upstream repositories.
2. Run `python3 muse.py bench xxs` to measure stock DFlash-2. Add `--plain` to omit it. Repeat for XS. The script launches a loopback server and sends a 512-token warmup with 32 generated tokens, then processes the specified lengths in order. Stop other local servers or change `--port` first.
3. The client asks the server to render its Medium chat template with a fixed date, then splices a deterministic sequence of synthetic timing records into the tokenized prompt. The task requests Python code for latency percentiles. The terminal record may be partial. The last instruction is the coding cue in [example.json](example.json). The synthetic input contains no user logs or SIP traces.
4. Each raw `/completion` request uses temperature zero, seed 20261210, prompt reuse disabled, 256 generated tokens and EOS ignored to keep output length fixed. A cached, truncated, wrong-length or incorrectly drafted response fails the run. Script stdout is CSV. Server logs go to stderr. Server teardown is outside request time.
5. Compare rows only at matching `prompt_tokens` and `prompt_sha256`. The hash covers compact JSON for the input token ID list. Only sizes match the community benchmark that motivated the test. The synthetic text is new. Each reported combination has one observation, so differences of a few percent are inconclusive. For a hardware comparison run several balanced orders, keeping the model, KV, prompt, build and generation parameters identical where possible.

### Timing conventions

- `prefill_tps` and `decode_tps` come directly from the pinned server. Prefill divides prompt tokens by prompt seconds. The first generated token comes from prefill, so decode divides 255 subsequent steps by decode seconds for 256 outputs.
- `request_s` measures local client wall time for the completion endpoint. Template generation, tokenization, server loading and separate warmup are excluded.
- `draft_guesses` and `accepted` count draft proposals and accepted tokens. Plain runs have zero for both. Speed depends on what is generated, even with the same number of output tokens. A higher acceptance ratio can also come from verifying fewer low-confidence proposals.
- A longer prompt takes longer to read. A larger configured capacity need not be filled. The free memory samples cover the entire GPU, including desktop activity. Weight file size, GPU model allocation and total GPU usage are three different measurements.

### Why did XS use host copies?

All 53 offloadable target layers and all six draft layers fit in the XS session. The separate DFlash layer-input allocation failed. This build logged `DFlash target features via host copies` and completed all four lengths. XXS logged `DFlash target features via device buffer`. Each mode is recorded in [environment.json](data/environment.json). The extra allocation depends on the logical batch. Five layers × 6,656 elements × four bytes × 2,048 batch entries takes 260 MiB. At a logical batch of 512 it is 65 MiB. The [separate XS check](data/xs-batch512.csv) changed that setting at 31,949 prompt tokens. One observation under varying desktop load cannot establish a speed advantage.

## Earlier task-quality study

The [Hugging Face dataset at revision d5d2deb](https://huggingface.co/datasets/realmistaking/muse-glimmer-1.5-30b-ud-iq2-xs-vs-xxs-16gb/tree/d5d2debc74c50d9862711441aafcad3bb998b351) snapshot contains the original measurements. This repository includes the published summary, paired grades, baseline session measurements, fixed probes and upstream model hashes. The [complete dataset](https://huggingface.co/datasets/realmistaking/muse-glimmer-1.5-30b-ud-iq2-xs-vs-xxs-16gb) also contains per-attempt metrics, DFlash calibration, geometry and offline experiments.

The previous study used Medium, temperature 1, top-p 0.95, top-k 64, min-p 0 and no separate reasoning cutoff. It used a custom instrumented build. The `shared` policy estimates accepted progress from draft confidence and chooses 3, 5, 8 or 16 target rows using measured costs. The stock policy uses the 0.35 confidence gate. The custom controller is outside this kit. The server does not append any coding instruction automatically. To reproduce the combined cue in your client, append this text after a newline.

> Use the input limits to determine the required time and space complexity. Choose an algorithm and data structures that meet those limits. Look for a small input that would break your proposed solution. If you find one, revise the approach before coding.

[paired.csv](data/paired.csv) contains 20 development coding problems, 18 repeats at a second seed, ten reserved coding problems and ten mixed tasks. The latter include tool selection, an agent workflow, repository repair, math, instruction following and long-context retrieval. The original grader gave both targets 42/58. Independent checks used 40 valid cases on ABC392 F and 31 on ABC396 E, accepting alternate optimal solutions. The reviewed totals were XS 46/58 and XXS 45/58. Of the 58 pairs, 39 passed both, seven passed only XS, six passed only XXS and six failed both. The 80% equal-task figure averages the available seeds per task before averaging the 40 task means.

[summary.csv](data/summary.csv) has overlapping panels. `adaptive58` is the preceding comparison. `five_way18` uses the intersection of complete first-seed development tasks across five combinations. This differs from the repeat subset. Study throughput divides summed generated tokens by summed engine decode seconds. The new public timing test uses the server's convention described above. Solves per hour uses all active request time, excluding setup, retries and grading. [fixed.csv](data/fixed.csv) contains old XXS-only probes unrelated to the new long-prompt test.

On one reserved task both configurations passed, but XXS took 406 seconds longer. Across all 58 pairs the net gap was 435 seconds. On the same 18 repeated tasks XXS led 15 to 13 on seed one and XS led 15 to 11 on seed two. These results do not establish a universal winner. The strongest practical reason to choose XXS here is the weight allocation difference.

### What can we infer about four-bit accuracy?

In a separate [64-item screen](https://huggingface.co/datasets/realmistaking/muse-glimmer-1.5-30b-16gb-benchmarks/viewer/paired/test), XXS with an eight-token draft passed 60 and the Meta INT4 control without a draft passed 59. See [the paired grades by domain](data/related-int4.csv). They passed the same 59 items. The extra pass was an instruction-following task. The control used 49 GPU layers and hybrid KV. This small test covered math, Python output prediction, instruction following and lookup. It does not measure performance on production network traces.

[Unsloth describes UD-Q4_K_XL](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/discussions/8) as a conversion of Meta's INT4 model. Our control was [Meta's INT4-Q4_K GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/916bf4e6737f6e99751310a7d4c569f21da516aa/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf). Treat these as different files. The 64-item comparison cannot rank XXS against Unsloth's Q4_K_XL.

## Reporting another run

Please share the exact commit, backend, offload counts, GPU and driver, KV types, command and CSV rows. Omit personal data and raw model outputs. Check a representative task from your own workload before choosing a lower-bit model based on throughput.
