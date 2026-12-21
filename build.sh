#!/usr/bin/env bash
# Linux + NVIDIA CUDA. Default target is an RTX 4080 SUPER (SM 89).
set -euo pipefail
cd "$(dirname "$0")"
revision=e09483ccbf39153b8b8825586cb5d0bf7006d7dc
if [[ ! -d llama.cpp/.git ]]; then
    git clone --no-checkout --filter=blob:none https://github.com/ggml-org/llama.cpp.git llama.cpp
    git -C llama.cpp checkout --detach "$revision"
fi
if [[ $(git -C llama.cpp rev-parse HEAD) != "$revision" ]] || ! git -C llama.cpp diff --quiet HEAD --; then
    echo "Expected a clean llama.cpp at $revision. Use a fresh kit directory." >&2
    exit 2
fi
cmake -S llama.cpp -B llama.cpp/build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-89-real}" \
    '-DGGML_CUDA_FA_QUANTS=f16-f16;q8_0-q8_0;q4_0-q4_0;q4_1-q4_1;bf16-bf16' \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build llama.cpp/build --target llama-server --parallel "${JOBS:-4}"
