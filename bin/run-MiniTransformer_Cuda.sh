#!/bin/sh
# Runner for the MiniTransformer_Cuda toy (NVRTC runtime-compiled kernels).
# Convention: runners live in bin/ next to the symlinked build output and
# always execute from the repo root, so the committed corpus.txt is found
# by relative path wherever the runner is invoked from. Extra arguments are
# passed through to the binary. Headless; needs an NVIDIA driver + GPU.
cd "$(dirname "$0")/.." || exit 1
exec ./bin/MiniTransformer_Cuda "$@"