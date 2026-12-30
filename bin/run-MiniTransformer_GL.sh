#!/bin/sh
# Runner for the MiniTransformer_GL toy (shader-GPGPU over headless EGL).
# Convention: runners live in bin/ next to the symlinked build output and
# always execute from the repo root, so the committed corpus.txt is found
# by relative path wherever the runner is invoked from. Extra arguments are
# passed through to the binary. Headless; any working EGL implementation
# suffices (Mesa surfaceless as software fallback).
cd "$(dirname "$0")/.." || exit 1
exec ./bin/MiniTransformer_GL "$@"