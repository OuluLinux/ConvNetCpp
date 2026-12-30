#!/bin/sh
# Runner for the MiniTransformer toy (GUI shell + console self-test core).
# Convention: runners live in bin/ next to the symlinked build output and
# always execute from the repo root, so the committed corpus.txt is found
# by relative path wherever the runner is invoked from. Extra arguments are
# passed through to the binary. Requires a display session.
cd "$(dirname "$0")/.." || exit 1
exec ./bin/MiniTransformer "$@"