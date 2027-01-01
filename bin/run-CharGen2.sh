#!/bin/sh
# Runner for the CharGen2 toy (GUI shell over the ConvNet recurrent engine).
# Convention: runners live in bin/ next to the symlinked build output and
# always execute from the repo root, so the committed corpus.txt is found
# by relative path wherever the runner is invoked from. Extra arguments are
# passed through to the binary. Requires a display session.
cd "$(dirname "$0")/.." || exit 1
exec ./bin/CharGen2 "$@"