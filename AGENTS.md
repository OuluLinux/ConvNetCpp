# ConvNetCpp Agent Guide

## Repo Role

ConvNetCpp is a C++ neural network engine with a collection of small native GUI example applications — a toy-example tour in the spirit of the ConvNetJS demos.

Build with `UppBuilder`:
```bash
uppbuilder src/ConvNetTest --bazaarcore <path-to-BazaarCore> -v
./bin/ConvNetTest
```

## Scientific Terminology Mandate
To maintain architectural purity and domain-agnostic scalability, always use generic, scientific terminology in code, commit messages, and documentation:
- **Element**: Primary recognized object unit.
- **Category**: Classification grouping for elements.
- **Level**: Scalar or ordinal value associated with an element.
- **GameEngine**: The host pipeline or simulation environment.
- **ProviderA**: The specific data source or upstream provider.
- **DS Repo**: Reference to the dataset repository.

## Architecture
- `src/ConvNet`: Primary neural network and deep learning engine (dense, conv, pool, transformers, ViT, Swin, GPT, DQN, custom CUDA kernels).
- `src/ConvNetTest`: Headless automated unit test verifying XOR forward/backward training and prediction.
- `src/ConvNetCtrl`: Visualization widgets, heatmap displays, and training loss curves.
- `src/ConvNetCLI`: Headless console runner with script execution support.
- `src/ConvNetPlugin`: ScriptIDE plugin exposing neural network training and inference.

## CI Status
CI is currently disabled during the repository reorganization (commit bdcfaa3): `.github/workflows/ci.yml` was renamed to `ci.yml.disabled`, which GitHub Actions ignores. Before re-enabling, review the platform matrix it targeted:
- Ubuntu Linux (GCC)
- Ubuntu Linux (Clang)
- macOS (Apple Clang)
- Windows (MSVC 2022 x64)
- Ubuntu Linux CUDA Backend & Evaluator Suite (`cuda-evaluator-ci`)

Headless verification runs locally instead: build and execute `src/ConvNetTest` (XOR training, reshape layers, rmsprop, DiffusionModel topology).

The `examples/MiniTransformer` toy (hand-rolled char-level transformer, no engine dispatch) carries its own self-test: `MINITRANSFORMER_SELFTEST=1 ./bin/MiniTransformer` trains ~20k steps and checks that the loss collapses and the sampler reproduces corpus fragments. It runs inside the GUI binary, so a display session must be available; build it with `uppbuilder examples/MiniTransformer --bazaarcore <path-to-BazaarCore> -v`.

Its hot loops carry `_OPENMP`-guarded pragmas that are no-ops unless `-fopenmp` is passed, so default builds stay single-threaded and portable (MSVC included). For the threaded variant add `options "-I. -fopenmp";` plus `link "-fopenmp";` to the package `.upp` — the link keyword is required because package `options` only reach compilation, not linking — and set `OMP_NUM_THREADS` to the physical core count (SMT/hyperthread oversubscription measured slower). After changing `.upp` flags, purge stale intermediates (`~/.cache/upp.out/<Package>` and the matching `.ppi` entry under `~/.config/u++/theide/.cache/upp.cache/`) or umk reports "up to date" without recompiling.

The `examples/MiniTransformer_Cuda` variant runs the same toy on an NVIDIA GPU without nvcc or `.cu` files: the kernels live in a C source string inside `GpuBackend.cpp`, are JIT-compiled at startup by NVRTC for the detected compute capability, and launch through the CUDA driver API (`cuModuleLoadData`/`cuLaunchKernel`). Stock builders compile it unchanged; its `.upp` adds `options "-I/opt/cuda/include";` and `link "-L/opt/cuda/lib64 -lnvrtc -lcuda";`, so building needs a CUDA toolkit installation and running needs an NVIDIA driver + GPU. Headless three-stage check (`./bin/MiniTransformer_Cuda`, no display required): fp32-batch-vs-fp64 equivalence of every analytic gradient matrix, the logits and the mean loss against `RefNet.{h,cpp}` (a copy of `MiniNet.{h,cpp}` plus `ComputeLossAndCache`/`GradStep` harness hooks), then a seeded convergence + sampler-vocabulary training pass, then a CPU-vs-GPU throughput microbenchmark; exit code is nonzero if any stage fails. Measured on a GTX 1060 (sm_61): worst gradient rel err ~3e-4 and ~115k windows/s vs ~285 windows/s single-threaded CPU (~400x). Two U++ API traps hit while building it: `Panic()` takes only a plain message string (wrap `Format(...)` around it), and `Format()` has no float conversions at all (`%f`/`%e` render `<N/A>`); use snprintf-backed `String` helpers for numeric output.
