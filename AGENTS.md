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

The `examples/MiniTransformer_GL` variant runs the same toy through classic shader GPGPU instead of CUDA: every matrix is an RGBA32F float texture (width = rows, height = cols, element in the `.r` channel; host↔texture transfers transpose through `PackParamRGBA`), every operation is a GLSL ES 3.0 fragment program rendering one output element per fragment into an FBO (`texelFetch` only, no filtering semantics), the Adam update fuses into one MRT draw per parameter slot over double-buffered state, and downloads go through `glReadPixels`. There are no `.glsl` files and no X session: `GlRuntime::Init()` walks EGL platforms (default display → device nodes → Mesa surfaceless) with a context-attribute ladder that explicitly asks for desktop or ES3 contexts and gates on the reported version string. Stock builders compile it unchanged; its `.upp` adds `link "-lEGL -lGLESv2";`, so building needs EGL/GLES headers+libraries and running needs any working EGL implementation — the NVIDIA driver answers headlessly with OpenGL ES 3.2 on the GTX 1060 itself, and `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json` forces the Mesa/llvmpipe software fallback. Same headless three-stage check as the CUDA variant (`./bin/MiniTransformer_GL`: equivalence vs `RefNet.{h,cpp}`, seeded convergence + sampler-vocabulary pass, CPU-vs-GL throughput); measured on the GTX 1060: worst gradient rel err ~6e-4 and ~49k windows/s vs ~288 windows/s single-threaded CPU (~170x). Traps hit while building it: both EGL backends hand out unusable ES 1.x common-profile contexts unless the attribute ladder asks for them explicitly; sampler→texture-unit assignment is unspecified, so every bind goes through the `Tex()` helper that sets the sampler uniform explicitly (never rely on declaration order); the GLSL compiler strips unused uniforms implementation-dependently, so `Uniform1i/1f` tolerate missing locations; `glTexImage2D(..., nullptr)` leaves contents undefined (and U++ `Vector(n)` does not zero-fill), so Adam moments/gradients get explicit zero uploads; `Format()` also rejects `%x`, so error codes go through a snprintf helper; and EGL internals allocate through the `operator new` that U++'s debug build intercepts while keeping caches past `eglTerminate`, so `GlRuntime` carries a `MemoryIgnoreLeaksBlock` or the exit-time leak checker core-dumps the process (same treatment OpenSSL/Qt get in Core). The equivalence stage calls `SeedRandom(...)` first because RefNet's weight init otherwise draws time-seeded random weights and the fp32-vs-fp64 margins become run-to-run lottery; the logits tolerance is 5e-3 because the symmetric-relative metric amplifies ~1e-6 fp32 rounding on near-zero logit entries, while genuine kernel mismatches land at rel ~1. Both variants now pin the same seed (`SeedRandom(20261230)`, added to MiniTransformer_Cuda 2026-12-30), so their equivalence checks compare against identical reference weights and are bit-reproducible; the CUDA harness additionally skips gradient entries whose absolute difference falls under a 1e-6 floor (a cancellation-near-zero Wpos element measured cpu 4.2e-8 vs gpu 4.2e-8 — pure atomic/reduction-order noise that the symmetric-relative metric would otherwise inflate past any workable threshold) and prints the offending cpu/gpu values whenever a parameter still mismatches. Residual run-to-run variance in the CUDA binary is limited to NVRTC compile timing and the `atomicAdd` token-embedding scatter (float atomics are order-nondeterministic, so per-step training losses wobble ~1e-4; the convergence bar is far above that); the GL variant's match-loop scatter keeps its trajectory bit-stable.

Toy-family dataset convention (added 2026-12-30, per the user's "simple yet complete, separate train and use, dataset easy to look and extend, tokens viewable" criteria): every MiniTransformer package (`MiniTransformer`, `MiniTransformer_Cuda`, `MiniTransformer_GL`) loads its training corpus through the same resolver — `$MINITRANSFORMER_CORPUS`, then `./corpus.txt`, then `<exe dir>/corpus.txt`, else the embedded public-domain default — and `GetMiniTransformerCorpusSource()` reports which source was used, so runs are self-describing. The GUI prints the discovered vocabulary (control characters from custom corpora sanitized to `?`) into its log at startup plus the corpus source in the status line; the headless drivers print both as banners. Keep the loader and the header declaration in sync across MiniNet.{h,cpp} and both RefNet.{h,cpp} copies — they claim verbatim parity. Train/use separation was already structural (GUI: separate Train/Generate actions with Generate disabled while training; headless: TrainBatch vs forward-only paths) and needed no change. Verified: default path still passes all stages bit-identically on both GPU variants, and a custom plain-text corpus override trains and converges normally.
