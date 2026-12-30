# ConvNetCpp

ConvNetCpp is a C++ implementation of neural networks, together with a collection of
small native GUI demos — a tour of classic toy machine learning examples in the spirit
of the Windows XP era. It supports common network modules (fully connected, convolutional,
pooling, activation layers), classification and regression cost functions, deep Q learning,
and recurrent / LSTM-style sequence models, all built on generic expression graphs with
automatic differentiation in the vein of Theano or Torch.

It is a port in the lineage of [ConvNetJS](https://github.com/karpathy/convnetjs) and
[ConvNetSharp](https://github.com/cbovar/ConvNetSharp). Thank you very much to the original
author (Andrej Karpathy), the C# translator (Cédric Bovar), and to all contributors of
ConvNetJS!

## Example

Here's a screenshot of [a toy 2D classification example](http://cs.stanford.edu/people/karpathy/convnetjs/demo/classify2d.html) translated to ConvNetCpp:

![Classify2D example](docs/classify2d.jpg)

And here's `MiniTransformer`, a hand-rolled mini transformer that exposes its
internals while it trains: a causal self-attention heatmap over syllable tokens,
the next-token distribution against the true continuation, pre-Adam gradient
norms per parameter block, and the rolling training-loss curve:

![MiniTransformer example](docs/minitransformer.jpg)

The full gallery of example screenshots lives in [`docs/index.md`](docs/index.md).

## More Examples

Examples under [`examples/`](examples/) that come without a gallery screenshot:

| Example | What it does |
|:---|:---|
| `Classify2D_Cuda` | The Classify2D toy run on an optional CUDA backend |
| `DiffusionModel` | A tiny DDPM-style diffusion model that denoises MNIST digits |
| `GANGallery` | A small GAN gallery: vanilla, conditional, and a 1D toy GAN |
| `HeteroscedasticUncertainty` | Regression with learned per-point uncertainty (dropout-based) |
| `MiniTransformer_Cuda` | The same transformer on an NVIDIA GPU via NVRTC runtime-compiled kernels; verifies fp32-vs-fp64 gradient equivalence, then trains and samples headlessly (~400x the CPU toy's window throughput on a GTX 1060) |
| `MiniTransformer_GL` | The same transformer through classic shader GPGPU: float textures + GLSL ES 3.0 fragment programs + FBOs over a headless EGL context (no X session); same three-stage fp32-vs-fp64 equivalence / convergence / throughput check (~170x the CPU toy on a GTX 1060, Mesa/llvmpipe as software fallback) |

## Building

The engine and demos are built with [UppBuilder](https://github.com/enso-ui/uppbuilder)
from the [Ultimate++](https://www.ultimatepp.org/) framework. You need a BazaarCore
checkout for the packages:

```bash
uppbuilder src/ConvNetTest --bazaarcore <path-to-BazaarCore> -v
./bin/ConvNetTest
```

To build a single example application:

```bash
uppbuilder examples/ClassifyImages --bazaarcore <path-to-BazaarCore> -v
```

Headless unit tests live in `src/ConvNetTest` and cover XOR training, reshape layers,
the rmsprop trainer, and the diffusion-model topology:

```bash
uppbuilder src/ConvNetTest --bazaarcore <path-to-BazaarCore> -v
./bin/ConvNetTest
```

## Project Structure

- `src/ConvNet`: The neural network engine (layers, trainers, sessions, expression-graph autograd)
- `src/ConvNetCtrl`: Visualization widgets, heatmaps, and training loss curves used by the demos
- `src/ConvNetTest`: Headless automated unit tests
- `examples/`: The runnable toy example applications
- `docs/`: Gallery screenshots and design notes
- `tutorial/`: Tutorial materials

## License

ConvNetCpp is open-source under the MIT License.