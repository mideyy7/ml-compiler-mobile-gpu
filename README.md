# ML Compiler for Mobile GPUs

A C++20 compiler and runtime that turn a PyTorch model into Vulkan compute shaders and run it
on a phone's GPU. It runs Google's Gemma 3 270M on a Pixel 9 and writes the same text as PyTorch.

[**Demo video**](https://mideyy7.github.io/assets/ml-compiler-demo.mp4) (47 seconds) ·
[**Write-up**](https://mideyy7.github.io/#mlcompiler) · [**All results**](docs/results.md)

| Gemma 3 270M on a Pixel 9 | Before | After |
|---|---|---|
| GPU time per pass over 128 tokens | 877 ms | **124 ms** (7.1x faster) |
| Memory for intermediate results | 239.7 MB | **3.1 MB** (98.7% less) |
| GPU dispatches | 604 | 532 |
| Tokens identical to PyTorch | not run | 166 of 166, over 10 prompts |

"Before" is this compiler with its optimisations off, measured in the same session.

![Memory used by Gemma 3 270M with and without the compiler's passes](results/figures/gemma_memory.png)

*Each block is one tensor: when it is needed, and where it lives.*

## Design

```
Python                Laptop (the compiler)                       Phone (the runtime)

PyTorch model  -->  import -> IR -> fusion -> memory plan  -->  load bundle
  model.json                        -> GLSL -> SPIR-V           run on Vulkan
  weights.bin                                                   compare with PyTorch
```

| Decision | Why | What it costs |
|---|---|---|
| **Compile on the laptop.** The phone gets a finished bundle: shaders, memory layout, dispatch order, weights. | The runtime stays small, needs no app, and makes no decisions that could go wrong on the phone. | A new model or setting means a new bundle. |
| **Vulkan compute, with shaders generated as GLSL.** | The same code runs on Arm, Qualcomm and Apple GPUs, so most work needs no phone. Generated GLSL can be read; SPIR-V cannot. | More setup code than a vendor library. |
| **Fixed shapes and a 128-token window.** | Every size is written into the shader, and all memory is planned before running. | No key-value cache: each new token repeats the whole pass. |
| **Ten operations.** Gemma is rewritten using only those. | Each one can be tested well against PyTorch. Anything else fails with a clear error. | A new kind of model may need a new operation. |
| **One shared buffer, planned largest tensor first.** Each goes at the lowest offset that is free for its whole lifetime. | Simple, and for Gemma it reaches the least memory possible for this order of operations. | Needs a barrier between dispatches that share memory. There is one after every dispatch. |
| **A separate checker for memory plans.** It follows the operations one by one and does not reuse the planner's lifetimes. | A planner bug gives wrong numbers, not a crash. The checker does not share the planner's mistakes. | A little compile time. |
| **Fuse only into element-wise operations, and only when the result has one user.** | One user means fusion can never create a cycle, so no graph search is needed. | Misses some fusions. It removed 12% of dispatches but under 1% of the time. |
| **Choose the MatMul block size by measuring.** 77 settings were timed on each device. | MatMul was 97% of the time, and the best setting differs: 4x4 on the Pixel's Mali, 4x8 on the tablet's Adreno. The tablet's best is 90% slower on the Pixel. | Each new GPU needs a tuning run. |
| **Keep weights in 16-bit (bf16), calculate in 32-bit.** | Half the upload and memory. Gemma ships as bf16, so nothing is lost. | Shaders expand each weight as they read it. |
| **Split long work, and make each part leave a mark when it finishes.** | A tablet GPU gave up on one long job while the driver reported success. | A few extra submissions. |
| **Set the error limits before the first GPU run.** | They could not be loosened to make a failure pass. | [One check misses its limit](docs/results.md#gemma-3-270m-on-an-apple-m1), and is reported as a miss. |

**Left out on purpose:** training, quantisation, other backends and dynamic shapes. IREE, TVM and
XLA do this at production scale. This is a small, readable version that measures the core ideas.

## Run it

On a Mac:

```bash
brew install cmake shaderc molten-vk vulkan-headers vulkan-loader vulkan-validationlayers
cmake -S . -B build && cmake --build build -j
ctest --test-dir build --output-on-failure
```

Compile a small model with every optimisation, run it on the GPU and compare it with PyTorch:

```bash
./build/compiler/mlc compile models/digit_vit bundles/digit_vit --fusion --memory --matmul 4x4@16x4
./build/runtime/mlc_run bundles/digit_vit models/digit_vit/inputs.bin models/digit_vit/expected.bin
```

**On an Android device**, with USB debugging on (needs `android-platform-tools` and `android-ndk`):

```bash
scripts/device_check.sh              # is the GPU usable?
scripts/device_models.sh digit_vit   # does it match PyTorch? add -b to time it
scripts/matmul_tune.sh               # which MatMul setting is fastest?
```

**Gemma:** accept the licence on [Hugging Face](https://huggingface.co/google/gemma-3-270m-it), run
`hf auth login`, install `torch` and `transformers`, then:

```bash
scripts/gemma_laptop.sh                  # on this computer; also exports the model, so run it first
scripts/gemma_device.sh -m 4x4@16x4      # on a connected Android device; add -q for a short run
```

**Charts without a phone:** `notebooks/02_compiler_visuals.ipynb` and `03_benchmarks.ipynb` draw
them from the committed CSVs. `01_export.ipynb` retrains and exports the small models.

## Layout

| Folder | Contents |
|---|---|
| `compiler/` | Graph IR, importer, fusion, memory planner, shader generation |
| `runtime/` | Vulkan runtime, shared by laptop and phone |
| `shaders/` | GLSL |
| `python/` | PyTorch exporter and model definitions |
| `tests/` | Unit tests, random operations and random graphs checked against PyTorch |
| `results/` | Raw measurements and device reports |
