# ML Compiler for Mobile GPUs

A C++20 compiler that turns PyTorch models into Vulkan compute shaders, with the
goal of running Gemma 3 270M on a Pixel 9 GPU. It focuses on two optimisations,
operator fusion and memory planning, and measures what each one gains.

```
Colab                 Laptop (the compiler)                       Phone (the runtime)

PyTorch model  -->  import -> IR -> fusion -> memory plan  -->  load bundle
  model.json                        -> GLSL -> SPIR-V           run on Vulkan
  weights.bin                                                   write results.csv
```

## Milestones

A milestone starts only once the previous check has passed.

| # | Build | Done when | Status |
|---|---|---|---|
| 0 | Device check | A trivial shader is correct on the Tab A7 and a streamed Pixel 9, with timestamps on both | passed on the laptop and Tab A7, Pixel 9 pending |
| 1 | IR, importer, verifier, export notebook | The MLP loads and prints with correct shapes | done |
| 2 | Shaders and laptop runtime | MLP outputs match PyTorch | done |
| 3 | Baseline | Unoptimised latency, dispatches and memory saved to CSV | done |
| 4 | Fusion | Tests pass, fewer dispatches, new timings | done |
| 5 | Memory planner | Tests pass, no live tensors overlap, peak reported | done |
| 6 | Vision transformer | Matches PyTorch with passes on and off | |
| 7 | Android runtime | Vision transformer is correct on the Tab A7 | |
| 8 | Gemma on the laptop | Generated tokens are identical to PyTorch | |
| 9 | Gemma on the Pixel 9 | Same tokens, generated on the phone | |
| 10 | MatMul tuning and final run | All figures come from committed Pixel 9 CSVs | |

## Build and test

On a Mac: `brew install cmake shaderc molten-vk vulkan-headers vulkan-loader vulkan-validationlayers`

```bash
cmake -S . -B build && cmake --build build -j
ctest --test-dir build --output-on-failure
```

Look at a model's graph:

```bash
./build/compiler/mlc print models/digit_mlp
```

Compile it, run it on the GPU, and compare it with PyTorch's answers:

```bash
./build/compiler/mlc compile models/digit_mlp bundles/digit_mlp
./build/runtime/mlc_run bundles/digit_mlp models/digit_mlp/inputs.bin models/digit_mlp/expected.bin
```

Add `--fusion`, `--memory` or both to `mlc compile` to turn the passes on.

`notebooks/01_export.ipynb` retrains and re-exports the models. It needs `torch`,
`torchvision` and `matplotlib`.

For an Android device, install `android-platform-tools` and `android-ndk`, connect
the device with USB debugging on, and run `scripts/device_check.sh`.

## Measuring

`scripts/benchmark_laptop.sh digit_mlp` writes CSVs to `results/benchmarks/`.

- Configurations are measured in turns within one session. The GPU changes its clock
  speed between sessions, by a factor of two on the Mac, so **only compare numbers from
  the same session**.
- Laptop numbers are for development. Headline results will come from the Pixel 9.
- Time per dispatch is measured in separate runs, because timing every dispatch slows
  the whole run down.

Development results for the digit MLP on an Apple M1, on mains power. Each time is the
middle one of 3 repeats, with the fastest and slowest repeat in brackets. Each repeat is
the median of 100 runs.

| | No passes | Fusion | Memory | Both |
|---|---|---|---|---|
| Dispatches | 9 | 4 | 9 | 4 |
| Memory for tensors | 6400 bytes | 4608 bytes | 4352 bytes | 4096 bytes |
| Least possible memory | 4352 bytes | 4096 bytes | 4352 bytes | 4096 bytes |
| GPU time | 533 us (284-534) | 228 us (214-247) | 520 us (473-562) | 239 us (210-245) |
| Total time, with CPU overhead | 935 us (561-938) | 690 us (501-707) | 924 us (823-978) | 693 us (635-707) |

- Fusion helps because this model is so small that most of its time is the fixed cost of
  each dispatch. Expect a smaller gain where MatMul dominates. The size of the gain is
  uncertain here, because the GPU's clock speed moved during the unfused runs.
- The memory planner reaches the least possible memory. It makes no clear difference to
  speed, and is not meant to.
- Memory includes the model's input, 3136 bytes, which is kept so that a model can be run
  again without setting it again. That limits what the planner can save on a model this small.

## Layout

```
compiler/    IR, importer, passes, code generation
runtime/     Vulkan runtime, shared by laptop and phones
support/     code shared by the compiler and the runtime
shaders/     GLSL
python/      PyTorch exporter and the model definitions
models/      the small exported digit models
notebooks/   training, export and figures
tests/       unit tests and checks against PyTorch
results/     device reports and measurements
```
