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
| 6 | Vision transformer | Matches PyTorch with passes on and off | done |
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

`scripts/benchmark_laptop.sh digit_vit` writes CSVs to `results/benchmarks/`.

- Configurations are measured in turns within one session. The GPU changes its clock
  speed between sessions, by a factor of two on the Mac, so **only compare numbers from
  the same session**.
- Laptop numbers are for development. Headline results will come from the Pixel 9.
- Time per dispatch is measured in separate runs, because timing every dispatch slows
  the whole run down.

### Development results on an Apple M1

Each time is the middle one of 3 repeats, with the fastest and slowest repeat in brackets.
Each repeat is the median of 100 runs. The Mac was on mains power.

**Digit vision transformer**: 2 layers, 80,715 weights, 98.4% accuracy on unseen images.

| | No passes | Fusion | Memory | Both |
|---|---|---|---|---|
| Dispatches | 63 | 48 | 63 | 48 |
| Memory for tensors | 272128 bytes | 198144 bytes | 23808 bytes | 23808 bytes |
| Least possible memory | 23808 bytes | 23808 bytes | 23808 bytes | 23808 bytes |
| GPU time | 3194 us (2308-3224) | 2498 us (2203-2510) | 3200 us (3198-3208) | 2486 us (2471-2513) |
| Total time, with CPU overhead | 4137 us (3534-4351) | 3358 us (3114-3367) | 4216 us (4181-4268) | 3300 us (3239-3369) |

**Digit MLP**: 3 linear layers, 97.1% accuracy on unseen images.

| | No passes | Fusion | Memory | Both |
|---|---|---|---|---|
| Dispatches | 9 | 4 | 9 | 4 |
| Memory for tensors | 6400 bytes | 4608 bytes | 4352 bytes | 4096 bytes |
| Least possible memory | 4352 bytes | 4096 bytes | 4352 bytes | 4096 bytes |
| GPU time | 533 us (284-534) | 228 us (214-247) | 520 us (473-562) | 239 us (210-245) |
| Total time, with CPU overhead | 935 us (561-938) | 690 us (501-707) | 924 us (823-978) | 693 us (635-707) |

- Fusion removes the fixed cost of a dispatch, so it helps the tiny MLP most. The unfused
  runs include one repeat of each model at a faster GPU clock, so treat the size of the
  gain as approximate.
- The memory planner reaches the least possible memory for both models. It makes no clear
  difference to speed, and is not meant to.
- Memory includes the model's input, 3136 bytes, which is kept so that a model can be run
  again without setting it again.
- Reshape and Transpose only copy data, yet take about a third of the vision transformer's
  time per dispatch, and more once other operations are fused. Neither pass removes them.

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
