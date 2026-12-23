# ML Compiler for Mobile GPUs

A C++20 compiler that turns PyTorch models into Vulkan compute shaders, with the
goal of running Gemma 3 270M on a Pixel 9 GPU. It focuses on two optimisations,
operator fusion and memory planning, and measures what each one gains.

**It works: Gemma writes the same text as PyTorch, on the phone's GPU.** Before and after, both
measured in one session on a Pixel 9:

| | Baseline | Final |
|---|---|---|
| GPU time per pass over 128 tokens | 877 ms | **124 ms** (7.1x faster) |
| Memory for intermediate results | 239.7 MB | **3.1 MB** (98.7% less) |
| GPU dispatches | 604 | 532 |
| Tokens identical to PyTorch | not run | 166 of 166, over 10 prompts |
| Largest error in a final score | 0.00026 | 0.00038 |

<a href="https://mideyy7.github.io/assets/ml-compiler-demo.mp4">
  <img src="https://mideyy7.github.io/assets/ml-compiler-demo-poster.jpg" alt="Watch the 47-second demo" width="720">
</a>

*▶ [Watch the 47-second demo](https://mideyy7.github.io/assets/ml-compiler-demo.mp4), or read the
[write-up](https://mideyy7.github.io/#mlcompiler). It starts with Gemma on a Galaxy Tab A7, replayed
from [the recorded time of every token](results/demo/sm-t505n.json) by `scripts/gemma_live.py`.*

The memory planner saves the memory. The speed comes from a tiled MatMul tuned for the
phone. Fusion removes 12% of the dispatches, but makes no real difference to speed.

```
Colab                 Laptop (the compiler)                       Phone (the runtime)

PyTorch model  -->  import -> IR -> fusion -> memory plan  -->  load bundle
  model.json                        -> GLSL -> SPIR-V           run on Vulkan
  weights.bin                                                   write results.csv
```

![Memory used by Gemma 3 270M with and without the compiler's passes](results/figures/gemma_memory.png)

*Each block is one tensor: when it is needed, and where it lives. Without the passes Gemma
needs 240 MB for its intermediate results. With them it needs 3.1 MB.
[Notebook 02](notebooks/02_compiler_visuals.ipynb) draws this chart.*

## Milestones

A milestone starts only once the previous check has passed.

| # | Build | Done when | Status |
|---|---|---|---|
| 0 | Device check | A trivial shader is correct on the Tab A7 and a streamed Pixel 9, with timestamps on both | done |
| 1 | IR, importer, verifier, export notebook | The MLP loads and prints with correct shapes | done |
| 2 | Shaders and laptop runtime | MLP outputs match PyTorch | done |
| 3 | Baseline | Unoptimised latency, dispatches and memory saved to CSV | done |
| 4 | Fusion | Tests pass, fewer dispatches, new timings | done |
| 5 | Memory planner | Tests pass, no live tensors overlap, peak reported | done |
| 6 | Vision transformer | Matches PyTorch with passes on and off | done |
| 7 | Android runtime | Vision transformer is correct on the Tab A7 | done |
| 8 | Gemma on the laptop | Generated tokens are identical to PyTorch | done |
| 9 | Gemma on the Pixel 9 | Same tokens, generated on the phone | done |
| 10 | MatMul tuning and final run | All figures come from committed Pixel 9 CSVs | done |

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

Add `--fusion`, `--memory` or both to `mlc compile` to turn the passes on, and for example
`--matmul 4x4@16x4` to tile every MatMul.

`notebooks/01_export.ipynb` retrains and re-exports the digit models, and exports Gemma. It
needs `torch`, `torchvision` and `matplotlib`, and for Gemma what is listed below.

To run Gemma 3 270M, accept its licence on
[Hugging Face](https://huggingface.co/google/gemma-3-270m-it), log in with `hf auth login`,
install `transformers`, and run `scripts/gemma_laptop.sh`. Its weights are not in this
repository.

For an Android device, install `android-platform-tools` and `android-ndk`, connect
the device with USB debugging on, and run:

```bash
scripts/device_check.sh                   # is the GPU usable?
scripts/device_models.sh digit_vit        # does a model match PyTorch? add -b to time it
scripts/device_tests.sh                   # random operations and graphs
scripts/matmul_tune.sh                    # which MatMul tiling is fastest?
```

## Measuring

`scripts/benchmark_laptop.sh digit_vit` writes CSVs to `results/benchmarks/`.
`scripts/gemma_device.sh` checks and measures Gemma on a connected Android device, and `-q`
makes it a short rehearsal.

- Configurations are measured in turns within one session. The GPU changes its clock
  speed between sessions, by a factor of two on the Mac, so **only compare numbers from
  the same session**.
- Laptop numbers are for development. Headline results come from the Pixel 9.
- `notebooks/03_benchmarks.ipynb` draws the Pixel 9 results from the committed CSVs.
- Time per dispatch is measured in separate runs, because timing every dispatch slows
  the whole run down.

### Tiled MatMul on a Pixel 9

The naive MatMul computes one number per GPU thread. The tiled one computes a small block of
the output per thread and reads four numbers at a time. `4x4@16x4` means blocks of 4 rows by
4 columns, in workgroups of 16 by 4 threads.

| Gemma 3 270M, second session | No passes | Both passes | Both, tiled `4x4@16x4` |
|---|---|---|---|
| GPU time per pass | 876.8 ms (876.5-877.0) | 880.5 ms (880.4-881.4) | 124.2 ms (123.8-124.2) |
| of which MatMul | not split out | 849.9 ms | 93.2 ms |
| Final scores outside the limits | 0 of 2,621,440 | 0 | 0 |
| Tokens identical to Hugging Face | not run | not run | 166 of 166 |

- **MatMul is 9.1 times faster, and a whole pass 7.1 times.** Writing one token takes 0.18 s.
  MatMul still takes 75% of the time, and RMSNorm is next with 20%.
- **This was probably another Pixel 9 than the one below**, because the graphics driver had
  another version. The unoptimised model took 877 ms here and 666 ms there, so the two
  sessions must not be mixed.
- The passes alone did not help here: both together were 0.4% slower than none.
- The tiled times are less steady: the 95th percentile was 162, 141 and 125 ms in the three
  rounds. The other configurations stay within 2 ms of their median.

**Do the best settings differ between the Pixel 9 and the Tab A7?** Yes. Both devices ran
the same 77 settings on 13 sizes of matrix, twice, and every answer was right.

| All of Gemma's MatMuls | Pixel 9 (Mali-G715) | Tab A7 (Adreno 610) |
|---|---|---|
| Naive | 9.3x the best | 5.1x the best |
| Best setting | `4x4@16x4` | `4x8@8x4` |
| With the other device's best | 90% slower | 21% slower |

- **On the Pixel the block matters and the workgroup does not.** All seven workgroups are
  within 3% of each other with 4x4 blocks, which is no more than the difference between
  repeats. Blocks twice as large take about twice as long.
- **On the Tab A7 both matter.** The best workgroup is 10% ahead of the next, and small
  workgroups of 4x4 take up to twice as long.
- **The likely reason is registers.** A Mali-G715 runs half as many threads once a shader
  needs more than 32 registers ([Arm's data sheet](https://documentation-service.arm.com/static/6659a973876c8d213b7870b5)),
  and a 4x8 block already needs 32 for its running sums. Qualcomm
  [recommends 4x8 blocks](https://www.qualcomm.com/news/onq/2016/10/matrix-multiply-adreno-gpus-part-1-opencl-optimization)
  for its older GPUs. This fits the measurements, but the registers were not counted.
- **Tiling does not always help.** For square matrices of 64 and 128, the naive version is
  the fastest on the Pixel. Gemma has none that small.
- One setting is used for all of Gemma. Some matrices have a slightly faster one of their own.

### The passes on a Pixel 9

Mali-G715, Android 16, a real phone reached through Android Device Streaming. All 18 layers
with the official weights and a fixed window of 128 tokens. Times are the middle one of 3
repeats, with the fastest and slowest in brackets. Each repeat is the median of 20 runs.

| | No passes | Fusion | Memory | Both |
|---|---|---|---|---|
| Dispatches | 604 | 532 | 604 | 532 |
| Memory for tensors | 239.7 MB | 192.5 MB | 3.8 MB | 3.1 MB |
| GPU time per pass | 666.1 ms (666.0-666.4) | 663.3 ms (662.8-663.4) | 666.7 ms (666.3-666.8) | 663.6 ms (663.6-664.0) |
| Total time, with CPU overhead | 666.9 ms (666.6-666.9) | 663.7 ms (663.4-663.9) | 667.2 ms (666.8-667.2) | 664.1 ms (664.0-664.4) |
| Final scores outside the limits | 0 of 2,621,440 | 0 | 0 | 0 |
| Tokens identical to Hugging Face | not run | not run | not run | 166 of 166 |

- **The phone writes the same text as PyTorch**: 10 of 10 prompts, at 0.69 s per token. The
  largest error in a final score is 0.00056.
- **The memory planner cuts intermediate memory by 98.7%** together with fusion, and reaches
  the least possible.
- **Fusion barely changes speed**: 0.4% of GPU time. MatMul takes 97% of the time, and
  neither pass makes MatMul itself faster. The tiled MatMul above does.
- On a Galaxy Tab A7 one pass takes about 10 s, or 2.7 s with the best tiling for that
  device, from a quick check with a single run. Sent
  as one piece of work, Gemma made that GPU reset without the driver reporting it, so the
  runtime now splits long work and checks that every part finished.

### Gemma 3 270M on an Apple M1

All 18 layers with the official weights, a fixed window of 128 tokens, and the whole window
run again for every new token.

| | No passes | Fusion | Memory | Both |
|---|---|---|---|---|
| Dispatches | 604 | 532 | 604 | 532 |
| Memory for tensors | 239.7 MB | 192.5 MB | 3.8 MB | 3.1 MB |
| Least possible memory | 3.8 MB | 3.1 MB | 3.8 MB | 3.1 MB |
| Final scores outside the limits | 0 of 2,621,440 | 0 | 0 | 0 |
| Tokens identical to Hugging Face | 166 of 166 | not run | not run | 166 of 166 |

- One token takes about 0.29 s, with or without the passes. This is a quick measurement,
  not a controlled benchmark.
- The final scores have their own error limit, 0.001 plus 0.01% of the value, set before
  the first GPU run. Two PyTorch versions of the model already differ by 0.0004.
- **One check misses the general limit.** After the first layer alone, 31 of 819,200 values
  are outside it. They are values near zero, left when numbers in the thousands cancel out.
  Against 64-bit arithmetic the GPU's largest error is 0.00095 and PyTorch's own is 0.00104,
  so the limit was left alone and the miss is reported here.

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

### Development results on a Galaxy Tab A7

Adreno 610, Android 12, on mains power, measured in the same way. Memory is the same as
above, because the compiler decides it. Both models match PyTorch in every configuration,
and so do 96 random operation cases and 30 random graphs.

**Digit vision transformer**

| | No passes | Fusion | Memory | Both |
|---|---|---|---|---|
| Dispatches | 63 | 48 | 63 | 48 |
| GPU time | 3711 us (3710-3712) | 3633 us (3632-3635) | 3682 us (3681-3698) | 3622 us (3612-3625) |
| Total time, with CPU overhead | 5328 us (5072-5349) | 5092 us (5059-5205) | 5117 us (5035-5340) | 5165 us (4965-5369) |

**Digit MLP**

| | No passes | Fusion | Memory | Both |
|---|---|---|---|---|
| Dispatches | 9 | 4 | 9 | 4 |
| GPU time | 1533 us (1531-1537) | 1527 us (1527-1529) | 1536 us (1533-1536) | 1528 us (1491-1532) |
| Total time, with CPU overhead | 3013 us (2947-3194) | 3054 us (2766-3286) | 3123 us (3102-3149) | 2881 us (2820-2947) |

- **Fusion barely changes speed here**: about 2% of GPU time on the vision transformer and
  nothing clear on the MLP. Dispatches are cheap on this GPU, and MatMul takes 80% of the
  vision transformer's time per dispatch, against 33% on the Mac.
- Differences in total time are within the noise.
- A faster MatMul matters far more, as Gemma shows above.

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
