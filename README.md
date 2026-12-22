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
