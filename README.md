# Nived Narayanan

ML compilers and GPU inference performance: MLIR, Triton, CUDA, vLLM. I build systems to understand them, measure them honestly, and write down where they did not pay off.

---

## Work That Matters

| Project | What it is | Stack | Result |
|---|---|---|---|
| [**ForgeML**](https://github.com/nivedn/ForgeML) | A small neural-network compiler on MLIR: PyTorch/ONNX import, a custom `forge` dialect, fusion, tiling, memory planning, vectorization, CPU JIT. Around it: a simulated NPU with INT8, a paged KV-cache simulator, Triton GPU kernels, and a vLLM plugin. [Demo video](https://github.com/nivedn/ForgeML/blob/main/docs/demo/forgeml-demo.mp4), [case study](https://github.com/nivedn/ForgeML/blob/main/docs/case-study.html) | C++17, MLIR/LLVM, Python, Triton, CUDA, vLLM | Checked against PyTorch on a 192-run harness, CI on every push. CPU code is 3 to 25% of PyTorch's speed; the vLLM op matches stock output and is not faster (both written up) |
| [**LLM Inference Performance Lab**](https://github.com/nivedn/llm-inference-performance) | A benchmarking and serving lab for how far LLM inference on a GPU can be pushed under latency, throughput and memory constraints | Python | Early stage: benchmark infrastructure (phase 0) |

## Measured Results

All from [ForgeML](https://github.com/nivedn/ForgeML); each row links to the file that holds the numbers and the method.

| Metric | Before | After | How |
|---|---|---|---|
| 512³ matmul on CPU | 3.4 GFLOP/s | 48.7 GFLOP/s (14×) | tiling and vectorization ([benchmark](https://github.com/nivedn/ForgeML/blob/main/docs/benchmark.md)) |
| Peak memory, 4 models | one buffer per value | 29 to 68% less; equals the lower bound | lifetime-based memory planner ([writeup](https://github.com/nivedn/ForgeML/blob/main/docs/writeup.md)) |
| KV-cache memory holding tokens | 20 to 50% (contiguous) | 95% (paged) | simulator, with an independent Python model and mutation tests ([writeup](https://github.com/nivedn/ForgeML/blob/main/docs/kv-cache-writeup.md)) |
| 512×512×32 matmul on the simulated NPU | 233,188 cycles | 168,748 cycles | double buffering ([NPU benchmark](https://github.com/nivedn/ForgeML/blob/main/docs/npu-benchmark.md)) |
| Fused linear+ReLU Triton kernel, RTX 4090 | | 95 to 99% of measured bandwidth at decode shapes; 1.01 to 1.12× cuBLAS + ReLU | CUDA graphs, rotating weights, ceilings measured on the card ([GPU benchmark](https://github.com/nivedn/ForgeML/blob/main/docs/gpu-benchmark.md)) |
| That kernel inside vLLM (OPT-1.3B) | stock vLLM | same text on 361 of 384 tokens; no throughput gain | memory-bound decode predicted it ([serving writeup](https://github.com/nivedn/ForgeML/blob/main/docs/serving-writeup.md)) |

> The NPU is an invented machine and the KV-cache work is a simulation; nothing here ran on production hardware. The write-ups say what went wrong as well as what worked.

## Technical Stack

- **Compilers:** MLIR, LLVM, dialect design, lowering pipelines, tiling, fusion, vectorization, lit/FileCheck
- **GPU and inference:** Triton, CUDA, vLLM, PyTorch, ONNX, roofline analysis, benchmarking methodology
- **Languages and tools:** C++17, Python, CMake/Ninja, uv, pytest, GitHub Actions
- **Systems:** memory planning, KV-cache allocation, accelerator (NPU) modelling

## Seeking

Roles in ML compilers, inference performance and GPU systems (MLIR, Triton, CUDA, vLLM).

## Connect

[LinkedIn](https://www.linkedin.com/in/nivedn/)
