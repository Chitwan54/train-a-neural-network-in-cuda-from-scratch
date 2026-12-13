# Train a Neural Network in CUDA from Scratch

A two-layer MLP (`2 -> 64 -> 3`) written in raw CUDA C++ with no external ML or linear algebra libraries (no cuBLAS, cuDNN, or Thrust). It generates a three-class 2D spiral dataset, trains with full-batch SGD, renders the learned decision boundaries in ASCII, and benchmarks a GPU training step against a single-core CPU implementation.

Project page: [chitwan54.github.io/train-a-neural-network-in-cuda-from-scratch](https://chitwan54.github.io/train-a-neural-network-in-cuda-from-scratch/)

## Build & Run

Requires an NVIDIA GPU and the CUDA toolkit (`nvcc`).

```bash
make
./mlp
```

Or compile directly:

```bash
nvcc -O2 -std=c++17 src/main.cu -o mlp && ./mlp
```

## Project Structure

```text
src/
├── cuda_utils.cuh   # CUDA error checking and host/device memory transfers
├── kernels.cuh      # Forward, backward, loss, SGD, and accuracy CUDA kernels
├── mlp.cuh          # Spiral dataset generator, MLP/Workspace management, training & timing
└── main.cu          # Training loop, held-out evaluation, ASCII decision plot, CPU/GPU benchmark
```

## Model & Kernels

The network maps 2D coordinates `(x, y)` to 3 classes via `Linear(2, 64) -> ReLU -> Linear(64, 3) -> Softmax`, optimized with mean cross-entropy loss and full-batch SGD (`lr = 1.0`, `2000` epochs, `600` train / `300` test points).

| Kernel | Operation | Thread Mapping |
|---|---|---|
| `matmul_kernel` | Forward matrix multiply `A @ B` | 2D grid (`16x16`), 1 thread per output cell |
| `add_bias_kernel` | Row-wise bias broadcast `Z += b` | 2D grid (`16x16`), 1 thread per element |
| `relu_kernel` | In-place ReLU `max(0, Z)` | 1D grid (`256`), 1 thread per element |
| `softmax_rows_kernel` | Numerically stable row softmax | 1D grid (`128`), 1 thread per row |
| `cross_entropy_kernel` | Mean negative log-likelihood | 1D grid (`256`), shared-memory tree reduction + `atomicAdd` |
| `softmax_ce_grad_kernel` | Fused softmax + CE gradient `(P - y) / B` | 1D grid (`256`), 1 thread per element |
| `matmul_tn_kernel` | Weight gradients `A^T @ D` (`dW1`, `dW2`) | 2D grid (`16x16`), 1 thread per weight |
| `matmul_nt_kernel` | Activation gradient `D @ W^T` (`dH`) | 2D grid (`16x16`), 1 thread per element |
| `column_sum_kernel` | Bias gradients `sum_r D[r, c]` (`db1`, `db2`) | 1D grid (`128`), 1 thread per column |
| `relu_backward_kernel` | In-place ReLU gradient mask (`H > 0`) | 1D grid (`256`), 1 thread per element |
| `sgd_update_kernel` | Parameter update `param -= lr * grad` | 1D grid (`256`), 1 thread per parameter |
| `accuracy_kernel` | Argmax accuracy counter | 1D grid (`256`), 1 thread per row + `atomicAdd` |

## Performance Notes

Every matrix kernel uses a straightforward one-thread-per-output mapping with no shared-memory tiling. The timing harness compares GPU vs. single-core CPU at `600`, `12,000`, and `120,000` points. At large batch sizes, runtime is dominated by the four batch-reduction kernels (`dW1`, `db1`, `dW2`, `db2`), where only `3` to `192` threads each loop over the full batch while most SMs remain idle.
