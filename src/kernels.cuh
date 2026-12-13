#pragma once

#include <cmath>
#include <cuda_runtime.h>
#include "cuda_utils.cuh"

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    int col = threadIdx.x + blockDim.x * blockIdx.x;
    int row = threadIdx.y + blockDim.y * blockIdx.y;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

inline void launch_matmul(const float* A, const float* B, float* C, int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    matmul_kernel<<<grid, block>>>(A, B, C, M, N, K);
}

__global__ void add_bias_kernel(float* Z, const float* b, int rows, int cols) {
    int col = threadIdx.x + blockDim.x * blockIdx.x;
    int row = threadIdx.y + blockDim.y * blockIdx.y;

    if (row < rows && col < cols) {
        Z[row * cols + col] += b[col];
    }
}

inline void launch_add_bias(float* Z, const float* b, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return;
    dim3 block(16, 16);
    dim3 grid((cols + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
    add_bias_kernel<<<grid, block>>>(Z, b, rows, cols);
}

__global__ void relu_kernel(float* Z, int n) {
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < n) {
        Z[i] = fmaxf(0.0f, Z[i]);
    }
}

inline void launch_relu(float* Z, int n) {
    if (n <= 0) return;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    relu_kernel<<<blocks, threads>>>(Z, n);
}

__global__ void softmax_rows_kernel(const float* logits, float* probs, int rows, int cols) {
    int r = threadIdx.x + blockDim.x * blockIdx.x;
    if (r >= rows) return;

    const float* row_in = logits + r * cols;
    float* row_out = probs + r * cols;

    float max_val = row_in[0];
    for (int c = 1; c < cols; ++c) {
        max_val = fmaxf(max_val, row_in[c]);
    }

    float sum = 0.0f;
    for (int c = 0; c < cols; ++c) {
        float val = expf(row_in[c] - max_val);
        row_out[c] = val;
        sum += val;
    }

    for (int c = 0; c < cols; ++c) {
        row_out[c] /= sum;
    }
}

inline void launch_softmax_rows(const float* logits, float* probs, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return;
    int threads = 128;
    int blocks = (rows + threads - 1) / threads;
    softmax_rows_kernel<<<blocks, threads>>>(logits, probs, rows, cols);
}

__global__ void cross_entropy_kernel(const float* probs, const int* labels, int rows, int cols, float* total) {
    __shared__ float sdata[256];

    int r = threadIdx.x + blockDim.x * blockIdx.x;
    float loss = 0.0f;
    if (r < rows) {
        loss = -logf(fmaxf(probs[r * cols + labels[r]], 1e-12f));
    }
    sdata[threadIdx.x] = loss;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(total, sdata[0]);
    }
}

inline float cross_entropy_loss(const float* probs, const int* labels, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return 0.0f;

    float* d_total = nullptr;
    if (report_cuda_error(cudaMalloc(&d_total, sizeof(float)), "cudaMalloc(d_total)")) {
        return 0.0f;
    }
    if (report_cuda_error(cudaMemset(d_total, 0, sizeof(float)), "cudaMemset(d_total)")) {
        cudaFree(d_total);
        return 0.0f;
    }

    int threads = 256;
    int blocks = (rows + threads - 1) / threads;
    cross_entropy_kernel<<<blocks, threads>>>(probs, labels, rows, cols, d_total);

    float total = 0.0f;
    cudaError_t err = cudaMemcpy(&total, d_total, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_total);
    if (report_cuda_error(err, "cudaMemcpy D2H(total)")) {
        return 0.0f;
    }
    return total / rows;
}

__global__ void softmax_ce_grad_kernel(const float* P, const int* labels, float* dZ, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        int r = idx / cols;
        int c = idx % cols;
        float target = (c == labels[r]) ? 1.0f : 0.0f;
        dZ[idx] = (P[idx] - target) / (float)rows;
    }
}

inline void launch_softmax_ce_grad(const float* P, const int* labels, float* dZ, int rows, int cols) {
    int n = rows * cols;
    if (n <= 0) return;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    softmax_ce_grad_kernel<<<blocks, threads>>>(P, labels, dZ, rows, cols);
}

// C = A^T @ D, where A is (R x I), D is (R x J), and C is (I x J).
__global__ void matmul_tn_kernel(const float* A, const float* D, float* C, int R, int I, int J) {
    int col = threadIdx.x + blockDim.x * blockIdx.x;
    int row = threadIdx.y + blockDim.y * blockIdx.y;

    if (row < I && col < J) {
        float sum = 0.0f;
        for (int k = 0; k < R; ++k) {
            sum += A[k * I + row] * D[k * J + col];
        }
        C[row * J + col] = sum;
    }
}

inline void launch_matmul_tn(const float* A, const float* D, float* C, int R, int I, int J) {
    if (R <= 0 || I <= 0 || J <= 0) return;
    dim3 block(16, 16);
    dim3 grid((J + block.x - 1) / block.x, (I + block.y - 1) / block.y);
    matmul_tn_kernel<<<grid, block>>>(A, D, C, R, I, J);
}

// C = D @ W^T, where D is (R x J), W is (I x J), and C is (R x I).
__global__ void matmul_nt_kernel(const float* D, const float* W, float* C, int R, int J, int I) {
    int col = threadIdx.x + blockDim.x * blockIdx.x;
    int row = threadIdx.y + blockDim.y * blockIdx.y;

    if (row < R && col < I) {
        float sum = 0.0f;
        for (int k = 0; k < J; ++k) {
            sum += D[row * J + k] * W[col * J + k];
        }
        C[row * I + col] = sum;
    }
}

inline void launch_matmul_nt(const float* D, const float* W, float* C, int R, int J, int I) {
    if (R <= 0 || J <= 0 || I <= 0) return;
    dim3 block(16, 16);
    dim3 grid((I + block.x - 1) / block.x, (R + block.y - 1) / block.y);
    matmul_nt_kernel<<<grid, block>>>(D, W, C, R, J, I);
}

__global__ void column_sum_kernel(const float* D, float* out, int rows, int cols) {
    int c = threadIdx.x + blockDim.x * blockIdx.x;
    if (c < cols) {
        float sum = 0.0f;
        for (int i = 0; i < rows; ++i) {
            sum += D[i * cols + c];
        }
        out[c] = sum;
    }
}

inline void launch_column_sum(const float* D, float* out, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return;
    int threads = 128;
    int blocks = (cols + threads - 1) / threads;
    column_sum_kernel<<<blocks, threads>>>(D, out, rows, cols);
}

__global__ void relu_backward_kernel(float* dH, const float* H, int n) {
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < n) {
        dH[i] = H[i] > 0.0f ? dH[i] : 0.0f;
    }
}

inline void launch_relu_backward(float* dH, const float* H, int n) {
    if (n <= 0) return;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    relu_backward_kernel<<<blocks, threads>>>(dH, H, n);
}

__global__ void sgd_update_kernel(float* param, const float* grad, float lr, int n) {
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < n) {
        param[i] -= lr * grad[i];
    }
}

inline void launch_sgd_update(float* param, const float* grad, float lr, int n) {
    if (n <= 0) return;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    sgd_update_kernel<<<blocks, threads>>>(param, grad, lr, n);
}

__global__ void accuracy_kernel(const float* probs, const int* labels, int rows, int cols, int* correct) {
    int r = threadIdx.x + blockDim.x * blockIdx.x;
    if (r >= rows) return;

    const float* row = probs + r * cols;
    int best = 0;
    float best_val = row[0];
    for (int c = 1; c < cols; ++c) {
        if (row[c] > best_val) {
            best_val = row[c];
            best = c;
        }
    }

    if (best == labels[r]) {
        atomicAdd(correct, 1);
    }
}

inline float accuracy(const float* probs, const int* labels, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return 0.0f;

    int* d_correct = nullptr;
    if (report_cuda_error(cudaMalloc(&d_correct, sizeof(int)), "cudaMalloc(d_correct)")) {
        return 0.0f;
    }
    if (report_cuda_error(cudaMemset(d_correct, 0, sizeof(int)), "cudaMemset(d_correct)")) {
        cudaFree(d_correct);
        return 0.0f;
    }

    int threads = 256;
    int blocks = (rows + threads - 1) / threads;
    accuracy_kernel<<<blocks, threads>>>(probs, labels, rows, cols, d_correct);

    int correct = 0;
    cudaError_t err = cudaMemcpy(&correct, d_correct, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_correct);
    if (report_cuda_error(err, "cudaMemcpy D2H(correct)")) {
        return 0.0f;
    }
    return (float)correct / rows;
}
