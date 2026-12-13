"""
Train a Neural Network in CUDA from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - report_cuda_error
#include <cstdio>
#include <cuda_runtime.h>
#include <iostream>
#include <string>

int report_cuda_error(cudaError_t err, const char* what) {
    // TODO: return 0 on cudaSuccess; otherwise print
    // "CUDA error in <what>: <cudaGetErrorString(err)>" to stderr and return 1

    // If there's no error return 0
    if (err == cudaSuccess) return 0;

    // If there's error print the error message and return 1
    std::string message = cudaGetErrorString(err);
    std::cerr << "CUDA error in " << what << ": " << message << "\n";

    return 1;
}

# Step 2 - device_upload
#include <cuda_runtime.h>
#include <iostream>
#include <string>

float* device_upload(const float* host, int n) {
    // 1. Allocate memory to GPU
    float *device = nullptr;
    size_t bytes = n * sizeof(float);
    cudaError_t err = cudaMalloc(&device, bytes);

    // 1.1 Call the error function
    int error_code = report_cuda_error(err, "Allocating Memory");
    if (error_code == 1) return {};

    // 2. Copy the host array into device
    err = cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice);

    // 2.1 Call the error function
    error_code = report_cuda_error(err, "Copying Memory");
    if (error_code == 1) return {};

    return device;
}

int* device_upload(const int* host, int n) {
    // 1. Allocate memory to GPU
    int *device = nullptr;
    size_t bytes = n * sizeof(int);
    cudaError_t err = cudaMalloc(&device, bytes);

    // 1.1 Call the error function
    int error_code = report_cuda_error(err, "Allocating Memory");
    if (error_code == 1) return {};

    // 2. Copy the host array into device
    err = cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice);

    // 2.1 Call the error function
    error_code = report_cuda_error(err, "Copying Memory");
    if (error_code == 1) return {};

    return device;
}

void device_download(float* host, const float* dev, int n) {
    size_t bytes = n * sizeof(n);
    cudaError_t err = cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost);

    // Call the error function
    int error_code = report_cuda_error(err, "Device Download");
    if (error_code == 1) return;
}

# Step 3 - make_spiral
#include <cmath>

float lcg_uniform(unsigned* state) {
    *state = *state * 1664525u + 1013904223;
    return (*state >> 8) / 16777216.0f;
}

float lcg_normal(unsigned* state) {
    // TODO: Box-Muller from two lcg_uniform draws (u1 first, then u2)
    float u1 = lcg_uniform(state), u2 = lcg_uniform(state);
    float result = sqrtf(-2.0f * logf(u1 + 1e-7f)) * cosf(6.2831853f * u2);
    return result;
}

void make_spiral(float* X, int* y, int points_per_class, int classes, float noise, unsigned seed) {
    unsigned state = seed;
    for (int c = 0 ; c < classes ; c++) {
        for (int i = 0 ; i < points_per_class ; i++) {
            int k = c * points_per_class + i;
            float r = (float)i / (float)(points_per_class - 1);
            float t = 4.0f * c + 4.0f * r + noise * lcg_normal(&state);
            X[2 * k] = r * sinf(t);
            X[2 * k + 1] = r * cosf(t);
            y[k] = c;

        }
    }
    return ;
}

# Step 4 - matmul_kernel
#include <cuda_runtime.h>

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    int col = threadIdx.x + blockDim.x * blockIdx.x;
    int row = threadIdx.y + blockDim.y * blockIdx.y;

    if (row < M && col < N) {
        float sum = 0.0f;
        int index = row * N + col;
        for (int i = 0 ; i < K ; i++) {
            sum += A[row * K + i] * B[i * N + col];
        }
        C[index] = sum;
    }
}

void launch_matmul(const float* A, const float* B, float* C, int M, int N, int K) {
    // Allocate GPU Memory
    size_t bytes_A = M * K * sizeof(float), bytes_B = K * N * sizeof(float), bytes_C = M * N * sizeof(float);
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    cudaError_t err = cudaMalloc(&d_A, bytes_A);
    if (err != cudaSuccess) return;
    err = cudaMalloc(&d_B, bytes_B);
    if (err != cudaSuccess) {
        cudaFree(d_A);
        return;
    }
    err = cudaMalloc(&d_C, bytes_C);
    if (err != cudaSuccess) {
        cudaFree(d_A);
        cudaFree(d_B);
        return;
    }

    // Copy A and B to d_A and d_B on device
    err = cudaMemcpy(d_A, A, bytes_A, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        return;
    }
    err = cudaMemcpy(d_B, B, bytes_B, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        return;
    }

    // Launch the kernel
    dim3 blockSize(16, 16);
    dim3 gridSize(N + blockSize.x - 1 / blockSize.x, M + blockSize.y - 1 / blockSize.y);
    matmul_kernel<<<gridSize, blockSize>>>(d_A, d_B, d_C, M, N, K);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        return;
    }

    // Copy the output back to CPU (host)
    cudaMemcpy(C, d_C, bytes_C, cudaMemcpyDeviceToHost);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        return;
    }

    // Free Cuda Memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return;
}

# Step 5 - add_bias_kernel
#include <cuda_runtime.h>

__global__ void add_bias_kernel(float* Z, const float* b, int rows, int cols) {
    // 1. Compute indexes
    int row = threadIdx.y + blockDim.y * blockIdx.y;
    int col = threadIdx.x + blockDim.x * blockIdx.x;

    // 2. Write inplace
    if (row < rows && col < cols) {
        Z[row * cols + col] = Z[row * cols + col] + b[col];
    }
}

void launch_add_bias(float* Z, const float* b, int rows, int cols) {
    // 1. Allocate Memory
    size_t bytes_Z = rows * cols * sizeof(float), bytes_b = cols * sizeof(float);
    float *d_Z = nullptr, *d_b = nullptr;

    cudaError_t err = cudaMalloc(&d_Z, bytes_Z);
    if (err != cudaSuccess) return;
    err = cudaMalloc(&d_b, bytes_b);
    if (err != cudaSuccess) {
        cudaFree(d_Z);
        return;
    }

    // 2. Copy Memory to GPU 
    err = cudaMemcpy(d_Z, Z, bytes_Z, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_Z);
        cudaFree(d_b);
        return ;
    }
    err = cudaMemcpy(d_b, b, bytes_b, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_Z);
        cudaFree(d_b);
        return;
    }

    // 3. Launch the kernel 
    dim3 blockSize(16, 16);
    dim3 gridSize((cols + blockSize.x - 1) / blockSize.x, (rows + blockSize.y - 1) / blockSize.y);
    add_bias_kernel<<<gridSize, blockSize>>>(d_Z, d_b, rows, cols);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFree(d_Z);
        cudaFree(d_b);
        return;
    }

    // 4. Copy memory back to host
    cudaMemcpy(Z, d_Z, bytes_Z, cudaMemcpyDeviceToHost);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFree(d_Z);
        cudaFree(d_b);
        return;
    }

    cudaFree(d_Z);
    cudaFree(d_b);
    
    return;
}

# Step 6 - relu_kernel
#include <cuda_runtime.h>

__global__ void relu_kernel(float* Z, int n) {
    int i = threadIdx.x + blockDim.x * blockIdx.x;

    if (i < n) { 
        Z[i] = max(0.0f, Z[i]);
    }
}

void launch_relu(float* Z, int n) {
    // 1. Allocate GPU Memory
    size_t bytes = n * sizeof(float);
    float *d_Z = nullptr;
    cudaMalloc(&d_Z, bytes);

    //2. Copy Memory
    cudaMemcpy(d_Z, Z, bytes, cudaMemcpyHostToDevice);

    //3. Launch Kernel
    int threadSize = 256;
    int blockSize = (n + threadSize - 1) / threadSize;
    relu_kernel<<<blockSize, threadSize>>>(d_Z, n);

    //4. Copy Output back to memory
    cudaMemcpy(Z, d_Z, bytes, cudaMemcpyDeviceToHost);

    //5. Free the memory
    cudaFree(d_Z);
}

# Step 7 - softmax_rows_kernel
#include <cuda_runtime.h>
#include <math.h>

__global__ void softmax_rows_kernel(const float* logits, float* probs, int rows, int cols) {
    int r = threadIdx.x + blockDim.x * blockIdx.x;
    if (r >= rows) return;

    const float* row_in = logits + r * cols;
    float* row_out = probs + r * cols;

    // 1. Max for numerical stability
    float max_val = row_in[0];
    for (int c = 1; c < cols; c++) {
        max_val = fmaxf(max_val, row_in[c]);
    }

    // 2. Exp and sum
    float sum = 0.0f;
    for (int c = 0; c < cols; c++) {
        float val = expf(row_in[c] - max_val);
        row_out[c] = val;
        sum += val;
    }

    // 3. Normalize
    for (int c = 0; c < cols; c++) {
        row_out[c] /= sum;
    }
}

void launch_softmax_rows(const float* logits, float* probs, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return;

    size_t bytes = (size_t)rows * cols * sizeof(float);
    float *d_logits = nullptr, *d_probs = nullptr;

    if (cudaMalloc(&d_logits, bytes) != cudaSuccess) return;
    if (cudaMalloc(&d_probs, bytes) != cudaSuccess) { cudaFree(d_logits); return; }

    cudaMemcpy(d_logits, logits, bytes, cudaMemcpyHostToDevice);

    int blockSize = 128;
    int gridSize = (rows + blockSize - 1) / blockSize;
    softmax_rows_kernel<<<gridSize, blockSize>>>(d_logits, d_probs, rows, cols);

    if (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess) {
        cudaMemcpy(probs, d_probs, bytes, cudaMemcpyDeviceToHost);
    }

    cudaFree(d_logits);
    cudaFree(d_probs);
}

# Step 8 - cross_entropy_kernel
#include <cmath>
#include <cuda_runtime.h>

__global__ void cross_entropy_kernel(const float* probs, const int* labels, int rows, int cols, float* total) {
    __shared__ float sdata[256];

    int r = threadIdx.x + blockDim.x * blockIdx.x;
    float loss = 0.0f;
    
    if (r < rows) {
        loss = -logf(fmaxf(probs[r * cols + labels[r]], 1e-12f));
    }
    sdata[threadIdx.x] = loss;
    __syncthreads();

    // Shared memory tree reduction
    for (int s = blockDim.x / 2 ; s > 0; s >>=1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(total, sdata[0]);
    }
}

float cross_entropy_loss(const float* probs, const int* labels, int rows, int cols) {
    float *d_probs = nullptr;
    int *d_labels = nullptr; 
    float *d_total = nullptr;

    size_t bytes = rows * cols * sizeof(float);
    size_t label_bytes = rows * sizeof(int);

    // Allocate GPU Memory
    cudaError_t err = cudaMalloc(&d_probs, bytes);
    if (err != cudaSuccess) return 0.0f;

    err = cudaMalloc(&d_labels, label_bytes);
    if (err != cudaSuccess) {
        cudaFree(d_probs);
        return 0.0f;
    }
    
    err = cudaMalloc(&d_total, sizeof(float));
    if (err != cudaSuccess) {
        cudaFree(d_probs);
        cudaFree(d_labels);
        return 0.0f;
    }

    err = cudaMemset(d_total, 0, sizeof(float));
    report_cuda_error(err, "Setting total to 0");

    // Copy arrays to GPU memory
    err = cudaMemcpy(d_probs, probs, bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_probs);
        cudaFree(d_labels);
        cudaFree(d_total);
        return 0.0f;
    }
    err = cudaMemcpy(d_labels, labels, label_bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_probs);
        cudaFree(d_labels);
        cudaFree(d_total);
        return 0.0f;
    }

    // Launch the kernel
    int threadSize = 256;
    int blockSize = (rows + threadSize - 1) / threadSize;

    cross_entropy_kernel<<<blockSize, threadSize>>>(d_probs, d_labels, rows, cols, d_total);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        cudaFree(d_probs);
        cudaFree(d_labels);
        cudaFree(d_total);
        return 0.0f;
    }

    // Copy the output back to host memory
    float total = 0.0f;
    err = cudaMemcpy(&total, d_total, sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_probs); cudaFree(d_labels); cudaFree(d_total);
    if (err != cudaSuccess) {
        return 0.0f;
    }

    return total / rows;
}

# Step 9 - init_mlp
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

struct MLP {
    int in_dim, hidden, out_dim;
    float *W1, *b1, *W2, *b2;   // device pointers
};

MLP init_mlp(int in_dim, int hidden, int out_dim, unsigned seed) {
    MLP m = {in_dim, hidden, out_dim, nullptr, nullptr, nullptr, nullptr};
    // TODO: one generator seeded with `seed`; W1 then W2, (2u - 1) * sqrt(6 / fan_in); zero biases;
    m.in_dim = in_dim; m.hidden = hidden; m.out_dim = out_dim;
    unsigned state = seed;
    
    std::vector<float>h_W1(in_dim * hidden);
    std::vector<float>h_W2(hidden * out_dim);

    for (int i = 0 ; i < in_dim * hidden ; i++) {
        h_W1[i] = (2 * lcg_uniform(&state) - 1.0f) * (sqrt(6.0f / in_dim));
    }

    for (int i = 0 ; i < hidden * out_dim ; i++) {
        h_W2[i] = (2 * lcg_uniform(&state) - 1) * (sqrt(6.0f / hidden));
    }

    std::vector<float>h_b1(hidden, 0.0f);
    std::vector<float>h_b2(out_dim, 0.0f);

    // upload all four with device_upload
    m.W1 = device_upload(h_W1.data(), in_dim * hidden);
    m.W2 = device_upload(h_W2.data(), hidden * out_dim);
    m.b1 = device_upload(h_b1.data(), hidden);
    m.b2 = device_upload(h_b2.data(), out_dim);

    return m;
}

void free_mlp(MLP& m) {
    // TODO: cudaFree the four arrays, set them to nullptr
    cudaFree(m.W1);
    cudaFree(m.W2);
    cudaFree(m.b1);
    cudaFree(m.b2);

    m.W1 = nullptr, m.W2 = nullptr, m.b1 = nullptr, m.b2 = nullptr;
}

# Step 10 - alloc_workspace
#include <cuda_runtime.h>

struct Workspace {
    int batch;
    float *H, *P;                    // forward: hidden activations, probabilities
    float *dZ2, *dH;                 // backward: gradients w.r.t. logits and hidden
    float *dW1, *db1, *dW2, *db2;    // parameter gradients
};

Workspace alloc_workspace(const MLP& m, int batch) {
    Workspace w = {batch, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};

    size_t H_bytes   = (size_t)batch * m.hidden * sizeof(float);
    size_t P_bytes   = (size_t)batch * m.out_dim * sizeof(float);
    size_t dW1_bytes = (size_t)m.in_dim * m.hidden * sizeof(float);
    size_t dW2_bytes = (size_t)m.hidden * m.out_dim * sizeof(float);
    size_t db1_bytes = (size_t)m.hidden * sizeof(float);
    size_t db2_bytes = (size_t)m.out_dim * sizeof(float);

    auto alloc_zero = [](float** ptr, size_t bytes, const char* name) {
        if (report_cuda_error(cudaMalloc(ptr, bytes), name) == 0) {
            report_cuda_error(cudaMemset(*ptr, 0, bytes), name);
        }
    };

    alloc_zero(&w.H,   H_bytes,   "H");
    alloc_zero(&w.dH,  H_bytes,   "dH");
    alloc_zero(&w.P,   P_bytes,   "P");
    alloc_zero(&w.dZ2, P_bytes,   "dZ2");
    alloc_zero(&w.dW1, dW1_bytes, "dW1");
    alloc_zero(&w.dW2, dW2_bytes, "dW2");
    alloc_zero(&w.db1, db1_bytes, "db1");
    alloc_zero(&w.db2, db2_bytes, "db2");

    return w;
}

void free_workspace(Workspace& w) {
    cudaFree(w.H);
    cudaFree(w.P);
    cudaFree(w.dZ2);
    cudaFree(w.dH);
    cudaFree(w.dW1);
    cudaFree(w.db1);
    cudaFree(w.dW2);
    cudaFree(w.db2);

    w.H = w.P = w.dZ2 = w.dH = w.dW1 = w.db1 = w.dW2 = w.db2 = nullptr;
}

# Step 11 - forward_mlp
void forward_mlp(const MLP& m, const float* X, int batch, Workspace& w) {
    // TODO: H = relu(X @ W1 + b1); P = softmax(H @ W2 + b2), using the earlier launchers

    // 1. Layer 1: ReLu(X @ W1 + b1)
    launch_matmul(X, m.W1, w.H, batch, m.hidden, m.in_dim);
    launch_add_bias(w.H, m.b1, batch, m.hidden);
    launch_relu(w.H, batch * m.hidden);

    // 2. Layer 2: Softmax(H @ W2 + b2)
    launch_matmul(w.H, m.W2, w.dZ2, batch, m.out_dim, m.hidden);
    launch_add_bias(w.dZ2, m.b2, batch, m.out_dim);
    launch_softmax_rows(w.dZ2, w.P, batch, m.out_dim);
}

# Step 12 - softmax_ce_grad_kernel
#include <cuda_runtime.h>

__global__ void softmax_ce_grad_kernel(const float* P, const int* labels, float* dZ, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < rows * cols) {
        int r = idx / cols;   // e.g. 5 / 3 = 1
        int c = idx % cols;   // e.g. 5 % 3 = 2
        float y_one_hot = (c == labels[r]) ? 1.0f : 0.0f;
        dZ[idx] = (P[idx] - y_one_hot) / (float)rows;
    }
}

void launch_softmax_ce_grad(const float* P, const int* labels, float* dZ, int rows, int cols) {
    int n = rows * cols;
    if (n <= 0) return;

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    softmax_ce_grad_kernel<<<blocks, threads>>>(P, labels, dZ, rows, cols);
}

# Step 13 - matmul_tn_kernel
#include <cuda_runtime.h>

__global__ void matmul_tn_kernel(const float* A, const float* D, float* C, int R, int I, int J) {
    // TODO: C[i][j] = sum_r A[r][i] * D[r][j]; j from x, i from y, guard
    int col = threadIdx.x + blockDim.x * blockIdx.x;
    int row = threadIdx.y + blockDim.y * blockIdx.y;

    if (row < I && col < J) {
        float sum = 0.0f;
        for (int k = 0 ; k < R ; k++) {
            sum += A[k * I + row] * D[k * J + col];
        }
        C[row * J + col] = sum;
    }
    
}

void launch_matmul_tn(const float* A, const float* D, float* C, int R, int I, int J) {
    dim3 blockSize(16, 16);
    dim3 gridSize((J + blockSize.x - 1) / blockSize.x, (I + blockSize.y - 1) / blockSize.y);
    matmul_tn_kernel<<<gridSize, blockSize>>>(A, D, C, R, I, J);
}

# Step 14 - matmul_nt_kernel
#include <cuda_runtime.h>

__global__ void matmul_nt_kernel(const float* D, const float* W, float* C, int R, int J, int I) {
    int cols = threadIdx.x + blockDim.x * blockIdx.x;
    int rows = threadIdx.y + blockDim.y * blockIdx.y;

    // D = R X J ; W = I X J ; 
    // C = D @ W^T -> (R X J) @ (J X I) -> R X I

    if (rows < R && cols < I) {
        float sum = 0.0f;
        for (int k = 0 ; k < J ; k++) {
            sum += D[rows * J + k] * W[cols * J + k];
        }
        C[rows * I + cols] = sum;
    }
}

void launch_matmul_nt(const float* D, const float* W, float* C, int R, int J, int I) {
    // TODO: 16 x 16 blocks covering I columns and R rows
    dim3 blockSize(16, 16);
    dim3 gridSize((I + blockSize.x - 1) / blockSize.x, (R + blockSize.y - 1) / blockSize.y);
    matmul_nt_kernel<<<gridSize, blockSize>>>(D, W, C, R, J, I);

}

# Step 15 - column_sum_kernel
__global__ void column_sum_kernel(const float* D, float* out, int rows, int cols) {
    // TODO: thread c sums column c over all rows
    int c = threadIdx.x + blockDim.x * blockIdx.x;
    
    if (c < cols) {
        float sum = 0.0f;
        for (int i = 0 ; i < rows ; i++) {
            sum += D[i * cols + c];
        }
        out[c] = sum;
    }
}

void launch_column_sum(const float* D, float* out, int rows, int cols) {
    // TODO: 128 threads per block, one per column
    int threadSize = 128;
    int blockSize = cols + threadSize - 1 / threadSize;
    column_sum_kernel<<<threadSize, blockSize>>>(D, out, rows, cols);
}

# Step 16 - relu_backward_kernel
#include <cuda_runtime.h>

__global__ void relu_backward_kernel(float* dH, const float* H, int n) {
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < n) {
        dH[i] = H[i] > 0.0f ? dH[i] : 0.0f;
    }
}

void launch_relu_backward(float* dH, const float* H, int n) {
    if (n <= 0) return;

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    relu_backward_kernel<<<blocks, threads>>>(dH, H, n);
}

# Step 17 - backward_mlp
void backward_mlp(const MLP& m, const float* X, const int* labels, int batch, Workspace& w) {
    // TODO: dZ2; dW2 = H^T dZ2; db2 = colsum(dZ2); dH = dZ2 W2^T; relu mask; dW1 = X^T dH; db1 = colsum(dH)
    
    // 1. Update dZ2
    launch_softmax_ce_grad(w.P, labels, w.dZ2, batch, m.out_dim);

    // 2. Compute the change in W2 and B2
    launch_matmul_tn(w.H, w.dZ2, w.dW2, batch, m.hidden, m.out_dim);
    launch_column_sum(w.dZ2, w.db2, batch, m.out_dim);

    // 3. Propogate the error to layer H
    launch_matmul_nt(w.dZ2, m.W2, w.dH, batch, m.out_dim, m.hidden);

    // 4. Compute the ReLu Mask
    launch_relu_backward(w.dH, w.H, batch * m.hidden);

    // 5. Compute the change in W1 and B1
    launch_matmul_tn(X, w.dH, w.dW1, batch, m.in_dim, m.hidden);
    launch_column_sum(w.dH, w.db1, batch, m.hidden);
    
}

# Step 18 - sgd_update_kernel
#include <cuda_runtime.h>

__global__ void sgd_update_kernel(float* param, const float* grad, float lr, int n) {
    // TODO: param[i] -= lr * grad[i]
    int i = threadIdx.x + blockDim.x * blockIdx.x;

    if (i < n) {
        param[i] -= lr * grad[i];
    }
}

void launch_sgd_update(float* param, const float* grad, float lr, int n) {
    int threadSize = 256;
    int blockSize = (n + threadSize - 1) / threadSize;
    sgd_update_kernel<<<blockSize, threadSize>>>(param, grad, lr, n);
}

# Step 19 - train_step
float train_step(MLP& m, Workspace& w, const float* X, const int* labels, int batch, float lr) {
    // TODO: forward_mlp, cross_entropy_loss (returned), backward_mlp, launch_sgd_update on all four parameters
    
    // 1. Launch the forward pass
    forward_mlp(m, X, batch, w);

    // 2. Compute the loss after the forward pass
    float loss = cross_entropy_loss(w.P, labels, batch, m.out_dim);

    // 3. Launch the backward pass
    backward_mlp(m, X, labels, batch, w);

    // 4. Update weights using SGD
    launch_sgd_update(m.W1, w.dW1, lr, m.in_dim * m.hidden);
    launch_sgd_update(m.b1, w.db1, lr, m.hidden);

    launch_sgd_update(m.W2, w.dW2, lr, m.hidden * m.out_dim);
    launch_sgd_update(m.b2, w.db2, lr, m.out_dim);
    
    return loss;
}

# Step 20 - train_mlp
#include <cstdio>

float train_mlp(MLP& m, Workspace& w, const float* X, const int* labels, int batch, float lr, int epochs, int print_every) {
    // TODO: epochs calls to train_step; print "epoch %5d  loss %.4f\n" at epoch 1 and every print_every
    if (epochs <= 0) {
        return 0.0f;
    }
    float loss = 0.0f;
    for (int i = 0 ; i < epochs ; i++) {
        loss = train_step(m, w, X, labels, batch, lr);
        
        if (i + 1 == 1 || print_every % (i+1) == 0) {
            printf("epoch %5d loss %.4f\n", i, loss);
        }
    }
    return loss;
}

# Step 21 - accuracy_kernel
#include <cuda_runtime.h>

__global__ void accuracy_kernel(const float* probs, const int* labels, int rows, int cols, int* correct) {
    int r = threadIdx.x + blockDim.x * blockIdx.x;
    if (r >= rows) return;

    const float* row = probs + r * cols;
    int best = 0;
    float best_val = row[0];
    for (int c = 1; c < cols; c++) {
        if (row[c] > best_val) {
            best_val = row[c];
            best = c;
        }
    }

    if (best == labels[r]) {
        atomicAdd(correct, 1);
    }
}

float accuracy(const float* probs, const int* labels, int rows, int cols) {
    if (rows <= 0 || cols <= 0) return 0.0f;

    int* d_correct = nullptr;
    size_t bytes = sizeof(int);
    cudaError_t err = cudaMalloc(&d_correct, bytes);
    if (report_cuda_error(err, "Allocating memory for correct counter")) return 0.0f;

    err = cudaMemset(d_correct, 0, bytes);
    if (report_cuda_error(err, "Zeroing correct counter")) {
        cudaFree(d_correct);
        return 0.0f;
    }

    int threads = 256;
    int blocks = (rows + threads - 1) / threads;
    accuracy_kernel<<<blocks, threads>>>(probs, labels, rows, cols, d_correct);

    int correct = 0;
    err = cudaMemcpy(&correct, d_correct, bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_correct);
    if (report_cuda_error(err, "Copying correct counter to CPU")) return 0.0f;

    return (float)correct / rows;
}

# Step 22 - time_train_step_ms
#include <cuda_runtime.h>

float time_train_step_ms(MLP& m, Workspace& w, const float* X, const int* labels, int batch, float lr, int reps) {
    if (reps <= 0) return 0.0f;

    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);

    // Warmup (untimed)
    train_step(m, w, X, labels, batch, lr);

    cudaEventRecord(start);
    for (int i = 0; i < reps; i++) {
        train_step(m, w, X, labels, batch, lr);
    }
    cudaEventRecord(end);
    cudaEventSynchronize(end);

    float milliseconds = 0.0f;
    cudaEventElapsedTime(&milliseconds, start, end);

    cudaEventDestroy(start);
    cudaEventDestroy(end);

    return milliseconds / reps;
}

