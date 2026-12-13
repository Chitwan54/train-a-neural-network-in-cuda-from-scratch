#pragma once

#include <cmath>
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
#include "cuda_utils.cuh"
#include "kernels.cuh"

inline float lcg_uniform(unsigned* state) {
    *state = *state * 1664525u + 1013904223u;
    return (*state >> 8) / 16777216.0f;
}

inline float lcg_normal(unsigned* state) {
    float u1 = lcg_uniform(state);
    float u2 = lcg_uniform(state);
    return sqrtf(-2.0f * logf(u1 + 1e-7f)) * cosf(6.2831853f * u2);
}

inline void make_spiral(float* X, int* y, int points_per_class, int classes, float noise, unsigned seed) {
    unsigned state = seed;
    for (int c = 0; c < classes; ++c) {
        for (int i = 0; i < points_per_class; ++i) {
            int k = c * points_per_class + i;
            float r = points_per_class > 1 ? (float)i / (float)(points_per_class - 1) : 0.0f;
            float t = 4.0f * c + 4.0f * r + noise * lcg_normal(&state);
            X[2 * k] = r * sinf(t);
            X[2 * k + 1] = r * cosf(t);
            y[k] = c;
        }
    }
}

struct MLP {
    int in_dim, hidden, out_dim;
    float *W1, *b1, *W2, *b2;
};

inline MLP init_mlp(int in_dim, int hidden, int out_dim, unsigned seed) {
    MLP m = {in_dim, hidden, out_dim, nullptr, nullptr, nullptr, nullptr};
    unsigned state = seed;

    std::vector<float> h_W1((size_t)in_dim * hidden);
    std::vector<float> h_W2((size_t)hidden * out_dim);

    float scale1 = sqrtf(6.0f / (float)in_dim);
    for (int i = 0; i < in_dim * hidden; ++i) {
        h_W1[i] = (2.0f * lcg_uniform(&state) - 1.0f) * scale1;
    }

    float scale2 = sqrtf(6.0f / (float)hidden);
    for (int i = 0; i < hidden * out_dim; ++i) {
        h_W2[i] = (2.0f * lcg_uniform(&state) - 1.0f) * scale2;
    }

    std::vector<float> h_b1(hidden, 0.0f);
    std::vector<float> h_b2(out_dim, 0.0f);

    m.W1 = device_upload(h_W1.data(), in_dim * hidden);
    m.b1 = device_upload(h_b1.data(), hidden);
    m.W2 = device_upload(h_W2.data(), hidden * out_dim);
    m.b2 = device_upload(h_b2.data(), out_dim);
    return m;
}

inline void free_mlp(MLP& m) {
    cudaFree(m.W1);
    cudaFree(m.b1);
    cudaFree(m.W2);
    cudaFree(m.b2);
    m.W1 = m.b1 = m.W2 = m.b2 = nullptr;
}

struct Workspace {
    int batch;
    float *H, *P;
    float *dZ2, *dH;
    float *dW1, *db1, *dW2, *db2;
};

inline Workspace alloc_workspace(const MLP& m, int batch) {
    Workspace w = {batch, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};

    auto alloc_zero = [](float** ptr, size_t bytes, const char* name) {
        if (report_cuda_error(cudaMalloc(ptr, bytes), name) == 0) {
            report_cuda_error(cudaMemset(*ptr, 0, bytes), name);
        }
    };

    size_t H_bytes   = (size_t)batch * m.hidden * sizeof(float);
    size_t P_bytes   = (size_t)batch * m.out_dim * sizeof(float);
    size_t dW1_bytes = (size_t)m.in_dim * m.hidden * sizeof(float);
    size_t dW2_bytes = (size_t)m.hidden * m.out_dim * sizeof(float);
    size_t db1_bytes = (size_t)m.hidden * sizeof(float);
    size_t db2_bytes = (size_t)m.out_dim * sizeof(float);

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

inline void free_workspace(Workspace& w) {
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

inline void forward_mlp(const MLP& m, const float* X, int batch, Workspace& w) {
    launch_matmul(X, m.W1, w.H, batch, m.hidden, m.in_dim);
    launch_add_bias(w.H, m.b1, batch, m.hidden);
    launch_relu(w.H, batch * m.hidden);

    // Reuse dZ2 as scratch storage for pre-softmax logits before backward runs.
    launch_matmul(w.H, m.W2, w.dZ2, batch, m.out_dim, m.hidden);
    launch_add_bias(w.dZ2, m.b2, batch, m.out_dim);
    launch_softmax_rows(w.dZ2, w.P, batch, m.out_dim);
}

inline void backward_mlp(const MLP& m, const float* X, const int* labels, int batch, Workspace& w) {
    launch_softmax_ce_grad(w.P, labels, w.dZ2, batch, m.out_dim);

    launch_matmul_tn(w.H, w.dZ2, w.dW2, batch, m.hidden, m.out_dim);
    launch_column_sum(w.dZ2, w.db2, batch, m.out_dim);

    launch_matmul_nt(w.dZ2, m.W2, w.dH, batch, m.out_dim, m.hidden);
    launch_relu_backward(w.dH, w.H, batch * m.hidden);

    launch_matmul_tn(X, w.dH, w.dW1, batch, m.in_dim, m.hidden);
    launch_column_sum(w.dH, w.db1, batch, m.hidden);
}

inline float train_step(MLP& m, Workspace& w, const float* X, const int* labels, int batch, float lr) {
    forward_mlp(m, X, batch, w);
    float loss = cross_entropy_loss(w.P, labels, batch, m.out_dim);
    backward_mlp(m, X, labels, batch, w);

    launch_sgd_update(m.W1, w.dW1, lr, m.in_dim * m.hidden);
    launch_sgd_update(m.b1, w.db1, lr, m.hidden);
    launch_sgd_update(m.W2, w.dW2, lr, m.hidden * m.out_dim);
    launch_sgd_update(m.b2, w.db2, lr, m.out_dim);
    return loss;
}

inline float train_mlp(MLP& m, Workspace& w, const float* X, const int* labels,
                       int batch, float lr, int epochs, int print_every) {
    if (epochs <= 0) return 0.0f;

    float loss = 0.0f;
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        loss = train_step(m, w, X, labels, batch, lr);
        if (epoch == 1 || (print_every > 0 && epoch % print_every == 0)) {
            printf("epoch %5d  loss %.4f\n", epoch, loss);
        }
    }
    return loss;
}

inline float time_train_step_ms(MLP& m, Workspace& w, const float* X, const int* labels,
                                int batch, float lr, int reps) {
    if (reps <= 0) return 0.0f;

    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);

    train_step(m, w, X, labels, batch, lr);

    cudaEventRecord(start);
    for (int i = 0; i < reps; ++i) {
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
