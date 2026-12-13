#pragma once

#include <cstdio>
#include <cuda_runtime.h>

inline int report_cuda_error(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return 0;
    fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(err));
    return 1;
}

inline float* device_upload(const float* host, int n) {
    float* device = nullptr;
    size_t bytes = (size_t)n * sizeof(float);
    if (report_cuda_error(cudaMalloc(&device, bytes), "cudaMalloc(float)")) {
        return nullptr;
    }
    if (report_cuda_error(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D(float)")) {
        cudaFree(device);
        return nullptr;
    }
    return device;
}

inline int* device_upload(const int* host, int n) {
    int* device = nullptr;
    size_t bytes = (size_t)n * sizeof(int);
    if (report_cuda_error(cudaMalloc(&device, bytes), "cudaMalloc(int)")) {
        return nullptr;
    }
    if (report_cuda_error(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D(int)")) {
        cudaFree(device);
        return nullptr;
    }
    return device;
}

inline void device_download(float* host, const float* dev, int n) {
    size_t bytes = (size_t)n * sizeof(float);
    report_cuda_error(cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H(float)");
}
