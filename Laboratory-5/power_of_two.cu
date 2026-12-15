#include <cuda_runtime.h>
#include <iostream>

__global__ void power_of_two_kernel(const float* input, float* output, int n) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < n){
        float tmp = input[idx];
        output[idx] = tmp * tmp;
    }
}

int main() {
    const int n = 1024;
    float h_input[n];
    float h_output[n];

    for (int i = 0; i < n; ++i) {
        h_input[i] = static_cast<float>(i + 1);
    }

    float* d_input = nullptr;
    float* d_output = nullptr;

    // First argument is a pointer to memory location, second one is the reserved size.
    // In this problem, it's the size of a float multiplied by the number of floats.
    cudaError_t err = cudaMalloc(&d_input, sizeof(float) * n);
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc d_input failed: " << cudaGetErrorString(err) << std::endl;
        return 1;
    }

    err = cudaMalloc(&d_output, sizeof(float) * n);
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc d_output failed: " << cudaGetErrorString(err) << std::endl;
        return 1;
    }

    err = cudaMemcpy(&d_input, &h_input, sizeof(float) * n, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::cerr << "cudaMemcpy host->device failed: " << cudaGetErrorString(err) << std::endl;
        return 1;
    }

    const int threads_per_block = 128; // Recommended to start by 128 or 256, and to only input multiples of 32
    const int blocks = (n + threads_per_block - 1) / threads_per_block; // Ensures that the amount of blocks will be an integer

    // To the right of threads_per_block are the arguments of the kernel. They need to be device-space pointers (not host-space ones)
    power_of_two_kernel<<< blocks, threads_per_block >>>(d_input, d_output, n); // d_input and d_output already have the data from the host inputs.

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "Kernel launch failed: " << cudaGetErrorString(err) << std::endl;
        return 1;
    }

    err = cudaMemcpy(h_output, d_output, sizeof(float) * n, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        std::cerr << "cudaMemcpy device->host failed: " << cudaGetErrorString(err) << std::endl;
        return 1;
    }

    std::cout << "Input[42] = " << h_input[42] << " -> Output[42] = " << h_output[42] << " -> " << (h_input[42] * h_input[42] == h_output[42] ? "PASSED" : "FAILED") << std::endl;
    cudaFree(d_input);
    cudaFree(d_output);
    return 0;
}
