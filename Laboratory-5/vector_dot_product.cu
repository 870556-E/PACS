#include "cuda_check.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

__global__ void dotProduct(const float* a, const float* b, double* partial,
                           size_t n) {
    // Each thread stores its sum in shared memory
    extern __shared__ double sums[];

    unsigned int t = threadIdx.x;
    size_t i = size_t(blockIdx.x) * blockDim.x + t;

    // This is the total number of threads in the grid
    size_t step = size_t(blockDim.x) * gridDim.x;
    double sum = 0.0;

    // A thread can process more than one pair of elements
    for (; i < n; i += step) {
        sum += double(a[i]) * double(b[i]);
    }

    sums[t] = sum;

    // Wait until all threads have stored their sums
    __syncthreads();

    // Add values in pairs until one sum is left for the block
    for (unsigned int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (t < offset) sums[t] += sums[t + offset];

        // Finish this step before starting the next one
        __syncthreads();
    }

    // Only the first thread writes the result of this block
    if (t == 0) partial[blockIdx.x] = sums[0];
}

__global__ void sumPartial(const double* input, double* output, size_t n) {
    extern __shared__ double sums[];

    unsigned int t = threadIdx.x;
    size_t i = size_t(blockIdx.x) * blockDim.x + t;

    // Threads outside the input range contribute zero
    sums[t] = i < n ? input[i] : 0.0;
    __syncthreads();

    // Reduce the values in shared memory like in the first kernel
    for (unsigned int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (t < offset) sums[t] += sums[t + offset];
        __syncthreads();
    }

    if (t == 0) output[blockIdx.x] = sums[0];
}

double* runDotProduct(const float* a, const float* b, double* first,
                      double* second, size_t n, unsigned int blocks) {
    // The reduction uses a block size that is a power of two
    const unsigned int threads = 256;

    // First calculate one partial sum per block
    dotProduct<<<blocks, threads, threads * sizeof(double)>>>(
        a, b, first, n);
    CUDA_CHECK(cudaGetLastError());

    size_t count = blocks;

    // Keep reducing the block sums until only one value remains
    while (count > 1) {
        unsigned int next = (count + threads - 1) / threads;

        sumPartial<<<next, threads, threads * sizeof(double)>>>(
            first, second, count);
        CUDA_CHECK(cudaGetLastError());

        // The output of this step becomes the input of the next one
        std::swap(first, second);
        count = next;
    }

    // Return the device pointer containing the final result
    return first;
}

int main(int argc, char** argv) {
    try {
        // Use this size if no argument is given
        size_t n = 1u << 20;

        if (argc > 2 || (argc == 2 && std::string(argv[1]) == "--help")) {
            std::cout << "Usage: " << argv[0] << " [number_of_elements]\n";
            return argc > 2 ? 1 : 0;
        }

        // Read the array size from the command line
        if (argc == 2) {
            std::string text = argv[1];
            size_t used = 0;
            unsigned long long parsed = std::stoull(text, &used);

            // Reject invalid sizes and text left after the number
            if (used != text.size() || text.empty() || text[0] == '-' ||
                parsed == 0 || parsed > std::numeric_limits<int>::max()) {
                throw std::runtime_error("Use a size between 1 and INT_MAX.");
            }

            n = size_t(parsed);
        }

        // These arrays are stored in host memory
        std::vector<float> a(n), b(n);

        // Use both positive and negative values for the test
        for (size_t i = 0; i < n; ++i) {
            a[i] = (int(i % 101) - 50) * 0.25f;
            b[i] = (int(i % 67) - 33) * 0.5f;
        }

        // Calculate a CPU result to check the GPU result later
        auto cpuStart = std::chrono::steady_clock::now();
        double reference = 0.0;

        for (size_t i = 0; i < n; ++i) {
            reference += double(a[i]) * double(b[i]);
        }

        double cpuMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - cpuStart).count();

        // Round up the block count and limit it for large arrays
        // The first kernel can handle extra elements using its loop
        unsigned int blocks = unsigned(
            std::min<size_t>((n + 255) / 256, 4096));

        float *dA = nullptr, *dB = nullptr;
        double *dFirst = nullptr, *dSecond = nullptr;

        // Allocate space for the input arrays on the GPU
        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&dA), n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&dB), n * sizeof(float)));

        // Two buffers let us reduce sums without overwriting the input
        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&dFirst), blocks * sizeof(double)));
        CUDA_CHECK(cudaMalloc(
            reinterpret_cast<void**>(&dSecond), blocks * sizeof(double)));

        // Copy both input arrays from the CPU to the GPU
        CUDA_CHECK(cudaMemcpy(
            dA, a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(
            dB, b.data(), n * sizeof(float), cudaMemcpyHostToDevice));

        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        // Run once before measuring to warm up
        runDotProduct(dA, dB, dFirst, dSecond, n, blocks);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Measure the kernels without the input and output copies
        CUDA_CHECK(cudaEventRecord(start));

        double* resultPointer = runDotProduct(
            dA, dB, dFirst, dSecond, n, blocks);

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float gpuMs = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&gpuMs, start, stop));

        // Copy only the final sum back to the CPU
        double result = 0.0;
        CUDA_CHECK(cudaMemcpy(
            &result, resultPointer, sizeof(double), cudaMemcpyDeviceToHost));

        // Allow a small difference because the addition order can change
        double error = std::abs(result - reference);
        bool ok = error <= 1e-10 * std::max(1.0, std::abs(reference));

        std::cout << std::setprecision(12)
                  << "Elements: " << n
                  << "\nCPU: " << reference
                  << "\nGPU: " << result
                  << "\nAbsolute error: " << error
                  << "\nCPU time: " << cpuMs
                  << " ms\nGPU kernels: " << gpuMs
                  << " ms\n" << (ok ? "PASSED" : "FAILED") << '\n';

        // Release the events and all device buffers
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        CUDA_CHECK(cudaFree(dA));
        CUDA_CHECK(cudaFree(dB));
        CUDA_CHECK(cudaFree(dFirst));
        CUDA_CHECK(cudaFree(dSecond));

        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}