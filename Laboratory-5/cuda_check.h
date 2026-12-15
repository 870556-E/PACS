#ifndef CUDA_CHECK_H
#define CUDA_CHECK_H

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

// Show which call failed and where it happened.
inline void checkCuda(cudaError_t error, const char* call, int line) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(call) + " (line " +
                                 std::to_string(line) + "): " +
                                 cudaGetErrorString(error));
    }
}

#define CUDA_CHECK(call) checkCuda((call), #call, __LINE__)

#endif