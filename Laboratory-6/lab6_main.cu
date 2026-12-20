#define cimg_use_jpeg

#ifndef cimg_display
#define cimg_display 0
#endif

#include "CImg/CImg.h"
#include "filters_cpu_lab6.h"

#include <cuda_runtime.h>

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <atomic>
#include <thread>
#include <vector>
#include <cstring>
#include <cmath>

using cimg_library::CImg;


#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess) {                                             \
            throw std::runtime_error(                                          \
                std::string("CUDA error at ") + __FILE__ + ":" +               \
                std::to_string(__LINE__) + " (" #call "): " +                  \
                cudaGetErrorString(err_));                                     \
        }                                                                      \
    } while (0)


// Each colour channel takes a separate width * height part of the array
__device__ size_t deviceIndex(int x, int y, int c, int width, int height) {
    return size_t(c) * width * height + size_t(y) * width + x;
}

// Keep the coordinate inside the image
__device__ int edge(int position, int limit) {
    return min(max(position, 0), limit - 1);
}

__global__ void gaussianGlobal(const unsigned char* input, unsigned char* output,
                                int width, int height) {
    // One thread handles one pixel in one colour channel
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.z;

    // The grid can be slightly larger than the image
    if (x >= width || y >= height) return;

    int sum = 0;

    // Read the 3x3 area directly from global memory
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            // This gives the weights 1,2,1 / 2,4,2 / 1,2,1
            int weight = (dx == 0 ? 2 : 1) * (dy == 0 ? 2 : 1);

            sum += weight * input[deviceIndex(
                edge(x + dx, width),
                edge(y + dy, height),
                c, width, height)];
        }
    }

    // Divide by the sum of weights and round the result
    output[deviceIndex(x, y, c, width, height)] = (sum + 8) / 16;
}

void launchGaussian(const unsigned char* input, unsigned char* output, int width, int height, dim3 block, cudaStream_t stream = 0) {
    // Round up so that the grid covers the whole image
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);
    // Gaussian processes all three colour channels separately
    grid.z = 3;

    gaussianGlobal<<<grid, block, 0, stream>>>(input, output, width, height);

    CUDA_CHECK(cudaGetLastError());
}

// Return the time since start in milliseconds
double elapsedMs(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}

// Compare every byte, not just a few selected pixels
bool compare(const unsigned char* actual, const unsigned char* expected,
             size_t bytes, const std::string& label) {
    size_t mismatches = 0, first = bytes;

    for (size_t i = 0; i < bytes; ++i) {
        if (actual[i] != expected[i]) {
            if (first == bytes) first = i;
            ++mismatches;
        }
    }

    std::cout << label << ": " << (mismatches == 0 ? "PASSED" : "FAILED")
              << " (different bytes: " << mismatches << ")\n";

    // Print the first difference to make debugging easier
    if (mismatches) {
        std::cout << "First difference at " << first << ": GPU="
                  << int(actual[first]) << ", CPU="
                  << int(expected[first]) << '\n';
    }

    return mismatches == 0;
}

///// LAB6 PROPER STARTS HERE. THIS HANDLES THE SELECTION /////

int N = 1000; // Global value of N makes handling it easier than passing an argument to the worker functions
int n_devA = 500; // Number of images to be processed by the device A in static allocation.
std::atomic<int> next_image{0}; // shared work queue: the index of the next image to process

// Global variables to measure the metrics
double time_gpu;
int img_gpu = 0;
double time_cpu;
int img_cpu = 0;
// In case two GPUs are used instead of GPU+CPU
// double time_gpu[2];
// int img_gpu[2] = {0, 0};


void gpu_worker(int device, const unsigned char* in, unsigned char* out, int width, int height, size_t size) {

  CUDA_CHECK(cudaSetDevice(device)); // from now on, this thread's CUDA calls go to `device`
  dim3 block(16,16);
  
  /* allocate device buffers, create streams */
  unsigned char* dev_in[2]; // Device buffer for the input
  unsigned char* dev_out[2]; // Device buffer for the output
  cudaStream_t stream_array[2]; // To be more efficient, implements two streams with their own I/O buffers

  for (int k = 0; k < 2; k++) {
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dev_in[k]), size));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dev_out[k]), size));
    CUDA_CHECK(cudaStreamCreate(&stream_array[k]));
  }

  auto t0_gpu = std::chrono::steady_clock::now();

  int st_i = 0; // Stream index, so that each image will be copied to a different one
  for (int i = next_image++; i < N; i = next_image++) { // Dynamic allocation
//   for (int i = 0; i < n_devA; i++) { // Static allocation with GPU+CPU
  // Static allocation with two GPUs //
  // int min_i = device == 0 ? 0 : n_devA;
  // int max_i = device == 0 ? n_devA : N;
  // for (int i = min_i; i < max_i; i++) {

    /* copy image i to the device, launch the kernel, copy the result back */
    CUDA_CHECK(cudaStreamSynchronize(stream_array[st_i])); // Prevents the GPU from taking images before it's done with the previous one
    // The "in" vector is a buffer with all the images, so it needs to be offset by the size of the specific image (i*size)
    CUDA_CHECK(cudaMemcpyAsync(dev_in[st_i], in + i * size, size, cudaMemcpyHostToDevice, stream_array[st_i]));
    launchGaussian(dev_in[st_i], dev_out[st_i], width, height, block, stream_array[st_i]);
    CUDA_CHECK(cudaMemcpyAsync(out + i * size, dev_out[st_i], size, cudaMemcpyDeviceToHost, stream_array[st_i]));
    if (st_i == 0){
        st_i = 1;
    }
    else{
        st_i = 0;
    }
    img_gpu++;
    // img_gpu[device]++; //For two GPUs
  }
  CUDA_CHECK(cudaStreamSynchronize(stream_array[0]));
  CUDA_CHECK(cudaStreamSynchronize(stream_array[1]));
  time_gpu = elapsedMs(t0_gpu);
//   time_gpu[device] = elapsedMs(t0_gpu); // For two GPUs instead of GPU+CPU

  /* free everything */
  for (int k = 0; k < 2; k++){
    CUDA_CHECK(cudaStreamDestroy(stream_array[k]));
    CUDA_CHECK(cudaFree(dev_in[k]));
    CUDA_CHECK(cudaFree(dev_out[k]));
  }
}

void cpu_worker(const unsigned char* in, unsigned char* out, int width, int height, size_t size) {

  int T = 4;
  auto t0_cpu = std::chrono::steady_clock::now();

  std::vector<std::thread> pool;
  for (int i = next_image++; i < N; i = next_image++) { // Dynamic allocation
//   for (int i = n_devA; i < N; i++) { // Static allocation

    /* filter image i with T threads */
    pool.clear();
    for(int t = 0; t < T; t++){
        int y0 = height * t / T;
        int y1 = height * (t + 1) / T;
        pool.emplace_back(gaussianCpuThreads, in + i * size, out + i * size, width, height, y0, y1);
    }
    for (auto& th : pool) th.join();
    // Legacy lines from the T=1 implementation
    // auto result = gaussianCpu(in + i * size, width, height);
    // std::memcpy(out + i * size, result.data(), size);
    img_cpu++;
  }

  time_cpu = elapsedMs(t0_cpu);
}

int main(int argc, char *argv[]) {
  /* load and replicate the images */
  if (argc > 2){
    n_devA = std::stoi(argv[2]); // If provided, reads the static allocation to device 1 from the command line
  }
  // Loading the image //
  CImg<unsigned char> image(argv[1]);
  
  // Extracting relevant values //
  int w = image.width();
  int h = image.height();
  size_t size = size_t(w) * h * 3; // Size in bytes of the fully colored image
  // Assigns in and out pointers //
  unsigned char *in = nullptr, *out = nullptr;
  CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&in),  size_t(N) * size, cudaHostAllocPortable)); // If regular cudaMallocHost was used, when using two GPUs the second one wouldn't get pinned memory.
  CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&out), size_t(N) * size, cudaHostAllocPortable));

  // Copies the image N times (1000 as described by the script)
  for (int i = 0; i < N; i++){
    std::memcpy(in + size_t(i) * size, image.data(), size);
  }

  auto t0 = std::chrono::steady_clock::now();

  std::thread a(gpu_worker, 0, in, out, w, h, size);
  std::thread b(cpu_worker, in, out, w, h, size);          // or a second gpu_worker(1, ...)
//   std::thread b(gpu_worker, 1, in, out, w, h, size); // Uses two gpu_workers instead
  
  a.join();
  b.join();

  double t_total_ms = elapsedMs(t0);

  double throughput = N / (t_total_ms/1000); // Throughput in images/second
  double mb_s = (double(N) * size / (1024 * 1024)) / (t_total_ms/1000); // Throughput in MiB/second
  double imb = std::abs(time_gpu - time_cpu) / std::max(time_gpu, time_cpu); // The absolute value of the difference is the same as t_max - t_min
//   double imb = std::abs(time_gpu[0] - time_gpu[1]) / std::max(time_gpu[0], time_gpu[1]); // Implementation for two GPUs

  std::cout<<"Total runtime: "<< t_total_ms << " miliseconds\n";
  std::cout<<"Throughput: "<< throughput << " images per second\n";
  std::cout<<"Throughput: "<< mb_s << " MiB per second\n";
  std::cout<<"Images processed by device A: " << img_gpu << '\n';
  std::cout<<"Images processed by device B: " << img_cpu << '\n';
  // Implementation for two GPUs
  // std::cout<<"Images processed by device A: " << img_gpu[0] << '\n';
  // std::cout<<"Images processed by device B: " << img_gpu[1] << '\n';
  std::cout<<"Time taken by device A: "<< time_gpu << " miliseconds\n";
  std::cout<<"Time taken by device B: "<< time_cpu << " miliseconds\n";
  // Implementation for two GPUs
  // std::cout<<"Time taken by device A: "<< time_gpu[0] << " miliseconds\n";
  // std::cout<<"Time taken by device B: "<< time_gpu[1] << " miliseconds\n";
  std::cout<<"Imbalance: "<< imb << '\n';

  // Saves one of the image outputs, as demanded by the script
  CImg<unsigned char> result(out, w, h, 1, 3);
  result.save_bmp("output.bmp");

  ///// !!!!!ALWAYS REMEMBER TO FREE PINNED MEMORY!!!!! /////
  CUDA_CHECK(cudaFreeHost(in));
  CUDA_CHECK(cudaFreeHost(out));
}