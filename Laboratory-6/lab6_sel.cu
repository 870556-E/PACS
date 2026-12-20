/// SELECTION PART OF THE 6th SESSION TASKS. DO NOT COMPILE ALONE. MADE IN A DIFFERENT FILE TO SIMPLIFY THE EDITING ///

#include <atomic>
#include <thread>
#include <vector>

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


int N = 1000; // Global value of N makes handling it easier than passing an argument to the worker functions
std::atomic<int> next_image{0}; // shared work queue: the index of the next image to process

void gpu_worker(int device, const unsigned char* in, unsigned char* out, int width, int height, size_t size) {
  CUDA_CHECK(cudaSetDevice(device)); // from now on, this thread's CUDA calls go to `device`
  dim3 block(16,16);
  
  /* allocate device buffers, create streams */
  char *dev_in[2]; // Device buffer for the input
  char *dev_out[2]; // Device buffer for the output
  cudaStream_t stream_array[2]; // To be more efficient, implements two streams with their own I/O buffers

  for (int k = 0; k < 2; k++) {
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dev_in[k]), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dev_out[k]), bytes));
    CUDA_CHECK(cudaStreamCreate(&stream_array[k]));
  }

  int st_i = 0; // Stream index, so that each image will be copied to a different one
  for (int i = next_image++; i < N; i = next_image++) {
    /* copy image i to the device, launch the kernel, copy the result back */
    
    // The "in" vector contains pointers to all elements, so it needs to be offset by the size of the specific image (i*size)
    // This will select the proper destination.
    CUDA_CHECK(cudaMemcpyAsync(dev_in[st_i], in + i * size, size, cudaMemcpyHostToDevice, stream_array[k]));
    launchGaussian(dev_in[st_i], dev_out[st_i], width, height, block, stream_array[st_i]);
    CUDA_CHECK(cudaMemcpyAsync(out + i * size, dev_out[st_i], size, cudaMemcpyDeviceToHost, stream_array[k]));
  }

  if (st_i == 0){
    st_i = 1;
  }
  else{
    st_i = 0;
  }

  /* free everything */
  for (int k = 0; k < 2; k++){
    CUDA_CHECK(cudaStreamSynchronize(stream_array[k]));
    CUDA_CHECK(cudaStreamDestroy(stream_array[k]));
    CUDA_CHECK(cudaFree(dev_in[k]));
    CUDA_CHECK(cudaFree(dev_out[k]));
  }
}

void cpu_worker(const unsigned char* in, unsigned char* out, int width, int height, size_t size) {
  for (int i = next_image++; i < N; i = next_image++) {
    /* filter image i with T threads */
    auto result = gaussianCpu(in + i * size, width, height);
    std::memcpy(out + i * size, result.data(), size);
  }
}

int main(int argc, char *argv[]) {
  /* load and replicate the images */

  // Loading the image //
  CImg<unsigned char> image(argv[1]);
  
  // Extracting relevant values //
  int w = image.width();
  int h = image.height();
  size_t size = w * h * 3; // Size in bytes of the fully colored image
  // Assigns in and out pointers //
  unsigned char *in = nullptr, *out = nullptr;
  CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&in),  size_t(N) * bytes));
  CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&out), size_t(N) * bytes));

  // Copies the image N times (1000 as described by the script)
  for (int i = 0; i < N; i++){
    std::memcpy(in + size_t(i) * size, image.data(), size);
  }

  std::thread a(gpu_worker, 0, in, out, w, h, size);
  std::thread b(cpu_worker, in, out, w, h, size);          // or a second gpu_worker(1, ...)
  // std::thread b(gpu_worker, 1, in, out, w, h, size); // Uses a second gpu_worker instead
  
  a.join();
  b.join();

  ///// !!!!!ALWAYS REMEMBER TO FREE PINNED MEMORY!!!!! /////
  CUDA_CHECK(cudaFreeHost(in));
  CUDA_CHECK(cudaFreeHost(out));
}