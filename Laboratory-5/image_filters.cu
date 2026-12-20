#define cimg_use_jpeg

#ifndef cimg_display
#define cimg_display 0
#endif

#include "CImg/CImg.h"
#include "filters_cpu.h"

#include <cuda_runtime.h>

#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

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

__global__ void blueLine(unsigned char* image, int width, int height,
                         int firstRow, int rows) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;

    // We only need threads for the pixels in the line
    if (i >= size_t(width) * rows) return;

    int x = i % width;
    int y = firstRow + i / width;

    // Set RGB to blue
    image[deviceIndex(x, y, 0, width, height)] = 0;
    image[deviceIndex(x, y, 1, width, height)] = 0;
    image[deviceIndex(x, y, 2, width, height)] = 255;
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

__global__ void gaussianShared(const unsigned char* input, unsigned char* output,
                                int width, int height) {
    extern __shared__ unsigned char tile[];

    // Add a one-pixel border on each side of the block
    int tileWidth = blockDim.x + 2;
    int tileHeight = blockDim.y + 2;

    int thread = threadIdx.y * blockDim.x + threadIdx.x;
    int threads = blockDim.x * blockDim.y;
    int c = blockIdx.z;

    // Threads work together to load the tile and its border
    // Some threads load more than one value
    for (int i = thread; i < tileWidth * tileHeight; i += threads) {
        int xx = edge(int(blockIdx.x * blockDim.x) + i % tileWidth - 1, width);
        int yy = edge(int(blockIdx.y * blockDim.y) + i / tileWidth - 1, height);

        tile[i] = input[deviceIndex(xx, yy, c, width, height)];
    }

    // Wait until the whole tile is ready
    __syncthreads();

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // This check must be after the barrier
    // Threads outside the image still help load the tile
    if (x >= width || y >= height) return;

    int sum = 0;

    // Read neighbours from shared memory instead of global memory
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int weight = (dx == 0 ? 2 : 1) * (dy == 0 ? 2 : 1);

            // Add 1 because the tile includes a border
            int index = (int(threadIdx.y) + 1 + dy) * tileWidth
                        + int(threadIdx.x) + 1 + dx;

            sum += weight * tile[index];
        }
    }

    output[deviceIndex(x, y, c, width, height)] = (sum + 8) / 16;
}

// Convert one RGB pixel to grey using the formula from the lab
__device__ unsigned char greyPixel(const unsigned char* rgb, size_t i,
                                    size_t pixels) {
    return (77 * rgb[i] + 150 * rgb[pixels + i] +
            29 * rgb[2 * pixels + i] + 128) >> 8;
}

__global__ void toGrey(const unsigned char* rgb, unsigned char* grey,
                       int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // The grey image has only one channel
    size_t i = size_t(y) * width + x;
    grey[i] = greyPixel(rgb, i, size_t(width) * height);
}

__global__ void sobelKernel(const unsigned char* input, unsigned char* output,
                            int width, int height, bool fused) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Masks for intensity changes along x and y
    const int kx[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
    const int ky[9] = {1, 2, 1, 0, 0, 0, -1, -2, -1};

    int gx = 0, gy = 0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            // Use the nearest pixel when a neighbour is outside the image
            size_t i = size_t(edge(y + dy, height)) * width
                       + edge(x + dx, width);

            // The fused version calculates grey values directly from RGB
            // The other version reads an already prepared grey image
            int value = fused
                ? greyPixel(input, i, size_t(width) * height)
                : input[i];

            int k = (dy + 1) * 3 + dx + 1;
            gx += kx[k] * value;
            gy += ky[k] * value;
        }
    }

    // Combine both gradients to get the edge strength
    float magnitude = sqrtf(float(gx * gx + gy * gy));

    // Round and clamp before storing the value in an unsigned char
    output[size_t(y) * width + x] = static_cast<unsigned char>(
        min(255, int(floorf(magnitude + 0.5f))));
}

// Select the filter version and launch its kernels
void launchFilter(int mode, const unsigned char* input, unsigned char* output,
                   unsigned char* grey, int width, int height, dim3 block) {
    // Round up so that the grid covers the whole image
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);

    if (mode == 0 || mode == 1) {
        // Gaussian processes all three colour channels separately
        grid.z = 3;

        if (mode == 0) {
            gaussianGlobal<<<grid, block>>>(input, output, width, height);
        } else {
            // One byte per tile pixel, including the border
            size_t sharedBytes = size_t(block.x + 2) * (block.y + 2);

            gaussianShared<<<grid, block, sharedBytes>>>(
                input, output, width, height);
        }

        CUDA_CHECK(cudaGetLastError());
    } else if (mode == 2) {
        // First prepare the grey image, then apply Sobel
        toGrey<<<grid, block>>>(input, grey, width, height);
        CUDA_CHECK(cudaGetLastError());

        sobelKernel<<<grid, block>>>(grey, output, width, height, false);
        CUDA_CHECK(cudaGetLastError());
    } else {
        // Do grey conversion and Sobel in a single kernel
        sobelKernel<<<grid, block>>>(input, output, width, height, true);
        CUDA_CHECK(cudaGetLastError());
    }
}

// Default settings can be changed through command-line arguments
struct Options {
    int x = 18, y = 42;
    int blockX = 16, blockY = 16;
    int runs = 20, repeat = 1;
    bool show = false, explicitPixel = false;
    std::string prefix = "result";
};

// Read a non-negative integer and reject extra text
int number(const char* text) {
    size_t used = 0;
    long long value = std::stoll(text, &used);

    if (used != std::string(text).size() || value < 0 || value > INT_MAX) {
        throw std::runtime_error("Expected a non-negative integer.");
    }

    return int(value);
}

void usage(const char* program) {
    std::cout << "Usage: " << program << " image.jpg [options]\n"
              << "  --pixel X Y      pixel checked before/after GPU copy\n"
              << "  --block X Y      block shape (default 16 16)\n"
              << "  --runs N         timed repetitions (default 20)\n"
              << "  --repeat N       tile image N times in both directions\n"
              << "  --prefix PATH    output prefix (default result)\n"
              << "  --show           display images (build with make GUI=1)\n";
}

Options parseOptions(int argc, char** argv) {
    Options options;

    // argv[1] is the image path, so options start at argv[2]
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--show") {
            options.show = true;
        } else if ((arg == "--pixel" || arg == "--block") && i + 2 < argc) {
            int a = number(argv[++i]);
            int b = number(argv[++i]);

            if (arg == "--pixel") {
                options.x = a;
                options.y = b;
                options.explicitPixel = true;
            } else {
                options.blockX = a;
                options.blockY = b;
            }
        } else if ((arg == "--runs" || arg == "--repeat" || arg == "--prefix")
                   && i + 1 < argc) {
            const char* value = argv[++i];

            if (arg == "--runs") {
                options.runs = number(value);
            } else if (arg == "--repeat") {
                options.repeat = number(value);
            } else {
                options.prefix = value;
            }
        } else {
            throw std::runtime_error("Unknown or incomplete option: " + arg);
        }
    }

    // These values cannot be zero
    if (!options.blockX || !options.blockY || !options.runs ||
        !options.repeat || options.prefix.empty()) {
        throw std::runtime_error(
            "Block sizes, runs, repeat and prefix must be non-empty/positive.");
    }

    return options;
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

void printPixel(const char* label, const unsigned char* image,
                int x, int y, int width, int height) {
    std::cout << label << " (" << x << ", " << y << "): R="
              << int(image[pixelIndex(x, y, 0, width, height)]) << " G="
              << int(image[pixelIndex(x, y, 1, width, height)]) << " B="
              << int(image[pixelIndex(x, y, 2, width, height)]) << '\n';
}

int main(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) == "--help") {
        usage(argv[0]);
        return argc < 2 ? 1 : 0;
    }

    try {
        // Start before loading the image to measure the whole program
        auto programStart = std::chrono::steady_clock::now();
        Options options = parseOptions(argc, argv);

#if cimg_display == 0
        if (options.show) {
            throw std::runtime_error(
                "For --show rebuild: make clean, then make GUI=1.");
        }
#endif

        CImg<unsigned char> loaded(argv[1]);

        // Accept grey, RGB and RGBA images
        if (loaded.is_empty() || loaded.depth() != 1 ||
            (loaded.spectrum() != 1 &&
             loaded.spectrum() != 3 &&
             loaded.spectrum() != 4)) {
            throw std::runtime_error(
                "Expected a non-empty 2D grey, RGB or RGBA image.");
        }

        // Check before multiplying the dimensions
        if (loaded.width() > INT_MAX / options.repeat ||
            loaded.height() > INT_MAX / options.repeat) {
            throw std::runtime_error("Repeated image dimensions are too large.");
        }

        int width = loaded.width() * options.repeat;
        int height = loaded.height() * options.repeat;
        CImg<unsigned char> image(width, height, 1, 3);

        // CImg stores the whole R plane, then G, then B
        // Modulo repeats the original image when a larger input is requested
        for (int c = 0; c < 3; ++c) {
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    // For a grey input, copy the same value to all RGB channels
                    // For RGBA, use RGB and skip the alpha channel
                    image(x, y, 0, c) = loaded(
                        x % loaded.width(),
                        y % loaded.height(),
                        0, loaded.spectrum() == 1 ? 0 : c);
                }
            }
        }

        // Adjust the default pixel if the image is very small
        if (!options.explicitPixel) {
            options.x = std::min(options.x, width - 1);
            options.y = std::min(options.y, height - 1);
        }

        // A pixel chosen by the user must be inside the image
        if (options.x >= width || options.y >= height) {
            throw std::runtime_error("Pixel outside the image.");
        }

        size_t pixels = size_t(width) * height;
        size_t rgbBytes = pixels * 3;

        cudaDeviceProp property{};
        int device = 0;

        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaGetDeviceProperties(&property, device));

        // Check the requested block against the GPU limits
        if (options.blockX > property.maxThreadsDim[0] ||
            options.blockY > property.maxThreadsDim[1] ||
            size_t(options.blockX) * options.blockY >
                size_t(property.maxThreadsPerBlock)) {
            throw std::runtime_error("Block exceeds GPU limits.");
        }

        dim3 block(options.blockX, options.blockY);
        size_t gridX = (size_t(width) + block.x - 1) / block.x;
        size_t gridY = (size_t(height) + block.y - 1) / block.y;

        // The shared version also needs space for the tile border
        if (gridX > size_t(property.maxGridSize[0]) ||
            gridY > size_t(property.maxGridSize[1]) ||
            size_t(block.x + 2) * (block.y + 2) >
                property.sharedMemPerBlock) {
            throw std::runtime_error("Grid or shared memory exceeds GPU limits.");
        }

        std::cout << "GPU: " << property.name << "\nImage: "
                  << width << 'x' << height
                  << ", block: " << block.x << 'x' << block.y
                  << ", runs: " << options.runs << '\n';

        unsigned char *dInput = nullptr, *dOutput = nullptr;

        // Keep separate input and output buffers on the GPU
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dInput), rgbBytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&dOutput), rgbBytes));

        // First check the copy to the GPU and back
        CUDA_CHECK(cudaMemcpy(
            dInput, image.data(), rgbBytes, cudaMemcpyHostToDevice));

        std::vector<unsigned char> roundTrip(rgbBytes);

        CUDA_CHECK(cudaMemcpy(
            roundTrip.data(), dInput, rgbBytes, cudaMemcpyDeviceToHost));

        printPixel("Before copy", image.data(),
                   options.x, options.y, width, height);
        printPixel("After copy ", roundTrip.data(),
                   options.x, options.y, width, height);

        bool allOk = compare(
            roundTrip.data(), image.data(), rgbBytes, "GPU round trip");

        // Draw a five-pixel-thick line through the middle
        // For a very short image, use only the available rows
        int lineRows = std::min(5, height);
        int firstRow = (height - lineRows) / 2;
        size_t lineBlocks = (size_t(width) * lineRows + 255) / 256;

        if (lineBlocks > size_t(property.maxGridSize[0])) {
            throw std::runtime_error("Line grid is too large.");
        }

        blueLine<<<unsigned(lineBlocks), 256>>>(
            dInput, width, height, firstRow, lineRows);
        CUDA_CHECK(cudaGetLastError());

        CImg<unsigned char> line(width, height, 1, 3);

        CUDA_CHECK(cudaMemcpy(
            line.data(), dInput, rgbBytes, cudaMemcpyDeviceToHost));

        // Draw the same line on the CPU to check the GPU result
        std::vector<unsigned char> lineReference(
            image.data(), image.data() + rgbBytes);

        for (int y = firstRow; y < firstRow + lineRows; ++y) {
            for (int x = 0; x < width; ++x) {
                lineReference[pixelIndex(x, y, 0, width, height)] = 0;
                lineReference[pixelIndex(x, y, 1, width, height)] = 0;
                lineReference[pixelIndex(x, y, 2, width, height)] = 255;
            }
        }

        allOk = compare(
            line.data(), lineReference.data(), rgbBytes, "Blue line") && allOk;

        line.save_bmp((options.prefix + "_line.bmp").c_str());

        // Restore the original image before running the filters
        CUDA_CHECK(cudaMemcpy(
            dInput, image.data(), rgbBytes, cudaMemcpyHostToDevice));

        // Calculate CPU results once and reuse them for both GPU versions
        auto cpuStart = std::chrono::steady_clock::now();
        auto gaussianReference = gaussianCpu(image.data(), width, height);
        double gaussianCpuMs = elapsedMs(cpuStart);

        cpuStart = std::chrono::steady_clock::now();
        auto sobelReference = sobelCpu(image.data(), width, height);
        double sobelCpuMs = elapsedMs(cpuStart);

        std::cout << "CPU Gaussian: " << gaussianCpuMs
                  << " ms\nCPU Sobel: " << sobelCpuMs << " ms\n";

        int memoryClock = 0, busWidth = 0;

        CUDA_CHECK(cudaDeviceGetAttribute(
            &memoryClock, cudaDevAttrMemoryClockRate, device));
        CUDA_CHECK(cudaDeviceGetAttribute(
            &busWidth, cudaDevAttrGlobalMemoryBusWidth, device));

        // Convert the clock from kHz to Hz and the bus width from bits to bytes
        double peakGBs = 2.0 * memoryClock * 1000.0 * (busWidth / 8.0) / 1e9;
        std::cout << "Theoretical memory bandwidth: " << peakGBs << " GB/s\n";

        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        const char* names[] = {
            "gaussian_global",
            "gaussian_shared",
            "sobel_two",
            "sobel_fused"
        };

        // CSV rows can be copied into a spreadsheet for the report
        std::cout
            << "CSV,filter,width,height,bx,by,runs,kernel_ms,h2d_ms,d2h_ms,"
               "pipeline_ms,pixels_per_second,min_GB_per_second,"
               "peak_percent,device_bytes,passed\n";

        for (int mode = 0; mode < 4; ++mode) {
            unsigned char* dGrey = nullptr;

            // Only the two-kernel Sobel version needs a grey buffer
            if (mode == 2) {
                CUDA_CHECK(cudaMalloc(
                    reinterpret_cast<void**>(&dGrey), pixels));
            }

            // Gaussian returns RGB, Sobel returns a single grey channel
            int channels = mode < 2 ? 3 : 1;
            size_t outputBytes = pixels * channels;
            CImg<unsigned char> result(width, height, 1, channels);

            // Run once before measuring
            launchFilter(
                mode, dInput, dOutput, dGrey, width, height, block);
            CUDA_CHECK(cudaDeviceSynchronize());

            // Measure several runs and calculate the average
            CUDA_CHECK(cudaEventRecord(start));

            for (int run = 0; run < options.runs; ++run) {
                launchFilter(
                    mode, dInput, dOutput, dGrey, width, height, block);
            }

            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));

            float totalKernelMs = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&totalKernelMs, start, stop));
            double kernelMs = totalKernelMs / options.runs;

            // Measure one full copy -> filter -> copy run using the CPU clock
            auto pipelineStart = std::chrono::steady_clock::now();

            // Measure the host-to-device copy separately with CUDA events
            CUDA_CHECK(cudaEventRecord(start));
            CUDA_CHECK(cudaMemcpy(
                dInput, image.data(), rgbBytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));

            float h2dMs = 0.0f, d2hMs = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&h2dMs, start, stop));

            launchFilter(
                mode, dInput, dOutput, dGrey, width, height, block);
            CUDA_CHECK(cudaDeviceSynchronize());

            // Copy only the output channels used by this filter
            CUDA_CHECK(cudaEventRecord(start));
            CUDA_CHECK(cudaMemcpy(
                result.data(), dOutput, outputBytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            CUDA_CHECK(cudaEventElapsedTime(&d2hMs, start, stop));

            double pipelineMs = elapsedMs(pipelineStart);

            // Select the matching CPU result
            const auto& reference = mode < 2
                ? gaussianReference
                : sobelReference;

            bool ok = compare(
                result.data(), reference.data(), outputBytes, names[mode]);

            // Keep any earlier failure even if this filter passes
            allOk = ok && allOk;

            // Count the minimum input and output traffic
            // Two-step Sobel also writes and reads the grey buffer
            size_t minimumBytes = rgbBytes + outputBytes
                                  + (mode == 2 ? 2 * pixels : 0);

            // Both RGB buffers stay allocated for all filter versions
            size_t allocatedBytes = 2 * rgbBytes
                                    + (mode == 2 ? pixels : 0);

            // Convert milliseconds to seconds for throughput calculations
            double seconds = std::max(kernelMs / 1000.0, 1e-12);
            double bandwidth = minimumBytes / seconds / 1e9;
            double peakPercent = peakGBs > 0
                ? 100.0 * bandwidth / peakGBs
                : 0.0;

            std::cout << std::setprecision(9)
                      << "CSV," << names[mode] << ','
                      << width << ',' << height << ','
                      << block.x << ',' << block.y << ','
                      << options.runs << ',' << kernelMs << ','
                      << h2dMs << ',' << d2hMs << ',' << pipelineMs << ','
                      << pixels / seconds << ',' << bandwidth << ','
                      << peakPercent << ',' << allocatedBytes << ','
                      << (ok ? 1 : 0) << '\n';

            // Save as BMP so compression does not change pixel values
            result.save_bmp(
                (options.prefix + "_" + names[mode] + ".bmp").c_str());

            if (dGrey) CUDA_CHECK(cudaFree(dGrey));
        }

        // Release the events and the main GPU buffers
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        CUDA_CHECK(cudaFree(dInput));
        CUDA_CHECK(cudaFree(dOutput));

        // Stop measuring before opening any windows
        std::cout << "Whole program without windows: "
                  << elapsedMs(programStart) << " ms\n"
                  << "Includes image loading, allocations, CPU checks, "
                     "all runs and saving.\n"
                  << (allOk ? "ALL CHECKS PASSED" : "CHECKS FAILED") << '\n';

#if cimg_display != 0
        if (options.show) {
            // Show each result next to the original image
            image.get_append(line, 'x').display("original | blue line");

            CImg<unsigned char> gaussian(
                (options.prefix + "_gaussian_shared.bmp").c_str());

            image.get_append(gaussian, 'x').display("original | Gaussian");

            CImg<unsigned char> sobel(
                (options.prefix + "_sobel_fused.bmp").c_str());

            // Both images need the same number of channels for get_append
            // Copy the grey Sobel result into all three RGB channels
            CImg<unsigned char> sobelRgb(width, height, 1, 3);

            for (int c = 0; c < 3; ++c) {
                std::copy(
                    sobel.data(),
                    sobel.data() + pixels,
                    sobelRgb.data() + c * pixels);
            }

            image.get_append(sobelRgb, 'x').display("original | Sobel");
        }
#endif

        return allOk ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}