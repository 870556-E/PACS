#ifndef FILTERS_CPU_H
#define FILTERS_CPU_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

// Find the pixel position in the array
// Each colour channel has its own W * H section
inline size_t pixelIndex(int x, int y, int c, int width, int height) {
    return size_t(c) * width * height + size_t(y) * width + x;
}

// Splits the gaussianCpu function into the gaussianCpuThreads, which works row-by-row, and a wrapper gaussianCpu function
inline void gaussianCpuThreads(const unsigned char* input, unsigned char* output,
                                             int width, int height, int y0, int y1) {

    // The middle pixel has the largest weight
    const int weights[3][3] = {{1, 2, 1}, {2, 4, 2}, {1, 2, 1}};

    // Process R, G and B separately
    for (int c = 0; c < 3; c++) {
        for (int y = y0; y < y1; ++y) {
            for (int x = 0; x < width; ++x) {
                int sum = 0;

                // Go through the 3x3 area around the current pixel
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        // Keep the coordinates inside the image
                        // At the border, use the nearest available pixel
                        int xx = std::max(0, std::min(width - 1, x + dx));
                        int yy = std::max(0, std::min(height - 1, y + dy));

                        // Add the neighbour value multiplied by its weight
                        sum += weights[dy + 1][dx + 1] *
                               input[pixelIndex(xx, yy, c, width, height)];
                    }
                }

                // The weights add up to 16
                // Adding 8 before division rounds the result
                output[pixelIndex(x, y, c, width, height)] = (sum + 8) / 16;
            }
        }
    }
}

inline std::vector<unsigned char> gaussianCpu(const unsigned char* input, int width, int height) {
    // The output has the same size and three colour channels
    std::vector<unsigned char> output(size_t(width) * height * 3);
    gaussianCpuThreads(input, output.data(), width, height, 0, height);
    return output;
}

#endif