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

inline std::vector<unsigned char> gaussianCpu(const unsigned char* input,
                                             int width, int height) {
    // The output has the same size and three colour channels
    std::vector<unsigned char> output(size_t(width) * height * 3);

    // The middle pixel has the largest weight
    const int weights[3][3] = {{1, 2, 1}, {2, 4, 2}, {1, 2, 1}};

    // Process R, G and B separately
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < height; ++y) {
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

    return output;
}

inline std::vector<unsigned char> sobelCpu(const unsigned char* input,
                                          int width, int height) {
    size_t pixels = size_t(width) * height;

    // Grey and output images need only one value per pixel
    std::vector<unsigned char> grey(pixels), output(pixels);

    // Convert RGB to grey using the formula from the lab
    for (size_t i = 0; i < pixels; ++i) {
        // The channel values are in three separate parts of the input array
        grey[i] = (77 * input[i] + 150 * input[pixels + i] +
                   29 * input[2 * pixels + i] + 128) >> 8;
    }

    // These masks measure changes along x and y
    const int kx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    const int ky[3][3] = {{1, 2, 1}, {0, 0, 0}, {-1, -2, -1}};

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            // Start both sums from zero for each pixel
            int gx = 0, gy = 0;

            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    // Handle image borders the same way as in Gaussian
                    int xx = std::max(0, std::min(width - 1, x + dx));
                    int yy = std::max(0, std::min(height - 1, y + dy));

                    int value = grey[size_t(yy) * width + xx];

                    // Use the same neighbour for both masks
                    gx += kx[dy + 1][dx + 1] * value;
                    gy += ky[dy + 1][dx + 1] * value;
                }
            }

            // Combine both gradients to get the edge strength
            float magnitude = std::sqrt(float(gx * gx + gy * gy));

            // Round the result and keep it within the 0-255 range
            output[size_t(y) * width + x] = static_cast<unsigned char>(
                std::min(255, int(std::floor(magnitude + 0.5f))));
        }
    }

    return output;
}

#endif