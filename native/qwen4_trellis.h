#pragma once

#include <cstdint>

// A tail-biting row has 128 bits in little-endian bit order and one scale
// byte. The oldest bit of the circular window is the book index's MSB.
// Caller verifies k (4..14), 2^(k+1) centroids, 128 biases and 17 row bytes.
inline void rq4_trellis_decode(const std::uint8_t *row, const float *bias,
                               const float *book, int k, float *out) {
    const float scale = static_cast<float>(row[16]) * 0.0025f;
    const unsigned mask = (2u << k) - 1;
    unsigned state = 0;
    for (int j = 128 - k; j < 128; ++j) {
        state = (state << 1) | ((row[j >> 3] >> (j & 7)) & 1);
    }
    for (int i = 0; i < 128; ++i) {
        state = ((state << 1) & mask) | ((row[i >> 3] >> (i & 7)) & 1);
        // The reference decoder rounds the product before adding the bias.
        const volatile float product = book[state] * scale;
        out[i] = bias[i] + product;
    }
}
