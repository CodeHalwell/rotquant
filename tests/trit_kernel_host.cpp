// Offline conformance of the shared PTQ1_0 code. Only the GPU tests exercise
// warp shuffles, the launch ABI, stream semantics and the __half casts.
#include <cmath>
#include "../rotquant/trit_kernel.cu"

using namespace rotquant;

template <int Tokens>
void reference(const float *x, const int8_t *signs, const uint8_t *blocks,
               float *out, int width, int rows, int rotation) {
    const int groups = (width + group_width - 1) / group_width;
    for (int row = 0; row < rows; ++row) {
        float lanes[32][Tokens] = {};
        for (int base = 0; base < width; base += tile_width) {
            float tile[Tokens * tile_width] = {};
            for (int t = 0; t < Tokens; ++t) {
                for (int col = base; col < width && col < base + tile_width; ++col) {
                    tile[t * tile_width + col - base] = x[t * width + col] * signs[col];
                }
            }
            for (int stride = 1; stride < rotation; stride *= 2) {
                for (int i = 0; i < Tokens * tile_width / 2; ++i) {
                    butterfly(tile, i, stride);
                }
            }
            for (float &v : tile) v *= 1.0f / std::sqrt(float(rotation));
            for (int c = 0; c < tile_width && base + c < width; c += group_width) {
                const auto *b = blocks + (row * groups + (base + c) / group_width) * group_bytes;
                const int bits = b[26] + 256 * b[27], exponent = bits >> 10;
                const float scale = exponent == 0
                    ? std::ldexp(float(bits), -24)
                    : std::ldexp(float(1024 + (bits & 1023)), exponent - 25);
                for (int lane = 0; lane < 32; ++lane) {
                    accumulate(lanes[lane], tile + c, lane, lane < 28 ? b[lane] : 0, scale);
                }
            }
        }
        for (int t = 0; t < Tokens; ++t) {
            for (int stride = 16; stride; stride /= 2) {
                for (int lane = 0; lane < stride; ++lane) {
                    lanes[lane][t] += lanes[lane + stride][t];
                }
            }
            out[t * rows + row] = lanes[0][t];
        }
    }
}

extern "C" void test_trits(const float *x, const int8_t *signs, const uint8_t *blocks,
                           float *out, int width, int rows, int rotation, int tokens) {
    if (tokens == 1) reference<1>(x, signs, blocks, out, width, rows, rotation);
    if (tokens == 4) reference<4>(x, signs, blocks, out, width, rows, rotation);
}
