// Muse Glimmer INT4 QAT. Each 135-byte block stores d, dmin, three
// selectors and 128 GGML-ordered nibble pairs. No aligned load is assumed.
#include <cstdint>
#include <cstring>
#include <cstddef>

extern "C" void rq_glimmer_unpack(const uint8_t *src, float *dst, size_t count) {
    for (size_t i = 0; i < count; ++i, src += 135, dst += 256) {
        _Float16 d, m;
        std::memcpy(&d, src, 2);
        std::memcpy(&m, src + 2, 2);
        const uint8_t a = src[4], b = src[5], c = src[6];
        const float scale[2] = {float(d) * (a & 63), float(d) * ((c & 15) | ((a >> 6) << 4))};
        const float minval[2] = {float(m) * (b & 63), float(m) * ((c >> 4) | ((b >> 6) << 4))};
        for (int j = 0; j < 4; ++j) {
            const auto *q = src + 7 + 32*j;
            float *y = dst + 64*j;
            for (int k = 0; k < 32; ++k) {
                y[k] = scale[j/2] * (q[k] & 15) - minval[j/2];
                y[k+32] = scale[j/2] * (q[k] >> 4) - minval[j/2];
            }
        }
    }
}
