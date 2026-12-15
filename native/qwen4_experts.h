#pragma once

// Qwen4 split expert projections, as stored in layerNN.safetensors.
// One projection is all little-endian FP16 scales followed by all 128-wide
// symbol groups. Signs and FP32 codebooks are separate tensors in that file.
// All views are non-owning. Workers may share them and write disjoint rows.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#if !defined(RQ4_EXPERT_SCALAR) && defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define RQ4_EXPERT_NEON 1
#elif !defined(RQ4_EXPERT_SCALAR) && defined(__AVX2__)
#include <immintrin.h>
#define RQ4_EXPERT_AVX2 1
#endif

namespace rq4 {

struct Projection {
    const std::uint8_t *packed;
    const std::int8_t *signs;
    const float *book;
    int bits;   // 1 = five trits per byte, otherwise 2, 3 or 4 LSB-first bits
    int rows;
    int width;
};

namespace expert_detail {

inline void check_width(int width) {
    if (width <= 0 || width > 2048 || width % 128)
        throw std::invalid_argument("Invalid Qwen4 expert input width");
}

inline int levels(int bits) { return bits == 1 ? 3 : 1 << bits; }

inline float scale(const std::uint8_t *p) noexcept {
    const auto h = std::uint16_t(p[0] | (unsigned(p[1]) << 8));
#if defined(RQ4_EXPERT_NEON)
    __fp16 v;
    std::memcpy(&v, &h, sizeof(h));
    return float(v);
#elif defined(RQ4_EXPERT_AVX2) && defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const unsigned exponent = (h >> 10) & 31;
    const unsigned fraction = h & 1023;
    if (!exponent) return (h & 0x8000 ? -0x1p-24f : 0x1p-24f) * float(fraction);
    const std::uint32_t word = (std::uint32_t(h & 0x8000) << 16) |
        ((exponent == 31 ? 255u : exponent + 112u) << 23) | (fraction << 13);
    float value;
    std::memcpy(&value, &word, sizeof(value));
    return value;
#endif
}

// Translate each base-243 byte into five 2-bit lanes. Four input bytes
// concatenate into five W2 bytes. Only three trits from byte 25 are used.
constexpr auto trit_map() {
    std::array<unsigned, 256> map{};
    for (unsigned i = 0; i < map.size(); ++i) {
        unsigned x = i;
        for (int j = 0; j < 5; ++j, x /= 3) map[i] |= (x % 3) << (2 * j);
    }
    return map;
}
inline constexpr auto trits = trit_map();

inline void expand(const std::uint8_t *src, std::uint8_t *dst) noexcept {
    for (int i = 0; i < 6; ++i, src += 4, dst += 5) {
        const unsigned lo = trits[src[0]] | (trits[src[1]] << 10) | (trits[src[2]] << 20);
        const unsigned hi = trits[src[3]];
        dst[0] = std::uint8_t(lo);
        dst[1] = std::uint8_t(lo >> 8);
        dst[2] = std::uint8_t(lo >> 16);
        dst[3] = std::uint8_t((lo >> 24) | (hi << 6));
        dst[4] = std::uint8_t(hi >> 2);
    }
    dst[0] = std::uint8_t(trits[src[0]]);
    dst[1] = std::uint8_t((trits[src[0]] >> 8) | (trits[src[1]] << 2));
}

template<int B>
inline unsigned eight(const std::uint8_t *p) noexcept {
    unsigned v = p[0] | (unsigned(p[1]) << 8);
    if constexpr (B >= 3) v |= unsigned(p[2]) << 16;
    if constexpr (B == 4) v |= unsigned(p[3]) << 24;
    return v;
}

// Mirror the CUDA kernel's 32 accumulators, explicit scale multiplication,
// and 16,8,4,2,1 reduction. No full weight row is materialised.
#if defined(RQ4_EXPERT_NEON)
struct alignas(16) Select { std::uint8_t index[16]{}; };
constexpr auto selectors() {
    std::array<Select, 256> table{};
    for (unsigned i = 0; i < table.size(); ++i)
        for (int j = 0; j < 16; ++j)
            table[i].index[j] = std::uint8_t(4 * ((i >> (2 * (j / 4))) & 3) + j % 4);
    return table;
}
inline constexpr auto w2 = selectors();

template<int B>
inline float32x4_t lookup(const float *book, unsigned v) noexcept {
    const auto *bytes = reinterpret_cast<const std::uint8_t *>(book);
    if constexpr (B == 2) {
        const auto idx = vld1q_u8(w2[v & 255].index);
        return vreinterpretq_f32_u8(vqtbl1q_u8(vld1q_u8(bytes), idx));
    } else {
        const int32x4_t shifts = {0, -B, -2 * B, -3 * B};
        const auto codes = vandq_u32(vshlq_u32(vdupq_n_u32(v), shifts), vdupq_n_u32((1 << B) - 1));
        const auto idx = vreinterpretq_u8_u32(vaddq_u32(
            vmulq_n_u32(codes, 0x04040404u), vdupq_n_u32(0x03020100u)));
        if constexpr (B == 3) {
            return vreinterpretq_f32_u8(vqtbl2q_u8(vld1q_u8_x2(bytes), idx));
        } else {
            return vreinterpretq_f32_u8(vqtbl4q_u8(vld1q_u8_x4(bytes), idx));
        }
    }
}

struct Dot {
    float32x4_t sum[8]{};

    template<int B>
    inline void add(const float *book, const std::uint8_t *q, const float *x, float s) noexcept {
        for (int i = 0; i < 128; i += 32) {
            for (int j = 0; j < 4; ++j) {
                const auto word = eight<B>(q + (i / 8 + j) * B);
                const auto lo = vmulq_n_f32(lookup<B>(book, word), s);
                const auto hi = vmulq_n_f32(lookup<B>(book, word >> (4 * B)), s);
                sum[j * 2] = vfmaq_f32(sum[j * 2], vld1q_f32(x + i + 8 * j), lo);
                sum[j * 2 + 1] = vfmaq_f32(sum[j * 2 + 1], vld1q_f32(x + i + 8 * j + 4), hi);
            }
        }
    }
    inline float finish() const noexcept {
        const auto a = vaddq_f32(vaddq_f32(sum[0], sum[4]), vaddq_f32(sum[2], sum[6]));
        const auto b = vaddq_f32(vaddq_f32(sum[1], sum[5]), vaddq_f32(sum[3], sum[7]));
        const auto c = vaddq_f32(a, b);
        return vpadds_f32(vadd_f32(vget_low_f32(c), vget_high_f32(c)));
    }
};
#elif defined(RQ4_EXPERT_AVX2)
struct Dot {
    __m256 sum[4]{};

    template<int B>
    inline void add(const float *book, const std::uint8_t *q, const float *x, float s) noexcept {
        const auto shifts = _mm256_setr_epi32(0, B, 2*B, 3*B, 4*B, 5*B, 6*B, 7*B);
        const auto mask = _mm256_set1_epi32((1 << B) - 1);
        for (int i = 0; i < 128; i += 32) {
            for (int j = 0; j < 4; ++j) {
                const auto word = _mm256_set1_epi32(int(eight<B>(q + (i / 8 + j) * B)));
                const auto idx = _mm256_and_si256(_mm256_srlv_epi32(word, shifts), mask);
                const auto w = _mm256_mul_ps(_mm256_i32gather_ps(book, idx, 4), _mm256_set1_ps(s));
                const auto src = _mm256_loadu_ps(x + i + j * 8);
#if defined(__FMA__)
                sum[j] = _mm256_fmadd_ps(src, w, sum[j]);
#else
                sum[j] = _mm256_add_ps(sum[j], _mm256_mul_ps(src, w));
#endif
            }
        }
    }
    inline float finish() const noexcept {
        const auto v = _mm256_add_ps(_mm256_add_ps(sum[0], sum[2]), _mm256_add_ps(sum[1], sum[3]));
        const auto q = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        const auto pair = _mm_add_ps(q, _mm_movehl_ps(q, q));
        return _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 0x55)));
    }
};
#else
struct Dot {
    float sum[32]{};

    template<int B>
    inline void add(const float *book, const std::uint8_t *q, const float *x, float s) noexcept {
        for (int i = 0; i < 128; i += 8) {
            const unsigned word = eight<B>(q + i / 8 * B);
            for (int j = 0; j < 8; ++j) {
                const float w = book[(word >> (j * B)) & ((1 << B) - 1)] * s;
                float &v = sum[i % 32 + j];
                v = std::fma(x[i + j], w, v);
            }
        }
    }
    inline float finish() noexcept {
        for (int s = 16; s; s /= 2)
            for (int i = 0; i < s; ++i) sum[i] += sum[i + s];
        return sum[0];
    }
};
#endif

template<int Bits>
inline void multiply(const Projection &p, const float *book, const float *x,
                     float *out, int first, int last) noexcept {
    constexpr int stride = Bits == 1 ? 26 : Bits * 16;
    const int groups = p.width / 128;
    const auto *symbols = p.packed + 2 * p.rows * groups;
    for (int row = first; row < last; ++row) {
        Dot dot;
        for (int g = 0; g < groups; ++g) {
            const int index = row * groups + g;
            const float s = scale(p.packed + 2 * index);
            const auto *src = symbols + stride * index;
            if constexpr (Bits == 1) {
                std::uint8_t lanes[32];
                expand(src, lanes);
                dot.add<2>(book, lanes, x + 128 * g, s);
            } else {
                dot.add<Bits>(book, src, x + 128 * g, s);
            }
        }
        out[row] = dot.finish();
    }
}

inline void check(const Projection &p) {
    check_width(p.width);
    if (p.bits < 1 || p.bits > 4 || p.rows <= 0 || p.rows > 2048 ||
        !p.packed || !p.signs || !p.book)
        throw std::invalid_argument("Invalid Qwen4 expert projection");
}

}  // namespace expert_detail

inline std::size_t bytes(int bits, int rows, int width) {
    expert_detail::check_width(width);
    if (bits < 1 || bits > 4 || rows <= 0 || rows > 2048)
        throw std::invalid_argument("Invalid Qwen4 expert dimensions");
    return std::size_t(rows) * (width / 128) * (bits == 1 ? 28 : 2 + bits * 16);
}

// Call once while binding each view, with actual tensor element counts.
// The host must verify the containing safetensors file's hash before use.
inline void validate(const Projection &p, std::size_t packed_bytes, std::size_t sign_count,
                     std::size_t book_count) {
    expert_detail::check(p);
    if (bytes(p.bits, p.rows, p.width) != packed_bytes ||
        sign_count != std::size_t(p.width) || book_count != std::size_t(expert_detail::levels(p.bits)))
        throw std::invalid_argument("Qwen4 expert view length mismatch");
    for (int i = 0; i < p.width; ++i)
        if (p.signs[i] != -1 && p.signs[i] != 1)
            throw std::invalid_argument("Invalid Qwen4 expert sign");
    float values[16];
    std::memcpy(values, p.book, book_count * sizeof(float));
    for (std::size_t i = 0; i < book_count; ++i)
        if (!std::isfinite(values[i]) || (i && !(values[i] > values[i - 1])))
            throw std::invalid_argument("Invalid Qwen4 expert codebook");
}

// Input and scratch may coincide. Gate and up share the same signed rotation.
inline void rotate(const float *x, const std::int8_t *signs, float *scratch, int width) {
    expert_detail::check_width(width);
    if (!x || !signs || !scratch) throw std::invalid_argument("Invalid Qwen4 rotation buffers");
    for (int base = 0; base < width; base += 128) {
        float *v = scratch + base;
        for (int j = 0; j < 128; ++j) v[j] = x[base + j] * signs[base + j];
        for (int step = 1; step < 128; step *= 2) {
            for (int k = 0; k < 128; k += step * 2) {
                for (int j = k; j < k + step; ++j) {
                    const float a = v[j], b = v[j + step];
                    v[j] = a + b;
                    v[j + step] = a - b;
                }
            }
        }
        for (int j = 0; j < 128; ++j) v[j] *= 0.08838834764831844f;
    }
}

// [first,last) refers to global rows within the projection. Pass the full
// output base. The rotated input must remain disjoint from the output.
inline void project(const Projection &p, const float *rotated, float *out, int first, int last) {
    expert_detail::check(p);
    if (!rotated || !out || first < 0 || last < first || last > p.rows)
        throw std::invalid_argument("Invalid Qwen4 expert row range");
    alignas(64) float book[16]{};
    std::memcpy(book, p.book, expert_detail::levels(p.bits) * sizeof(float));
    using namespace expert_detail;
    switch (p.bits) {
        case 1: return multiply<1>(p, book, rotated, out, first, last);
        case 2: return multiply<2>(p, book, rotated, out, first, last);
        case 3: return multiply<3>(p, book, rotated, out, first, last);
        case 4: return multiply<4>(p, book, rotated, out, first, last);
    }
}

inline void matvec(const Projection &p, const float *x, float *out, int first, int last) {
    alignas(64) float scratch[2048];
    rotate(x, p.signs, scratch, p.width);
    project(p, scratch, out, first, last);
}

}  // namespace rq4
#undef RQ4_EXPERT_NEON
#undef RQ4_EXPERT_AVX2
