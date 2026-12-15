// CPU views of RotQuant Qwen4 body and mixed n-gram safetensors, C++17.
// The caller retains the mapped tensors for the lifetime of each view and
// supplies the exact byte ranges from a verified checkpoint. Sparse shards
// own a rank index and fallback. Decode calls are independent and thread safe.
#pragma once

#include "qwen4_trellis.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace rq4 {

struct Bytes {
    const void * data = nullptr;
    std::size_t size = 0;
};

namespace body_detail {

constexpr std::size_t group = 128;

inline const std::uint8_t * checked(Bytes src, std::size_t expected) {
    if (src.size != expected || (!src.data && expected))
        throw std::invalid_argument("wrong Qwen4 tensor size or missing data");
    return static_cast<const std::uint8_t *>(src.data);
}

inline const std::int8_t * signs(Bytes src, std::size_t width) {
    const auto * s = reinterpret_cast<const std::int8_t *>(checked(src, width));
    for (std::size_t i = 0; i < width; ++i)
        if (s[i] != 1 && s[i] != -1) throw std::invalid_argument("invalid Qwen4 FWHT sign");
    return s;
}

template <std::size_t N>
inline void codebook(Bytes src, unsigned bits, std::array<float, N> & table) {
    const std::size_t count = bits <= 1 ? 0 : 1u << bits;
    if (count > N) throw std::invalid_argument("Qwen4 codebook too large");
    const auto * data = checked(src, count * sizeof(float));
    if (!count) return;
    std::memcpy(table.data(), data, count * sizeof(float));
    for (std::size_t i = 0; i < count; ++i)
        if (!std::isfinite(table[i])) throw std::invalid_argument("nonfinite Qwen4 centroid");
}

inline float as_float(std::uint32_t bits) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                  "Qwen4 requires IEEE binary32");
    float result;
    std::memcpy(&result, &bits, 4);
    return result;
}

inline float scale(const std::uint8_t * p) {
    // Stored FP16, little endian. Support zero and all positive subnormals.
    const unsigned h = p[0] | (unsigned(p[1]) << 8);
    if (h >= 0x7c00u) throw std::invalid_argument("invalid Qwen4 scale");
    if (h < 1024) return float(h) * 0x1p-24f;
    return as_float((h << 13) + 0x38000000u);
}

inline void store(std::uint16_t & dst, float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, 4);
    // Both Python loaders round to BF16 (nearest even), including signed zero.
    dst = std::uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

inline void store(float & dst, float value) {
    std::uint16_t bits;
    store(bits, value);
    dst = as_float(std::uint32_t(bits) << 16);
}

template <std::size_t Step>
inline void butterflies(float * v) {
    for (std::size_t i = 0; i < group; i += 2 * Step) {
        for (std::size_t j = i; j < i + Step; ++j) {
            const float a = v[j], b = v[j + Step];
            v[j] = a + b;
            v[j + Step] = a - b;
        }
    }
    if constexpr (Step < group / 2) butterflies<2 * Step>(v);
}

template <class Out>
inline void inverse(float * v, const std::int8_t * s, Out * dst) {
    butterflies<1>(v);
    for (std::size_t i = 0; i < group; ++i)
        store(dst[i], (v[i] / std::sqrt(128.0f)) * s[i]);
}

// Eight scalar indices occupy exactly B little-endian bytes, including W5
// and W6 indices straddling int32 boundaries. Never read past the final row.
template <unsigned B>
inline void scalar(const std::uint8_t * src, float mult, const float * book, float * v) {
    for (unsigned i = 0; i < group; i += 8, src += B) {
        std::uint64_t lane = 0;
        for (unsigned k = 0; k < B; ++k) lane |= std::uint64_t(src[k]) << (8 * k);
        for (unsigned j = 0; j < 8; ++j)
            v[i + j] = book[(lane >> (B * j)) & ((1u << B) - 1)] * mult;
    }
}

// PTQ1_0 in rotquant.trits uses rescaled bytes and the ggml 16/8/2 lane
// ordering. This differs from the MoE bank's five consecutive base-3 digits.
inline void ternary(const std::uint8_t * src, float mult, float * v) {
    for (unsigned i = 0; i < 26; ++i) {
        unsigned q = src[i];
        const unsigned value = (q * 243) >> 8;
        if ((value * 256 + 242) / 243 != q || (i >= 24 && value % 3))
            throw std::invalid_argument("invalid PTQ1_0 byte");
        const unsigned start = i < 16 ? i : i < 24 ? 80 + i - 16 : 120 + i - 24;
        const unsigned stride = i < 16 ? 16 : i < 24 ? 8 : 2;
        for (unsigned j = 0; j < (i < 24 ? 5u : 4u); ++j) {
            q *= 3;
            v[start + j * stride] = float(int(q >> 8) - 1) * mult;
            q &= 255;
        }
    }
}

inline const float * floats(Bytes src, std::size_t count) {
    const auto * data = body_detail::checked(src, count * sizeof(float));
    if (reinterpret_cast<std::uintptr_t>(data) % alignof(float))
        throw std::invalid_argument("misaligned Qwen4 PLE tensor");
    for (std::size_t i = 0; i < count; ++i) {
        std::uint32_t word;
        std::memcpy(&word, data + i * sizeof(float), sizeof(word));
        if ((word & 0x7f800000u) == 0x7f800000u)
            throw std::invalid_argument("nonfinite Qwen4 PLE value");
    }
    return reinterpret_cast<const float *>(data);
}

// Prefix counts are per 64-bit word. The compact index of a zero bit is
// the original row ID minus the number of one bits strictly before it.
class RowMask {
public:
    struct Position { bool selected; std::size_t before; };

    RowMask() = default;
    RowMask(std::size_t rows, std::size_t kept, Bytes src) {
        if (!rows || kept > rows || rows > std::numeric_limits<std::uint32_t>::max())
            throw std::invalid_argument("invalid Qwen4 mask geometry");
        const auto words = (rows - 1) / 64 + 1;
        mask_ = checked(src, words * 8);
        prefix_.reserve(words);
        std::size_t count = 0;
        for (std::size_t i = 0; i < words; ++i) {
            const auto live = word(i);
            if (i + 1 == words && rows % 64 && (live >> (rows % 64)))
                throw std::invalid_argument("nonzero Qwen4 mask padding");
            prefix_.push_back(static_cast<std::uint32_t>(count));
            count += __builtin_popcountll(live);
        }
        if (count != kept) throw std::invalid_argument("wrong Qwen4 mask population");
    }

    // Byte tensors need not be aligned to a 64-bit word.
    std::uint64_t word(std::size_t i) const {
        std::uint64_t value;
        std::memcpy(&value, mask_ + 8 * i, sizeof(value));
        return value;
    }

    Position lookup(std::size_t index) const {
        const auto live = word(index / 64);
        const auto bit = std::uint64_t(1) << (index % 64);
        return {(live & bit) != 0, prefix_[index / 64] + std::size_t(__builtin_popcountll(live & (bit - 1)))};
    }

private:
    const std::uint8_t * mask_ = nullptr;
    std::vector<std::uint32_t> prefix_;
};

} // namespace body_detail

class Body {
public:
    Body(std::size_t rows, std::size_t width, unsigned bits,
         Bytes words, Bytes scales, Bytes signs, Bytes book)
        : rows_(rows), width_(width), bits_(bits) {
        if (!rows || !width || width % 128 || bits < 4 || bits > 6 ||
            rows > std::numeric_limits<std::size_t>::max() / sizeof(float) / width)
            throw std::invalid_argument("invalid Qwen4 body layout");
        words_ = body_detail::checked(words, rows * width / 8 * bits);
        scales_ = body_detail::checked(scales, rows * width / 128 * 2);
        signs_ = body_detail::signs(signs, width);
        body_detail::codebook(book, bits, book_);
    }

    // Each destination has room for width floats or BF16 words.
    void row(std::size_t index, float * out) const { decode(index, 1, out); }
    void row_bf16(std::size_t index, std::uint16_t * out) const { decode(index, 1, out); }

    // Decode [begin, begin + count) directly into a contiguous matrix slice.
    void decode_bf16(std::size_t begin, std::size_t count, std::uint16_t * out) const {
        decode(begin, count, out);
    }

private:
    template <unsigned B, class Out>
    void range(std::size_t begin, std::size_t count, Out * out) const {
        const auto first = begin * (width_ / 128);
        const auto * src = words_ + first * (16 * B);
        const auto * scales = scales_ + first * 2;
        for (std::size_t r = 0; r < count; ++r) {
            for (std::size_t j = 0; j < width_; j += 128) {
                alignas(64) float v[128];
                body_detail::scalar<B>(src, body_detail::scale(scales), book_.data(), v);
                body_detail::inverse(v, signs_ + j, out);
                src += 16 * B;
                scales += 2;
                out += 128;
            }
        }
    }

    template <class Out>
    void decode(std::size_t begin, std::size_t count, Out * out) const {
        if (begin > rows_ || count > rows_ - begin)
            throw std::out_of_range("Qwen4 body row out of range");
        if (count && !out) throw std::invalid_argument("missing Qwen4 body output");
        switch (bits_) {
            case 4: range<4>(begin, count, out); break;
            case 5: range<5>(begin, count, out); break;
            case 6: range<6>(begin, count, out); break;
        }
    }

    std::size_t rows_, width_;
    unsigned bits_;
    const std::uint8_t * words_;
    const std::uint8_t * scales_;
    const std::int8_t * signs_;
    std::array<float, 64> book_{};
};

// Circular trellis indices share their state bits across adjacent coordinates.
// The 16 packed bytes and the row scale are enough to decode in any row order.
class Trellis {
public:
    static constexpr std::size_t stride = 17;

    static std::size_t levels(unsigned state_bits) {
        if (state_bits != 8 && state_bits != 10 && state_bits != 12)
            throw std::invalid_argument("invalid Qwen4 trellis precision");
        return std::size_t{1} << (state_bits + 1);
    }

    Trellis(std::size_t rows, unsigned state_bits, Bytes data, Bytes bias, Bytes book)
        : rows_(rows), bits_(state_bits) {
        if (!rows || rows > std::numeric_limits<std::size_t>::max() / stride)
            throw std::invalid_argument("invalid Qwen4 trellis row count");
        data_ = body_detail::checked(data, rows * stride);
        bias_ = body_detail::floats(bias, 128);
        book_ = body_detail::floats(book, levels(bits_));
    }

    void row(std::size_t index, float * out) const {
        if (index >= rows_) throw std::out_of_range("Qwen4 trellis row out of range");
        if (!out) throw std::invalid_argument("missing Qwen4 trellis output");
        rq4_trellis_decode(data_ + index * stride, bias_, book_, int(bits_), out);
    }

private:
    std::size_t rows_;
    unsigned bits_;
    const std::uint8_t * data_;
    const float * bias_;
    const float * book_;
};

// Dense17 stores 16 eight-dimensional code indices and an optional scale index.
// The 16 groups share one codebook. Vectors and bias are in model space.
class Dense17 {
public:
    static constexpr std::size_t stride = 17;
    static constexpr std::size_t hot_stride = 4 + 4 * 18;

    Dense17(std::size_t rows, Bytes data, Bytes lut, Bytes scales, Bytes bias,
            Bytes hot = {}, std::size_t row_bytes = stride)
        : rows_(rows), row_bytes_(row_bytes), hot_count_(hot.size / hot_stride) {
        if (!rows || (row_bytes != 16 && row_bytes != stride) ||
            rows > std::numeric_limits<std::size_t>::max() / row_bytes)
            throw std::invalid_argument("invalid Qwen4 dense17 row count");
        data_ = body_detail::checked(data, rows * row_bytes);
        lut_ = body_detail::floats(lut, 256 * 8);
        scales_ = body_detail::floats(scales, 256);
        bias_ = body_detail::floats(bias, 128);
        if (hot_count_ > rows || (!hot_count_ && hot.data))
            throw std::invalid_argument("invalid Qwen4 dense17 hot count");
        hot_ = body_detail::checked(hot, hot_count_ * hot_stride);
        for (std::size_t i = 0; i < hot_count_; ++i) {
            const auto id = hot_id(i);
            if (id >= rows || (i && hot_id(i - 1) >= id))
                throw std::invalid_argument("invalid Qwen4 dense17 hot ID");
            for (unsigned b = 0; b < 4; ++b)
                multiplier(hot_ + i * hot_stride + 4 + 18 * b);
        }
    }

    void row(std::size_t index, float * out) const {
        if (index >= rows_) throw std::out_of_range("Qwen4 dense17 row out of range");
        if (!out) throw std::invalid_argument("missing Qwen4 dense17 output");
        std::size_t lo = 0, hi = hot_count_;
        while (lo < hi) {
            const auto mid = lo + (hi - lo) / 2;
            const auto id = hot_id(mid);
            if (id == index) return iq4_nl(hot_ + mid * hot_stride + 4, out);
            if (id < index) lo = mid + 1;
            else hi = mid;
        }
        const auto * raw = data_ + index * row_bytes_;
        const float scale = scales_[row_bytes_ == 16 ? 0 : raw[16]];
        for (unsigned g = 0; g < 16; ++g) {
            const auto * entry = lut_ + raw[g] * 8;
            for (unsigned j = 0; j < 8; ++j) {
                const float value = scale * entry[j];
                out[8 * g + j] = bias_[8 * g + j] + value;
            }
        }
    }

private:
    std::uint32_t hot_id(std::size_t i) const {
        const auto * p = hot_ + i * hot_stride;
        return p[0] | (std::uint32_t(p[1]) << 8) | (std::uint32_t(p[2]) << 16) |
               (std::uint32_t(p[3]) << 24);
    }

    // IQ4_NL multipliers are signed binary16, unlike the regular PLE scales.
    static float multiplier(const std::uint8_t * p) {
        const std::uint8_t magnitude[] = {p[0], std::uint8_t(p[1] & 0x7f)};
        const float d = body_detail::scale(magnitude);
        return (p[1] & 0x80) ? -d : d;
    }

    static void iq4_nl(const std::uint8_t * p, float * out) {
        static constexpr std::int8_t values[] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        for (unsigned b = 0; b < 4; ++b, p += 18, out += 32) {
            const float d = multiplier(p);
            for (unsigned j = 0; j < 16; ++j) {
                out[j] = d * values[p[2 + j] & 15];
                out[16 + j] = d * values[p[2 + j] >> 4];
            }
        }
    }

    std::size_t rows_, row_bytes_;
    const std::uint8_t * data_;
    const float * lut_;
    const float * scales_;
    const float * bias_;
    std::size_t hot_count_;
    const std::uint8_t * hot_;
};

// Selected rows use 128 scalar W2 values. Other rows use 16 vectors,
// each addressed by a little-endian index of 4 to 7 bits.
class DenseMixed {
public:
    static constexpr std::size_t hot_stride = 33;
    static constexpr std::size_t cold_stride(unsigned bits) { return 2 * bits + 1; }

    DenseMixed(std::size_t rows, std::size_t kept, unsigned bits, Bytes mask,
               Bytes hot, Bytes cold, Bytes lut, Bytes book, Bytes scales, Bytes bias)
        : rows_(rows), bits_(bits) {
        if (bits < 4 || bits > 7 || kept > rows || rows > std::numeric_limits<std::size_t>::max() / hot_stride)
            throw std::invalid_argument("invalid Qwen4 mixed PLE geometry");
        hot_ = body_detail::checked(hot, kept * hot_stride);
        cold_ = body_detail::checked(cold, (rows - kept) * cold_stride(bits));
        lut_ = body_detail::floats(lut, (1u << bits) * 8);
        book_ = body_detail::floats(book, 4);
        scales_ = body_detail::floats(scales, 256);
        bias_ = body_detail::floats(bias, 128);
        mask_ = body_detail::RowMask(rows, kept, mask);
    }

    void row(std::size_t index, float * out) const {
        if (index >= rows_) throw std::out_of_range("Qwen4 mixed PLE row out of range");
        if (!out) throw std::invalid_argument("missing Qwen4 mixed PLE output");
        const auto pos = mask_.lookup(index);
        if (pos.selected) {
            const auto * raw = hot_ + pos.before * hot_stride;
            body_detail::scalar<2>(raw, scales_[raw[32]], book_, out);
            for (unsigned j = 0; j < 128; ++j) out[j] += bias_[j];
            return;
        }
        const auto stride = cold_stride(bits_);
        const auto * raw = cold_ + (index - pos.before) * stride;
        const float scale = scales_[raw[stride - 1]];
        for (unsigned g = 0; g < 16; ++g) {
            const auto bit = g * bits_;
            // At most two bytes, including the scale byte on the final group.
            const unsigned value = raw[bit / 8] | (unsigned(raw[bit / 8 + 1]) << 8);
            const auto code = (value >> (bit % 8)) & ((1u << bits_) - 1);
            const auto * entry = lut_ + code * 8;
            for (unsigned j = 0; j < 8; ++j) {
                const float v = scale * entry[j];
                out[8 * g + j] = bias_[8 * g + j] + v;
            }
        }
    }

private:
    std::size_t rows_;
    unsigned bits_;
    body_detail::RowMask mask_;
    const std::uint8_t * hot_;
    const std::uint8_t * cold_;
    const float * lut_;
    const float * book_;
    const float * scales_;
    const float * bias_;
};

class NGram {
public:
    // One storage shard. Use layout.rows_per_part to split a global PLE
    // row ID into the shard and local index. The scale ends each packed row.
    static constexpr unsigned stride(unsigned bits) {
        return bits == 0 ? 18 : bits == 1 ? 28 : 16 * bits + 2;
    }

    NGram(std::size_t rows, unsigned bits, Bytes rows_data, Bytes signs, Bytes book = {},
          std::size_t kept = 0, Bytes mask = {}, Bytes fallback = {}, Bytes cold_codes = {},
          unsigned shard = 0, float amplitude = 0.0f)
        : rows_(rows), bits_(bits), stride_(stride(bits)) {
        const bool projected = cold_codes.data || cold_codes.size;
        if (!rows || bits > 3 || kept > rows || shard >= 128 ||
            !(amplitude >= 0.0f && amplitude <= 1.0f) ||
            (!kept && (!bits || mask.size || fallback.size || projected || amplitude != 0.0f)) ||
            rows > std::numeric_limits<std::size_t>::max() / stride_)
            throw std::invalid_argument("invalid Qwen4 n-gram layout");
        data_ = body_detail::checked(rows_data, (kept ? kept : rows) * stride_);
        signs_ = body_detail::signs(signs, 128);
        body_detail::codebook(book, bits, book_);
        if (kept) {
            salt_ = std::uint64_t(shard) << 32;
            amplitude_ = amplitude;
            mask_ = body_detail::RowMask(rows, kept, mask);
            if (projected) {
                cold_codes_ = body_detail::checked(cold_codes, (rows + 3) / 4);
                if (rows % 4 && (cold_codes_[rows / 4] >> (2 * (rows % 4))))
                    throw std::invalid_argument("nonzero Qwen4 cold code padding");
                for (std::size_t i = 0; i < (rows + 63) / 64; ++i) {
                    for (auto live = mask_.word(i); live; live &= live - 1)
                        if (cold_code(i * 64 + __builtin_ctzll(live)) != 0)
                            throw std::invalid_argument("nonzero Qwen4 cold code on retained row");
                }
            }
            fallback_.resize(projected ? 4 * 128 : 128);
            const auto bytes = fallback_.size() * sizeof(float);
            std::memcpy(fallback_.data(), body_detail::checked(fallback, bytes), bytes);
            for (float value : fallback_) {
                std::uint32_t word;
                std::memcpy(&word, &value, sizeof(word));
                if ((word & 0x7f800000u) == 0x7f800000u)
                    throw std::invalid_argument("nonfinite Qwen4 sparse fallback");
            }
        }
    }

    void row(std::size_t index, float * out) const { decode(index, out); }
    void row_bf16(std::size_t index, std::uint16_t * out) const { decode(index, out); }

private:
    // Two SplitMix64 outputs per row, independent of thread or request order.
    static std::uint64_t signs_word(std::uint64_t key) {
        auto z = key + 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    // V2 codes are indexed by the original local ID, before rank compaction.
    unsigned cold_code(std::size_t index) const {
        return (cold_codes_[index / 4] >> (2 * (index % 4))) & 3u;
    }

    template <class Out>
    void decode(std::size_t index, Out * out) const {
        if (index >= rows_) throw std::out_of_range("Qwen4 n-gram row out of range");
        if (!out) throw std::invalid_argument("missing Qwen4 n-gram output");
        if (!fallback_.empty()) {
            const auto position = mask_.lookup(index);
            if (!position.selected) {
                const auto * fallback = fallback_.data() + (cold_codes_ ? 128 * cold_code(index) : 0);
                if (amplitude_ > 0.0f) {
                    for (unsigned half = 0; half < 2; ++half) {
                        const auto random = signs_word(salt_ | (std::uint64_t(index) << 1) | half);
                        for (unsigned lane = 0; lane < 64; ++lane) {
                            const unsigned j = 64 * half + lane;
                            const float sample = fallback[j] + (((random >> lane) & 1) ? amplitude_ : -amplitude_);
                            if constexpr (std::is_same_v<Out, float>) out[j] = sample;
                            else body_detail::store(out[j], sample);
                        }
                    }
                    return;
                }
                if constexpr (std::is_same_v<Out, float>) {
                    std::memcpy(out, fallback, 128 * sizeof(float));
                } else {
                    for (unsigned j = 0; j < 128; ++j) body_detail::store(out[j], fallback[j]);
                }
                return;
            }
            index = position.before;
        }
        const auto * src = data_ + index * stride_;
        const float scale = body_detail::scale(src + stride_ - 2);
        alignas(64) float v[128];
        switch (bits_) {
            case 0:
                if (scale == 0) throw std::invalid_argument("zero Qwen4 binary scale");
                for (unsigned j = 0; j < 128; ++j)
                    v[j] = src[j / 8] & (1u << (j % 8)) ? scale : -scale;
                break;
            case 1: body_detail::ternary(src, scale, v); break;
            case 2: body_detail::scalar<2>(src, scale, book_.data(), v); break;
            case 3: body_detail::scalar<3>(src, scale, book_.data(), v); break;
        }
        body_detail::inverse(v, signs_, out);
    }

    std::size_t rows_;
    unsigned bits_, stride_;
    const std::uint8_t * data_;
    const std::int8_t * signs_;
    std::array<float, 8> book_{};
    body_detail::RowMask mask_;
    const std::uint8_t * cold_codes_ = nullptr;
    std::vector<float> fallback_;
    std::uint64_t salt_ = 0;
    float amplitude_ = 0;
};

} // namespace rq4
