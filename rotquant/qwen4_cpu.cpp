// CPU-only RQQ1 decoder for repeated Qwen4 sweeps. Python checks every frame,
// converts FP16 parameters and supplies Torch's exact float32 sin/cos values.
// Build with -ffp-contract=off so each Givens product rounds independently.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {
using Byte = std::uint8_t;
using Code = std::int8_t;
using Entry = std::array<Code, 8>;
constexpr std::size_t group = 128;

// Same adjacent-pair addition order as rotquant.rotate.fwht. A compile-time
// stride lets the compiler unroll/vectorise the short, contiguous butterflies.
template<std::size_t stride>
inline void hadamard(float* w) {
    for (std::size_t i = 0; i < group; i += 2 * stride) {
        for (std::size_t j = i; j < i + stride; ++j) {
            float left = w[j], right = w[j + stride];
            w[j] = left + right;
            w[j + stride] = left - right;
        }
    }
    if constexpr (stride < group/2) hadamard<stride * 2>(w);
}

inline void reconstruct(const Code* q, const float* sine, const float* cosine,
                        const float* signs, float scale, float* out) {
    alignas(64) float v[group];
    for (std::size_t j = 0; j < group/2; ++j) {
        float a = float(q[2*j]) * scale, b = float(q[2*j+1]) * scale;
        v[2*j] = a * cosine[j] - b * sine[j];
        v[2*j+1] = b * cosine[j] + a * sine[j];
    }
    hadamard<1>(v);
    const float root = std::sqrt(float(group));
    for (std::size_t j = 0; j < group; ++j) out[j] = (v[j] / root) * signs[j];
}
}  // namespace

extern "C" int rq_restore_128(const Byte* frames, std::size_t bytes, std::size_t experts,
                              std::size_t rows, std::size_t width, std::size_t count,
                              std::size_t threads, const float* sine, const float* cosine,
                              const float* signs, const float* scales, float* out) {
    if (!frames || !sine || !cosine || !signs || !scales || !out || !experts ||
        !rows || !width || width % group || count > rows || !threads || threads > 64)
        return 1;
    const auto stride = rows * width;
    const auto begin = 20 + (rows + 7)/8 + width/8 + group + stride/group * 2;
    const auto binary_bytes = (rows - count) * width/8;
    const auto trit_bytes = (count * width + 4)/5;
    if (bytes != begin + binary_bytes + trit_bytes + 32) return 2;

    Entry ternary[256] = {}, binary[256] = {};
    for (int i = 0; i < 256; ++i) {
        for (int k = 0; k < 8; ++k) binary[i][k] = ((i >> k) & 1) * 2 - 1;
        for (int j = 0, x = i; j < 5; ++j, x /= 3) ternary[i][j] = x % 3 - 1;
    }
    // An eight-byte LUT copy writes up to seven padding bytes beyond the
    // final valid trit. Overlap is intentional, within each private buffer.
    const auto pitch = stride + 8;
    std::vector<Code> scratch;
    std::vector<std::thread> workers;
    std::array<Byte, 64> invalid{};
    auto run = [&](std::size_t lane) {
        for (std::size_t e = lane; e < experts; e += threads) {
            auto frame = frames + e * bytes;
            auto mask = frame + 20;
            auto bits = frame + begin;
            auto trits = bits + binary_bytes;
            auto b = scratch.data() + lane * pitch;
            auto t = b + binary_bytes * 8;
            for (std::size_t j = 0; j < binary_bytes; ++j)
                std::memcpy(b + 8*j, binary[bits[j]].data(), 8);
            for (std::size_t j = 0; j < trit_bytes; ++j)
                std::memcpy(t + 5*j, ternary[trits[j]].data(), 8);
            auto dest = out + e * stride;
            auto scale = scales + e * stride/group;
            std::size_t left[2] = {rows - count, count};
            for (std::size_t row = 0; row < rows; ++row) {
                const bool use_trits = (mask[row >> 3] >> (row & 7)) & 1;
                if (!left[use_trits]) {
                    invalid[lane] = 1;
                    return;
                }
                --left[use_trits];
                auto source = use_trits ? t : b;
                if (use_trits) t += width;
                else b += width;
                for (std::size_t col = 0; col < width; col += group) {
                    reconstruct(source + col, sine + e * (group/2), cosine + e * (group/2),
                                signs + e * width + col, *scale++, dest + col);
                }
                dest += width;
            }
        }
    };
    try {
        scratch.resize(pitch * threads);
        workers.reserve(threads - 1);
        for (std::size_t i = 1; i < threads; ++i) workers.emplace_back(run, i);
        run(0);
    } catch (...) {
        for (auto& worker : workers) worker.join();
        return 3;
    }
    for (auto& worker : workers) worker.join();
    for (auto flag : invalid) if (flag) return 4;
    return 0;
}
