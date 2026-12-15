// Byte-renormalised range ANS for canonical RotQuant LSB-first scalar codes.
// Encode from right to left. Four independent states share a byte stack.
#include <cstddef>
#include <cstdint>

namespace {
constexpr uint32_t precision = 12;
constexpr uint32_t scale = 1u << precision;
constexpr uint32_t floor_state = 1u << 23;
constexpr uint32_t lanes = 4;
constexpr size_t limit = 4u << 20;

void put32(uint8_t *dst, uint32_t v) {
    for (unsigned i = 0; i < 4; i++) dst[i] = uint8_t(v >> (8 * i));
}

uint32_t get32(const uint8_t *src) {
    uint32_t x = 0;
    for (unsigned i = 0; i < 4; i++) x |= uint32_t(src[i]) << (8 * i);
    return x;
}

bool valid(size_t bytes, unsigned bits) {
    return bits >= 1 && bits <= 8 && bytes && bytes <= limit && !(bytes % bits);
}

uint32_t symbol(const uint8_t *src, size_t idx, unsigned bits) {
    const size_t pos = idx * bits, byte = pos >> 3;
    const unsigned off = pos & 7;
    const uint32_t v = src[byte] | (off + bits > 8 ? unsigned(src[byte + 1]) << 8 : 0u);
    return (v >> off) & ((1u << bits) - 1);
}
} // namespace

// Return zero when the raw data fits better or parameters are invalid.
extern "C" size_t rq_entropy_pack(const uint8_t *src, size_t bytes, uint8_t *dst,
                                   size_t capacity, unsigned bits) {
    if (!valid(bytes, bits)) return 0;
    const uint32_t alphabet = 1u << bits;
    const size_t header = 2 * alphabet + 4 * lanes;
    if (capacity <= header) return 0;
    const size_t n = (bytes * 8) / bits;
    uint32_t counts[256] = {}, freq[256], start[256];
    for (size_t i = 0; i < n; i++) ++counts[symbol(src, i, bits)];
    uint32_t sum = 0;
    int64_t residual[256];
    for (uint32_t i = 0; i < alphabet; i++) {
        const int64_t numerator = int64_t(counts[i]) * scale;
        freq[i] = uint32_t(numerator / n);
        if (!freq[i] && counts[i]) ++freq[i];
        sum += freq[i];
        residual[i] = numerator - int64_t(freq[i]) * int64_t(n);
    }
    while (sum != scale) {
        const int step = sum < scale ? 1 : -1;
        int best = -1;
        for (uint32_t i = 0; i < alphabet; i++) {
            if (freq[i] == 0 || (step < 0 && freq[i] == 1)) continue;
            if (best == -1 || residual[i] * step > residual[best] * step) best = int(i);
        }
        if (best == -1) return 0;
        freq[best] += step;
        residual[best] -= int64_t(step) * int64_t(n);
        sum += step;
    }
    sum = 0;
    for (uint32_t i = 0; i < alphabet; i++) {
        dst[2*i] = uint8_t(freq[i]);
        dst[2*i+1] = uint8_t(freq[i] >> 8);
        start[i] = sum;
        sum += freq[i];
    }
    uint32_t state[lanes] = {floor_state, floor_state, floor_state, floor_state};
    size_t cursor = header;
    for (size_t i = n; i--;) {
        const uint32_t s = symbol(src, i, bits);
        const uint32_t f = freq[s];
        uint32_t &x = state[i % lanes];
        const uint32_t threshold = ((floor_state >> precision) << 8) * f;
        while (x >= threshold) {
            if (cursor == capacity) return 0;
            dst[cursor++] = uint8_t(x);
            x >>= 8;
        }
        x = ((x / f) << precision) + x % f + start[s];
    }
    for (unsigned i = 0; i < lanes; i++) put32(dst + 2*alphabet + 4*i, state[i]);
    return cursor;
}

extern "C" size_t rq_entropy_unpack(const uint8_t *src, size_t size, uint8_t *dst,
                                     size_t bytes, unsigned bits) {
    if (!valid(bytes, bits)) return 0;
    const uint32_t alphabet = 1u << bits;
    const size_t header = 2 * alphabet + 4 * lanes;
    if (size < header || size >= bytes) return 0;
    uint32_t sum = 0, state[lanes];
    struct Symbol { uint16_t value, freq, start; } lookup[scale];
    for (uint32_t i = 0; i < alphabet; i++) {
        const uint32_t f = src[i*2] | (uint32_t(src[i*2+1]) << 8);
        if (sum + f > scale) return 0;
        for (uint32_t j = sum; j < sum + f; j++)
            lookup[j] = {uint16_t(i), uint16_t(f), uint16_t(sum)};
        sum += f;
    }
    if (sum != scale) return 0;
    for (unsigned i = 0; i < lanes; i++) {
        state[i] = get32(src + 2*alphabet + 4*i);
        if (state[i] < floor_state || state[i] >= (floor_state << 8)) return 0;
    }
    unsigned pending = 0;
    uint32_t acc = 0;
    size_t written = 0;
    const size_t n = (bytes * 8) / bits;
    for (size_t i = 0; i < n; i++) {
        uint32_t &x = state[i % lanes];
        const uint32_t low = x & (scale - 1);
        const Symbol s = lookup[low];
        acc |= unsigned(s.value) << pending;
        pending += bits;
        if (pending >= 8) {
            dst[written++] = uint8_t(acc);
            pending -= 8;
            acc >>= 8;
        }
        x = s.freq * (x >> precision) + low - s.start;
        while (x < floor_state) {
            if (size == header) return 0;
            x = (x << 8) | src[--size];
        }
    }
    for (uint32_t x : state) if (x != floor_state) return 0;
    return size == header && written == bytes && pending == 0 ? written : 0;
}
