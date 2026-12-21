// CPU writer and bounded independent-lane reader for the DFloat11 streams.
// Layout follows LeanModels/DFloat11 commit 4577338, 512 x 8-byte lanes.
// Original implementation for RotQuant. All multi-byte payloads are little-endian.
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {
void put_gap(uint8_t *dst, size_t i, unsigned value) {
    const size_t byte = 5 * i / 8;
    const unsigned shift = 11 - (5 * i % 8);
    dst[byte] |= uint8_t((value << shift) >> 8);
    if (shift < 8) dst[byte + 1] |= uint8_t(value << shift);
}
unsigned gap(const uint8_t *src, size_t i) {
    const size_t byte = 5 * i / 8;
    const unsigned shift = 11 - (5 * i % 8);
    const unsigned word = (unsigned(src[byte]) << 8) | (shift < 8 ? src[byte + 1] : 0);
    return (word >> shift) & 31;
}
}

extern "C" int rq_df11_pack(const uint16_t *words, size_t n, const uint8_t *lengths,
                            const uint32_t *values, uint8_t *codes, size_t size,
                            uint8_t *other, uint8_t *gaps, uint32_t *positions) {
    uint64_t bits = 0;
    size_t total = 0, cursor = 0, lane = 0;
    unsigned count = 0;
    const size_t blocks = (size + 4095) / 4096;
    for (size_t i = 0; i < n; ++i) {
        if (total / 64 == lane) {
            if (lane >= 512 * blocks) return 1;
            if (!(lane % 512)) positions[lane / 512] = uint32_t(i);
            put_gap(gaps, lane++, total % 64);
        }
        const auto w = words[i];
        const unsigned symbol = (w >> 7) & 255;
        other[i] = ((w >> 8) & 128) | (w & 127);
        const unsigned width = lengths[symbol];
        if (width == 0 || width > 32) return 2;
        bits = (bits << width) | values[symbol];
        count += width;
        total += width;
        while (count >= 8) {
            if (cursor >= size) return 3;
            count -= 8;
            codes[cursor++] = uint8_t(bits >> count);
        }
    }
    // If the final code straddled a lane, point the next decoder at end-of-data.
    if (total / 64 == lane && total % 64) {
        if (lane >= blocks * 512) return 4;
        put_gap(gaps, lane, total % 64);
        if (!(lane % 512)) positions[lane / 512] = uint32_t(n);
    }
    if (count) {
        if (cursor >= size || lengths[256] > 32) return 5;
        bits = (bits << lengths[256]) | values[256];
        count += lengths[256];
        codes[cursor++] = uint8_t(count >= 8 ? bits >> (count - 8) : bits << (8 - count));
    }
    positions[blocks] = uint32_t(n);
    return cursor == size ? 0 : 6;
}

extern "C" int rq_df11_unpack(const uint8_t *lut, size_t tables, const uint8_t *codes,
                              size_t bytes, const uint8_t *other, const uint8_t *gaps,
                              const uint32_t *positions, uint16_t *out, size_t n) {
    const size_t blocks = (bytes + 4095) / 4096;
    const size_t lanes = (bytes + 7) / 8;
    if (tables < 1 || tables > 17 || positions[0] || positions[blocks] != n) return 1;
    size_t pos = 0, consumed = 0;
    for (size_t lane = 0; lane < lanes; ++lane) {
        if (!(lane % 512) && positions[lane / 512] != pos) return 2;
        unsigned start = gap(gaps, lane);
        if (64 * lane + start != consumed) return 3;
        const size_t offset = 8 * lane;
        uint64_t hi = 0;
        uint32_t lo = 0;
        for (size_t i = 0; i < 8; i++)
            hi = (hi << 8) | (offset + i < bytes ? codes[offset + i] : 0);
        for (size_t i = 8; i < 12; i++)
            lo = (lo << 8) | (offset + i < bytes ? codes[offset + i] : 0);
        while (start < 64 && pos < n) {
            const uint32_t word = start <= 32 ? uint32_t(hi >> (32 - start)) :
                                  uint32_t((hi << (start - 32)) | (lo >> (64 - start)));
            unsigned symbol = lut[word >> 24];
            for (int s = 16; symbol >= 240 && s >= 0; s -= 8) {
                const size_t index = 256 - symbol;
                if (index >= tables) return 4;
                symbol = lut[256 * index + ((word >> s) & 255)];
            }
            if (symbol >= 240) return 5;
            const unsigned width = lut[256 * tables + symbol];
            if (width == 0 || width > 32) return 6;
            const unsigned rest = other[pos];
            out[pos++] = uint16_t(((rest & 128) << 8) | (symbol << 7) | (rest & 127));
            start += width;
            consumed += width;
        }
    }
    return pos == n && (consumed + 7) / 8 == bytes ? 0 : 7;
}
