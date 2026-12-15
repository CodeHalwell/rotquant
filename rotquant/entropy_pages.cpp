// Optional host accelerator for the exact MSB-first pages in entropy_pages.py.
// Python owns all allocations and builds/validates the canonical Huffman trees.
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {
inline unsigned book(unsigned width, unsigned lane) {
    return width == 128 || lane < 24 ? 0 : lane < 26 ? 1 : 2;
}

// Scalar checkpoints pack codes least-significant bit first, unlike the
// Huffman stream. Eight codes always span a whole number of bytes. Constant
// shifts let the compiler unroll this loop without a scatter or wide scratch.
template <unsigned B, bool Pack>
void convert(const uint8_t *src, uint8_t *dst, size_t count) {
    constexpr unsigned input = Pack ? 8 : B;
    constexpr unsigned output = Pack ? B : 8;
    constexpr unsigned mask = (1u << B) - 1;
    for (; count >= 8; count -= 8, src += input, dst += output) {
        uint64_t value = 0;
        for (unsigned j = 0; j < input; ++j)
            value |= uint64_t(src[j]) << (j * (Pack ? B : 8));
        for (unsigned j = 0; j < output; ++j)
            dst[j] = uint8_t((value >> (j * (Pack ? 8 : B))) & (Pack ? 255u : mask));
    }
    if (count) {
        const size_t bytes = (count * B + 7) / 8;
        uint8_t tail[8] = {}, result[8];
        std::memcpy(tail, src, Pack ? count : bytes);
        convert<B, Pack>(tail, result, 8);
        std::memcpy(dst, result, Pack ? bytes : count);
    }
}

template <unsigned B>
void convert_width(const uint8_t *src, uint8_t *dst, size_t count, bool pack) {
    if (pack) convert<B, true>(src, dst, count);
    else convert<B, false>(src, dst, count);
}
} // namespace

// 'size' is the byte length of the word buffer, 'count' the number of codes.
// The caller supplies in-range symbols, or checks the packed padding first.
extern "C" int rq_page_convert(const uint8_t *src, uint8_t *dst, size_t count,
                               size_t size, unsigned bits, unsigned pack) {
    if (bits == 0 || bits > 8 || count > (SIZE_MAX - 31) / bits ||
        size != (count * bits + 31) / 32 * 4) return 0;
    if (!count) return 1;
    if (pack) {
        const size_t bytes = (count * bits + 7) / 8;
        std::memset(dst + bytes, 0, size - bytes);
    }
    switch (bits) {
        case 1: convert_width<1>(src, dst, count, pack); break;
        case 2: convert_width<2>(src, dst, count, pack); break;
        case 3: convert_width<3>(src, dst, count, pack); break;
        case 4: convert_width<4>(src, dst, count, pack); break;
        case 5: convert_width<5>(src, dst, count, pack); break;
        case 6: convert_width<6>(src, dst, count, pack); break;
        case 7: convert_width<7>(src, dst, count, pack); break;
        case 8: std::memcpy(dst, src, count); break;
    }
    return 1;
}

extern "C" int rq_page_hist(const uint8_t *src, size_t count, unsigned width, int64_t *hist) {
    if ((width != 128 && width != 27) || count % width) return 0;
    if (width == 128) {
        for (size_t i = 0; i < count; ++i) ++hist[src[i]];
    } else {
        for (size_t i = 0; i < count; i += width)
            for (unsigned k = 0; k < width; ++k)
                ++hist[book(width,k) * 256 + src[i+k]];
    }
    return 1;
}

// counts is one row of page symbol counts, repeated for each output row.
// codes holds each prefix left-aligned in the low 24 bits of a uint32.
extern "C" size_t rq_page_encode(
    const uint8_t *src, size_t count, unsigned width, const int64_t *counts,
    size_t columns, size_t pages, const uint8_t *lengths, const uint32_t *codes,
    int64_t *offsets, uint8_t *dst, size_t capacity) {
    if ((width != 128 && width != 27) || !columns) return 0;
    size_t pos = 0, written = 0;
    offsets[0] = 0;
    for (size_t p = 0; p < pages; ++p) {
        const size_t n = counts[p % columns];
        if (n == 0 || n > count - pos || n % width) return 0;
        uint32_t buffer = 0;
        unsigned bits = 0;
        for (size_t g = 0; g < n; g += width) {
            for (unsigned k = 0; k < width; ++k) {
                const unsigned slot = book(width,k) * 256 + src[pos++];
                const unsigned length = lengths[slot];
                if (!length || length > 12) return 0;
                buffer |= (codes[slot] << 8) >> bits;
                bits += length;
                while (bits >= 8) {
                    if (written == capacity) return 0;
                    dst[written++] = uint8_t(buffer >> 24);
                    buffer <<= 8;
                    bits -= 8;
                }
            }
        }
        if (bits) {
            if (written == capacity) return 0;
            dst[written++] = uint8_t(buffer >> 24);
        }
        offsets[p+1] = written;
    }
    return pos == count ? written : 0;
}

// Return 1 on success, -1 for noncanonical padding, 0 for truncated input.
extern "C" int rq_page_decode(
    const uint8_t *src, size_t size, unsigned width, const int64_t *counts,
    size_t columns, size_t pages, const uint16_t *lut, const int64_t *offsets,
    uint8_t *dst, size_t count) {
    if ((width != 128 && width != 27) || !columns || offsets[0] != 0) return 0;
    size_t out = 0;
    for (size_t p = 0; p < pages; ++p) {
        const size_t n = counts[p % columns];
        size_t pos = offsets[p];
        const size_t end = offsets[p+1];
        if (n == 0 || n > count - out || n % width || end <= pos || end > size) return 0;
        uint32_t buffer = 0;
        unsigned bits = 0;
        for (size_t g = 0; g < n; g += width) {
            for (unsigned k = 0; k < width; ++k) {
                while (bits < 12 && pos < end) {
                    buffer = (buffer << 8) | src[pos++];
                    bits += 8;
                }
                const unsigned prefix = ((buffer << 12) >> bits) & 4095u;
                const unsigned item = lut[book(width,k) * 4096 + prefix];
                const unsigned length = item >> 8;
                if (!length || length > 12 || length > bits) return 0;
                dst[out++] = uint8_t(item);
                bits -= length;
            }
        }
        if (pos != end || bits >= 8 || (buffer & ((1u << bits) - 1))) return -1;
    }
    return out == count && size_t(offsets[pages]) == size;
}
