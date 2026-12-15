// Byte-addressed interleaved Huffman streams. Each thread decodes an independent
// page, producing a scalar partial dot or one stripe of a temporary GEMM matrix.
#include <stdint.h>
#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define RQ_INLINE __device__ __forceinline__
#else
#define RQ_INLINE inline
#endif

namespace rq_entropy {
// Two little-significance-first base words followed by 64 uint16 deltas.
RQ_INLINE uint32_t page_start(const uint16_t *offsets, unsigned page) {
    const uint16_t *block = offsets + (page >> 6) * 66u;
    return (uint32_t(block[0]) | (uint32_t(block[1]) << 16)) + block[2 + (page & 63u)];
}

RQ_INLINE unsigned main_leaf(const uint16_t *table, int entries, unsigned prefix) {
    unsigned item = table[prefix >> 4];
    if (item & 32768u) {
        int sub = int(item & 32767u) + int(prefix & 15);
        item = sub < entries ? table[sub] : 0;
    }
    return item;
}

// A 12- or 13-bit window usually contains two codes. Keep both 6-bit
// indices and their combined length in one 16-bit shared entry. A zero
// length means that only the first symbol fits. Its length replaces q1.
template<unsigned Width = 12>
RQ_INLINE uint16_t pair_entry(const uint16_t *table, int entries, unsigned prefix) {
    static_assert(Width == 12 || Width == 13);
    unsigned a = main_leaf(table, entries, prefix >> (Width-12));
    unsigned len = (a >> 8) & 15;
    unsigned second = prefix << len;
    unsigned b = main_leaf(table, entries, (second >> (Width-12)) & 4095);
    unsigned total = len + (b >> 8);
    unsigned tail = total <= Width ? ((b & 63) | (total << 6)) : len;
    return uint16_t((a & 63) | (tail << 6));
}

#ifdef __CUDACC__
// The next two compact symbols always fit in a 16-bit window. One extra
// aligned word stays in flight while the current two words are consumed.
struct Window {
    const uint8_t *data;
    unsigned size, offset, shift, hi, lo, next;

    RQ_INLINE unsigned load(unsigned i) const {
        if (i >= size) return 0;
        if (i + 4 <= size)
            return __byte_perm(*reinterpret_cast<const uint32_t *>(data + i), 0, 0x0123);
        unsigned v = 0;
        #pragma unroll
        for (unsigned k=0; k<4; ++k) v = (v << 8) | (i+k < size ? data[i+k] : 0);
        return v;
    }

    RQ_INLINE void init(unsigned start) {
        offset = start & ~3u;
        shift = (start & 3u) * 8;
        hi = load(offset);
        lo = load(offset + 4);
        next = load(offset + 8);
        offset += 12;
    }

    RQ_INLINE unsigned peek() const {
        return __funnelshift_l(lo, hi, shift);
    }

    RQ_INLINE unsigned after(unsigned count) const {
        unsigned pos = shift + count;
        return __funnelshift_l(pos >= 32 ? next : lo, pos >= 32 ? lo : hi, pos);
    }

    RQ_INLINE void consume(unsigned count) {
        shift += count;
        if (shift >= 32) {
            shift -= 32;
            hi = lo;
            lo = next;
            next = load(offset);
            offset += 4;
        }
    }
};

enum FastReader { Masks = 6, DirectPair = 7, Long128 = 8, Long256 = 9 };

template<unsigned Width>
__global__ void build_pairs(const uint16_t *table, int entries, uint16_t *out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = pair_entry<Width>(table, entries, i);
}

extern "C" const char *rq_prepare_pairs(const uint16_t *table, int entries,
        uint16_t *out, int width, cudaStream_t stream) {
    if (width == 12) build_pairs<12><<<16,256,0,stream>>>(table, entries, out);
    else if (width == 13) build_pairs<13><<<32,256,0,stream>>>(table, entries, out);
    else return "invalid pair table width";
    cudaError_t status = cudaGetLastError();
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

// Every thread owns one full 512-index page. Keep arithmetic in the
// original order, including rounding the two reconstructed weights to FP16
// separately before the FP32 dot product.
template<int Reader, bool Prepared = false>
__global__ void compact_scalar(const uint8_t *data, const uint16_t *offsets,
        const uint16_t *table, const void *scales, const __half *base, const __half *step,
        const float *book, const __half *x, float *out, int width, int rows,
        int group_size, unsigned size, unsigned levels, int entries, const uint16_t *prepared) {
    constexpr bool extended = Reader >= Long128;
    constexpr unsigned look = extended ? 13 : 12;
    __shared__ uint16_t primary[256];
    __shared__ float value[Reader >= DirectPair ? 64 : 256];
    extern __shared__ __align__(16) uint16_t pairs_table[];
    uint16_t *tree = extended ? pairs_table + (1u << look) : nullptr;
    unsigned tid = threadIdx.x, lane = tid & 31u;
    if constexpr (extended) {
        for (unsigned i=tid; i<unsigned(entries); i+=blockDim.x) tree[i]=table[i];
    } else {
        for (unsigned i=tid; i<256; i+=blockDim.x) {
            unsigned entry = table[i];
            primary[i] = entry;
            if constexpr (Reader < DirectPair) {
                unsigned q = entry & 255u;
                value[i] = book[q < levels ? q : 0];
            }
        }
    }
    if constexpr (Reader >= DirectPair) {
        if (tid < 64) value[tid]=book[tid < levels ? tid : 0];
    }
    if constexpr (Prepared) {
        // Eight 16-bit entries per aligned vector, copied in the same
        // barrier as the secondary tree and centroids.
        auto to = reinterpret_cast<uint4 *>(pairs_table);
        auto from = reinterpret_cast<const uint4 *>(prepared);
        for (unsigned i=tid; i<(1u << look)/8; i+=blockDim.x) to[i]=from[i];
    }
    __syncthreads();
    unsigned low_mask = 0, high_mask = 0, shortest = 0;
    bool regular = false;
    if constexpr (Reader == Masks) {
        // Two warp ballots encode 32 lengths in registers where each
        // five-bit prefix fixes a length within four adjacent lengths.
        shortest = primary[0] >> 8;
        unsigned delta = (primary[lane*8] >> 8) - shortest;
        regular = __all_sync(0xffffffffu, shortest <= 5 && delta < 4 &&
            (primary[lane*8] >> 8) == (primary[lane*8+7] >> 8));
        low_mask = __ballot_sync(0xffffffffu, delta & 1);
        high_mask = __ballot_sync(0xffffffffu, delta & 2);
    }
    if constexpr (Reader >= DirectPair && !Prepared) {
        for (unsigned i=tid; i<(1u << look); i+=blockDim.x)
            pairs_table[i] = extended ? pair_entry<look>(tree,entries,i) : pair_entry(primary,256,i);
        __syncthreads();
    }
    const unsigned pages = unsigned(width) / 512;
    unsigned index = blockIdx.x * blockDim.x + tid;
    if (index >= unsigned(rows) * pages) return;
    unsigned row = index % unsigned(rows);
    unsigned col = index / unsigned(rows);
    unsigned page = row * pages + col;
    Window reader{data, size};
    reader.init(page_start(offsets, page));
    auto input = reinterpret_cast<const __half2 *>(x) + col * 256;
    float acc = 0.f;
    for (unsigned g=0; g<4; ++g) {
        unsigned i = page * 4 + g;
        float scale;
        if (base) {
            unsigned j = group_size == 256 ? i >> 8 : i / unsigned(group_size);
            float code = float(static_cast<const uint8_t *>(scales)[i]);
            scale = __fadd_rn(float(base[j]), __fmul_rn(float(step[j]), code));
        } else {
            scale = float(static_cast<const __half *>(scales)[i]);
        }
        #pragma unroll 4
        for (unsigned c=0; c<64; c+=2) {
            // Up to four symbols fit in the 32-bit window, so we can
            // amortise the refill and divergence across two pair lookups.
            unsigned window = reader.peek(), consumed = 0;
            #pragma unroll
            for (unsigned j=0; j<2; ++j) {
                unsigned bits = window >> 16, a = bits >> 8, b, count;
                if constexpr (Reader >= DirectPair) {
                    unsigned item = pairs_table[window >> (32-look)];
                    a = item & 63;
                    b = (item >> 6) & 63;
                    count = item >> 12;
                    if (!count) {
                        unsigned n = b & 15u;
                        unsigned extra = extended ? main_leaf(tree,entries,(window << n) >> 20)
                                                  : primary[((bits << n) >> 8) & 255u];
                        b = extra & 63u;
                        count = n + (extra >> 8);
                    }
                } else if (regular) {
                    unsigned k = a >> 3;
                    unsigned n = shortest + ((low_mask >> k) & 1) + ((high_mask >> k) & 1)*2;
                    b = ((bits << n) >> 8) & 255;
                    k = b >> 3;
                    count = n + shortest + ((low_mask >> k) & 1) + ((high_mask >> k) & 1)*2;
                } else {
                    unsigned n = (primary[a] >> 8) & 15u;
                    b = ((bits << n) >> 8) & 255;
                    count = n + (primary[b] >> 8);
                }
                consumed += count;
                if (j == 0)
                    window = extended ? reader.after(count) : (window << count);
                float2 weights = __half22float2(__floats2half2_rn(value[a]*scale,value[b]*scale));
                float2 input_pair = __half22float2(input[g*64+c+j]);
                acc += input_pair.x * weights.x;
                acc += input_pair.y * weights.y;
            }
            if constexpr (extended) {
                // Four long codes can span two aligned word boundaries.
                if (reader.shift + consumed >= 64) {
                    reader.consume(32);
                    consumed -= 32;
                }
            }
            reader.consume(consumed);
        }
    }
    out[page] = acc;
}
#endif


// IDs match entropy_cuda.VARIANTS. All non-baseline modes use aligned loads.
enum Decoder { Baseline = 0, Words = 1, Packed = 3, Ahead = 4, Warp = 5 };
template<int Mode> struct PageReader {
    const uint8_t *data;
    const uint16_t *table;
    int size, entries;
    int64_t bit;
    uint64_t cache = 0;
    int available = 0;
    unsigned ahead = 0;

    RQ_INLINE unsigned word(int64_t i) const {
#ifdef __CUDACC__
        if constexpr (Mode != Baseline) {
            if (i + 4 <= size && !(uintptr_t(data) & 3u))
                return __byte_perm(*reinterpret_cast<const uint32_t *>(data + i), 0, 0x0123);
        }
#endif
        unsigned v=0;
        #pragma unroll
        for (int j=0; j<4; ++j) v=(v<<8) | (i+j<size ? data[i+j] : 0);
        return v;
    }

    RQ_INLINE void prime() {
        if constexpr (Mode != Baseline) {
            int64_t aligned = bit & ~int64_t(31);
            cache = word(aligned >> 3);
            available = 32 - int(bit - aligned);
            bit = aligned + 32;
            if constexpr (Mode == Ahead) {
                ahead = word(bit >> 3);
                bit += 32;
            }
        }
    }

    RQ_INLINE unsigned peek() {
        // Refill four bytes at a time, independently of the code lengths.
        // Bytes past a page boundary cannot affect its last complete prefix.
        if (available < 12) {
            if constexpr (Mode == Ahead) {
                cache = (cache << 32) | ahead;
                ahead = word(bit >> 3);
            } else {
                cache = (cache << 32) | word(bit >> 3);
            }
            bit += 32;
            available += 32;
        }
        return unsigned(cache >> (available-12)) & 4095;
    }

    RQ_INLINE unsigned symbol(unsigned book) {
        unsigned prefix = peek();
        unsigned item = table[book * 256 + (prefix >> 4)];
        if (item & 32768u) {
            int sub = int(item & 32767u) + int(prefix & 15);
            item = sub < entries ? table[sub] : 0;
        }
        available -= int(item >> 8);
        return item & 255;
    }

    RQ_INLINE unsigned pair() {
        unsigned item = table[entries + peek()];
        if (item >> 12) {
            available -= int(item >> 12);
            return item;
        }
        available -= int(item >> 6);
        return (item & 63) | (symbol(0) << 6);
    }
};

// PTQ1_0 lane order follows PrismML-Eng/llama.cpp, see trits.py.
RQ_INLINE int column(int lane, int digit) {
    if (lane < 16) return lane + digit * 16;
    if (lane < 24) return lane + 64 + digit * 8;
    return lane + 96 + digit * 2;
}

// Inverse PTQ1_0 lane order for a contiguous row segment. The multiply
// skips directly to the selected digit without rounding the packed byte.
RQ_INLINE unsigned trit_at(const unsigned *lanes, int c) {
    int lane = c < 80 ? (c & 15) : c < 120 ? 16 + (c & 7) : 24 + (c & 1);
    int d = c < 80 ? c / 16 : c < 120 ? (c-80)/8 : (c-120)/2;
    unsigned skip = d == 0 ? 1u : d == 1 ? 3u : d == 2 ? 9u : d == 3 ? 27u : 81u;
    return ((lanes[lane] * skip & 255u) * 3u) >> 8;
}

#ifdef __CUDACC__
// Same four-register signed 128-wide transform as scalar_kernel.cu. All
// arithmetic stays FP32 until the final activation cast.
template<class T>
__global__ void rotate128(const T *x, T *rotated, const int8_t *signs,
                          int width, int groups) {
    int lane = int(threadIdx.x) & 31;
    int group = int(blockIdx.x)*4 + int(threadIdx.x)/32;
    if (group >= groups) return;
    int64_t start = int64_t(group)*128 + lane;
    int col = int(start % width);
    float v[4];
    #pragma unroll
    for (int i=0; i<4; ++i) {
        float w = float(x[start + i*32]) * signs[col + i*32];
        #pragma unroll
        for (int stride=1; stride<32; stride*=2) {
            float other=__shfl_xor_sync(0xffffffffu, w, stride);
            w = (lane & stride) ? other-w : w+other;
        }
        v[i]=w;
    }
    const float a=v[0]+v[1], b=v[0]-v[1], c=v[2]+v[3], d=v[2]-v[3];
    constexpr float norm=0.08838834764831844f;
    rotated[start] = T((a+c)*norm);
    rotated[start+32] = T((b+d)*norm);
    rotated[start+64] = T((a-c)*norm);
    rotated[start+96] = T((b-d)*norm);
}

template<class T, bool Dot>
__device__ __forceinline__ void emit(const T *x, T *dst, int col, float v, float &acc) {
    T w = T(v); // Match portable F.linear's weight rounding before multiplication.
    if constexpr (Dot) acc += float(x[col]) * float(w);
    else dst[col] = w;
}

// Complete FP16 warps consume the same page of 32 rows. Stage just 16
// columns per warp, then each half warp writes a contiguous row segment.
template<class T>
__device__ __forceinline__ void store_tile(const T *tile, T *dst, int width, int lane) {
    __syncwarp();
    #pragma unroll
    for (int r=0; r<32; r+=2) {
        int from = r + (lane >> 4);
        int c = lane & 15;
        dst[int64_t(from-lane)*width + c] = tile[c*34 + from];
    }
    __syncwarp();
}

template<class T, bool Trits, bool Dot, int Mode>
__global__ void process(const uint8_t *data, const uint16_t *offsets, const uint16_t *table,
                        const void *scales, const __half *base, const __half *step,
                        const float *book, const T *x, void *out, int width, int rows,
                        int group_size, int size, int entries, int levels) {
    constexpr int stripe = Trits ? 8 : 4;
    extern __shared__ __align__(4) uint16_t local[];
    constexpr bool pairs = Mode >= Packed && !Trits;
    if constexpr (Mode == Ahead && !Trits) {
        auto shared_book = reinterpret_cast<float *>(local + ((entries + 4097) & ~1));
        if (int(threadIdx.x) < levels) shared_book[threadIdx.x] = book[threadIdx.x];
        book = shared_book;
    }
    for (int i=int(threadIdx.x); i<entries; i+=int(blockDim.x)) local[i]=table[i];
    if constexpr (pairs) {
        for (int i=int(threadIdx.x); i<4096; i+=int(blockDim.x))
            local[entries+i]=pair_entry(table,entries,i);
    }
    __syncthreads();
    const int groups = (width + 127) / 128;
    const int pages = (groups + stripe - 1) / stripe;
    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= rows * pages) return;
    // Column order gives every lane in the warp the same input range and
    // trip count, including the partial last page of a 2,560-wide layer.
    constexpr bool columns = Mode != Baseline;
    const int row = columns ? index % rows : index / pages;
    const int col = columns ? index / rows : index % pages;
    const int page = row * pages + col;
    const int start = col * stripe;
    PageReader<Mode> reader{data, local, size, entries, int64_t(page_start(offsets, page)) * 8};
    reader.prime();
    T *dst = nullptr;
    if constexpr (!Dot) dst = static_cast<T *>(out) + int64_t(row)*width;
    const int thread = int(threadIdx.x) & 31;
    T *tile = nullptr;
    if constexpr (Mode == Warp) {
        tile = reinterpret_cast<T *>(local + entries + (Trits ? 0 : 4096))
            + int(threadIdx.x / 32) * 16 * 34;
    }
    float acc = 0.0f;
    for (int g = start; g < start + stripe && g < groups; ++g) {
        const int64_t i = int64_t(row) * groups + g;
        if constexpr (Trits) {
            // Decode all 26 packed lanes before their scale.
            unsigned lanes[26];
            #pragma unroll
            for (int lane = 0; lane < 26; ++lane)
                lanes[lane] = reader.symbol(lane >= 24);
            unsigned lo = static_cast<const uint8_t *>(scales)[i];
            unsigned bits = lo | (reader.symbol(2) << 8);
            float scale = __half2float(__ushort_as_half(bits));
            if constexpr (Mode == Warp) {
                #pragma unroll
                for (int start = 0; start < 128; start += 16) {
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        int digit = int(trit_at(lanes, start+c));
                        tile[c*34 + thread] = T((digit - 1) * scale);
                    }
                    store_tile(tile, dst + g*128 + start, width, thread);
                }
                continue;
            }
            #pragma unroll
            for (int lane = 0; lane < 26; ++lane) {
                unsigned value = lanes[lane];
                #pragma unroll
                for (int d = 0; d < 5; ++d) {
                    if (d == 4 && lane >= 24) continue;
                    int c = g * 128 + column(lane, d);
                    value = (value & 255u) * 3u;
                    float weight = (int(value >> 8) - 1) * scale;
                    if (c < width) emit<T, Dot>(x, dst, c, weight, acc);
                }
            }
        } else {
            float scale;
            if (base) {
                const int64_t j = i / group_size;
                float code = float(static_cast<const uint8_t *>(scales)[i]);
                scale = __fadd_rn(float(base[j]), __fmul_rn(float(step[j]), code));
            } else {
                scale = float(static_cast<const __half *>(scales)[i]);
            }
            if constexpr (Mode == Warp) {
                for (int start = 0; start < 128; start += 16) {
                    #pragma unroll
                    for (int c = 0; c < 16; c += 2) {
                        unsigned items = reader.pair();
                        #pragma unroll
                        for (int k=0; k<2; ++k) {
                            unsigned q = (items >> (6*k)) & 63;
                            tile[(c+k)*34 + thread] = T(book[q < unsigned(levels) ? q : 0] * scale);
                        }
                    }
                    store_tile(tile, dst + g*128 + start, width, thread);
                }
                continue;
            }
            constexpr int batch = pairs ? 2 : 1;
            #pragma unroll 4
            for (int c = 0; c < 128; c += batch) {
                unsigned items = pairs ? reader.pair() : reader.symbol(0);
                #pragma unroll
                for (int k=0; k<batch; ++k) {
                    unsigned q = pairs ? ((items >> (6*k)) & 63) : items;
                    float w = book[q < unsigned(levels) ? q : 0] * scale;
                    int col = g * 128 + c + k;
                    if (col < width) emit<T, Dot>(x, dst, col, w, acc);
                }
            }
        }
    }
    if constexpr (Dot) static_cast<float *>(out)[page] = acc;
}

extern "C" const char *rq_entropy_linear(
    const uint8_t *data, const uint16_t *offsets, const uint16_t *table,
    const void *scales, const __half *base, const __half *step, const float *book,
    const void *x, void *out, const void *raw, void *rotated, const int8_t *signs,
    const uint16_t *prepared, int width, int rows, int group_size, int size, int entries, int levels,
    int half_input, int device, int groups, int variant, cudaStream_t stream) {
    cudaError_t status = cudaSetDevice(device);
    if (status != cudaSuccess) return cudaGetErrorString(status);
    if (groups) {
        const int grid = (groups+3)/4;
        if (half_input) rotate128<<<grid,128,0,stream>>>(static_cast<const __half *>(raw),
            static_cast<__half *>(rotated),signs,width,groups);
        else rotate128<<<grid,128,0,stream>>>(static_cast<const float *>(raw),
            static_cast<float *>(rotated),signs,width,groups);
        status = cudaGetLastError();
        if (status != cudaSuccess) return cudaGetErrorString(status);
    }
    const int stripe = book ? 4 : 8;
    const int pages = ((width + 127) / 128 + stripe - 1) / stripe;
    // Only dispatch specialised kernels on the full FP16 tiles used for
    // tuning. Warp tiles require 32 live threads for both barriers.
    if (!half_input || rows % 32 || width % 128 || (book && levels > 64))
        variant = Baseline;
    if ((x && variant == Warp) || (!x && variant != Warp) ||
        ((variant == Packed || variant == Ahead) && !book))
        variant = Baseline;
    if (variant >= Masks && x && book && (entries == 256 || variant >= Long128) &&
        width % 512 == 0 && !(uintptr_t(data) & 3u) && !(uintptr_t(x) & 3u) &&
        int64_t(rows) * pages < (1LL << 30)) {
        const int threads = variant == DirectPair ? 64 : variant == Long128 ? 128 : 256;
        const int blocks = (rows * pages + threads - 1) / threads;
        #define FAST(MODE, EXTRA, PREPARED) compact_scalar<MODE,PREPARED><<<blocks,threads,EXTRA,stream>>>( \
            data, offsets, table, scales, base, step, book, static_cast<const __half *>(x), \
            static_cast<float *>(out), width, rows, group_size, size, levels, entries, prepared)
        if (variant == Masks) FAST(Masks, 0, false);
        else if (variant == DirectPair && prepared) FAST(DirectPair, 8192, true);
        else if (variant == DirectPair) FAST(DirectPair, 8192, false);
        else if (prepared) FAST(Long128, 16384 + 2*entries, true);
        else FAST(Long128, 16384 + 2*entries, false);
        status = cudaGetLastError();
        return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
    }
    if (variant >= Masks) variant = Baseline;
    const int threads = variant == Warp || variant == Ahead ? 64 :
                        variant == Packed ? 256 : (rows * pages < 5120 ? 64 : 128);
    const int blocks = int((int64_t(rows) * pages + threads-1) / threads);
    int scratch = 2 * entries;
    if (variant >= Packed && book) scratch += 2 * 4096;
    if (variant == Ahead) scratch += 4 * levels + 2;
    if (variant == Warp) scratch += 2 * (threads / 32) * 16 * 34;
    #define LAUNCH(T, TRIT, DOT, MODE) process<T, TRIT, DOT, MODE><<<blocks, threads, scratch, stream>>>( \
        data, offsets, table, scales, base, step, book, static_cast<const T *>(x), \
        out, width, rows, group_size, size, entries, levels)
    #define ORIGINAL(T) do { \
        if (book) { \
            if (x) LAUNCH(T, false, true, Baseline); else LAUNCH(T, false, false, Baseline); \
        } else { \
            if (x) LAUNCH(T, true, true, Baseline); else LAUNCH(T, true, false, Baseline); \
        } \
    } while (0)
    if (variant == Warp && !book) LAUNCH(__half, true, false, Warp);
    else if (variant == Warp) LAUNCH(__half, false, false, Warp);
    else if (variant == Ahead) LAUNCH(__half, false, true, Ahead);
    else if (variant == Packed) LAUNCH(__half, false, true, Packed);
    else if (variant == Words && !book) LAUNCH(__half, true, true, Words);
    else if (variant == Words) LAUNCH(__half, false, true, Words);
    else if (half_input) ORIGINAL(__half);
    else ORIGINAL(float);
    status = cudaGetLastError();
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}
#endif
}  // namespace rq_entropy
