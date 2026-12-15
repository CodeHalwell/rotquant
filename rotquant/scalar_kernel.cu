// LSB-first RotQuant scalar projections. Keep the rotation in registers and
// reuse a decoded weight across tokens or a rotated token across rows.
#include <stdint.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#define RQ_INLINE __device__ __forceinline__
#else
#define RQ_INLINE inline
#endif

namespace scalar {
RQ_INLINE unsigned code(const uint32_t *group, int col, int bits) {
    const unsigned pos = unsigned(col * bits);
    const unsigned index = pos >> 5;
    const unsigned shift = pos & 31;
    unsigned x = group[index] >> shift;
    if (shift + bits > 32) x |= group[index+1] << (32 - shift);
    return x & ((1u << bits) - 1);
}

// A quarter of a 128-column W6 group occupies exactly six words.
RQ_INLINE unsigned w6_word(unsigned lane, unsigned quarter) {
    return quarter * 6 + ((lane * 6) >> 5);
}

RQ_INLINE unsigned w6_code(unsigned lo, unsigned hi, unsigned lane) {
    const unsigned shift = (6 * lane) & 31;
#ifdef __CUDACC__
    return __funnelshift_r(lo, hi, shift) & 63u;
#else
    return unsigned(((uint64_t(hi) << 32 | lo) >> shift) & 63u);
#endif
}

RQ_INLINE void butterfly(float &a, float &b) {
    const float x = a, y = b;
    a = x + y;
    b = x - y;
}

#ifdef __CUDACC__
constexpr int threads = 128;
constexpr int warps = threads / 32;
constexpr unsigned all_lanes = 0xffffffffu;
constexpr float norm = 0.08838834764831844f;

struct Params {
    const uint32_t *words;
    const void *scales;
    const __half *offsets, *steps;
    const float *book;
    const int8_t *signs;
    const int64_t *chunks;
    int tokens, width, rows, bits, scale_block, chunk_rows;
    bool inverse;
};

// A warp holds a full 128-channel transform, with one quarter in each
// of the four registers. Identical order for the inverse vocabulary FWHT.
RQ_INLINE void hadamard(float (&x)[4], int lane) {
    #pragma unroll
    for (int stride=1; stride<32; stride*=2) {
        #pragma unroll
        for (int i=0; i<4; ++i) {
            const float other = __shfl_xor_sync(all_lanes, x[i], stride);
            x[i] = (lane & stride) ? other - x[i] : x[i] + other;
        }
    }
    butterfly(x[0], x[1]);
    butterfly(x[2], x[3]);
    butterfly(x[0], x[2]);
    butterfly(x[1], x[3]);
}

template<class T>
RQ_INLINE float rounded(float v) { return float(T(v)); }

template<bool Replay = false>
RQ_INLINE void unpack_group(const Params &p, const uint32_t *packed, const void *scales,
                            const float *book, int64_t index, int lane, float (&w)[4]) {
    float scale = 0.f;
    if (lane == 0) {
        if (p.offsets) {
            const int64_t meta = index / p.scale_block;
            scale = float(p.offsets[meta]) + float(p.steps[meta]) *
                static_cast<const uint8_t *>(scales)[index];
        } else {
            scale = float(static_cast<const __half *>(scales)[index]);
        }
    }
    scale = __shfl_sync(all_lanes, scale, 0);
    const uint32_t *words = packed + index * (4 * p.bits);
    #pragma unroll
    for (int i=0; i<4; ++i) {
        const float value = book[code(words, lane + 32*i, p.bits)];
        // Torch rounds the decoded FP32 weights before the first butterfly.
        w[i] = Replay ? __fmul_rn(value, scale) : value * scale;
    }
    if (p.inverse) hadamard(w, lane);
}

// Fetch one 96-byte group cooperatively. Retain the generic kernel's
// quarter/lane assignment, FP32 FWHT order and final FP16 weight rounding.
RQ_INLINE void unpack_head_w6(const uint32_t *packed, const void *scales, const float *book,
                              int64_t index, int lane, float (&w)[4]) {
    const unsigned word = lane < 24 ? packed[index * 24 + lane] : 0u;
    const float scale = float(static_cast<const __half *>(scales)[index]);
    #pragma unroll
    for (int i=0; i<4; ++i) {
        const unsigned base = w6_word(lane, i);
        const unsigned lo = __shfl_sync(all_lanes, word, base);
        // Lane 24 supplies zero for the unused high bits of the final code.
        const unsigned hi = __shfl_sync(all_lanes, word, base + 1);
        w[i] = book[w6_code(lo, hi, lane)] * scale;
    }
    hadamard(w, lane);
}

// One warp per group of a generated token. Guard before indexing the pointer
// table, including for invalid int64 IDs that would wrap if cast to int.
__global__ void lookup_w6(Params p, const void *ids, bool wide, __half *out) {
    const int64_t id = wide ? *static_cast<const int64_t *>(ids)
                            : *static_cast<const int32_t *>(ids);
    const int lane = threadIdx.x % 32;
    const int g = blockIdx.x * warps + threadIdx.x / 32;
    const int groups = p.width / 128;
    if (g >= groups) return;
    if (id < 0 || id >= p.rows) {
        #pragma unroll
        for (int i=0; i<4; ++i) out[g*128 + lane + 32*i] = __ushort_as_half(0x7e00);
        return;
    }
    const int chunk = int(id) / p.chunk_rows;
    const int row = int(id) - chunk*p.chunk_rows;
    const auto *packed = reinterpret_cast<const uint32_t *>(p.chunks[2*chunk]);
    const auto *scales = reinterpret_cast<const __half *>(p.chunks[2*chunk+1]);
    float w[4];
    unpack_group<true>(p, packed, scales, p.book, int64_t(row)*groups+g, lane, w);
    #pragma unroll
    for (int i=0; i<4; ++i) {
        const int col = g*128 + lane + 32*i;
        out[col] = __float2half_rn(w[i] * norm * p.signs[col]);
    }
}

extern "C" const char *rq_lookup_w6(
    const void *ids, const int64_t *chunks, const float *book, const int8_t *signs, __half *out,
    int wide, int width, int rows, int chunk_rows, cudaStream_t stream) {
    if (!ids || !chunks || !book || !signs || !out || width<=0 || width%128 ||
        rows<1 || chunk_rows<1) return "invalid W6 lookup";
    Params p = {nullptr, nullptr, nullptr, nullptr, book, signs, chunks, 1, width,
                rows, 6, 1, chunk_rows, true};
    lookup_w6<<<(width/128+warps-1)/warps,threads,0,stream>>>(p, ids, bool(wide), out);
    const cudaError_t status = cudaGetLastError();
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

// One warp per group, writing only the FP16 operands for the original
// cuBLAS call. Append the input transform once alongside the first chunk.
__global__ void reconstruct(Params p, const __half *x, __half *rotated, __half *dense) {
    const int lane = threadIdx.x % 32;
    const int groups = p.width / 128;
    const int64_t weights = int64_t(p.rows) * groups;
    const int64_t total = weights + (rotated ? int64_t(p.tokens) * groups : 0);
    for (int64_t g = int64_t(blockIdx.x) * warps + threadIdx.x / 32;
         g < total; g += gridDim.x * warps) {
        const int col = int(g % groups) * 128 + lane;
        float v[4];
        if (g < weights) {
            unpack_group<true>(p, p.words, p.scales, p.book, g, lane, v);
            #pragma unroll
            for (int i=0; i<4; ++i)
                dense[g*128 + lane + 32*i] = __float2half_rn(
                    p.inverse ? v[i] * norm * p.signs[col+32*i] : v[i]);
        } else {
            const int64_t base = (g-weights)*128 + lane;
            #pragma unroll
            for (int i=0; i<4; ++i) v[i] = float(x[base+32*i]) * p.signs[col+32*i];
            hadamard(v, lane);
            #pragma unroll
            for (int i=0; i<4; ++i) rotated[base+32*i] = __float2half_rn(v[i] * norm);
        }
    }
}

template<class T, int Tokens, int Rows, bool HeadW6 = false>
__global__ void project(Params p, const T *x, const T *bias, T *out) {
    const int lane = threadIdx.x % 32;
    const int row0 = int(blockIdx.x) * warps * Rows + int(threadIdx.x) / 32;
    const int start = int(blockIdx.y) * Tokens;
    const int groups = p.width / 128;
    const bool inverse = HeadW6 || p.inverse;
    __shared__ float book[HeadW6 ? 64 : 256];
    for (int i = threadIdx.x; i < (HeadW6 ? 64 : (1 << p.bits)); i += threads)
        book[i] = p.book[i];
    __syncthreads();
    if (row0 >= p.rows) return;

    // Each chunk can have its own allocation; address it without joining
    // the full vocabulary or launching a separate GEMV for each chunk.
    const uint32_t *packed[Rows];
    const void *scales[Rows];
    int64_t group0[Rows];
    #pragma unroll
    for (int r=0; r<Rows; ++r) {
        int row = row0 + r * warps;
        if (row >= p.rows) row = row0;
        if (p.chunks) {
            const int chunk = row / p.chunk_rows;
            packed[r] = reinterpret_cast<const uint32_t *>(p.chunks[2 * chunk]);
            scales[r] = reinterpret_cast<const void *>(p.chunks[2 * chunk + 1]);
            row -= chunk * p.chunk_rows;
        } else {
            packed[r] = p.words;
            scales[r] = p.scales;
        }
        group0[r] = int64_t(row) * groups;
    }
    float acc[Rows][Tokens] = {};
    for (int g=0; g<groups; ++g) {
        const int col = g * 128 + lane;
        float a[Tokens][4];
        #pragma unroll
        for (int t=0; t<Tokens; ++t) {
            #pragma unroll
            for (int i=0; i<4; ++i) {
                const int c = col + 32*i;
                const float v = start+t < p.tokens ? float(x[int64_t(start+t) * p.width + c]) : 0.f;
                a[t][i] = inverse ? v : v * p.signs[c];
            }
            if (!inverse) {
                hadamard(a[t], lane);
                #pragma unroll
                for (int i=0; i<4; ++i) a[t][i] = rounded<T>(a[t][i] * norm);
            }
        }

        #pragma unroll
        for (int r=0; r<Rows; ++r) {
            if (row0 + r * warps >= p.rows) break;
            float w[4];
            if constexpr (HeadW6)
                unpack_head_w6(packed[r], scales[r], book, group0[r]+g, lane, w);
            else
                unpack_group(p, packed[r], scales[r], book, group0[r]+g, lane, w);
            #pragma unroll
            for (int i=0; i<4; ++i) {
                const float weight = rounded<T>(inverse ? (w[i] * norm) * p.signs[col + i*32] : w[i]);
                #pragma unroll
                for (int t=0; t<Tokens; ++t) acc[r][t] += a[t][i] * weight;
            }
        }
    }
    #pragma unroll
    for (int r=0; r<Rows; ++r) {
        int row = row0 + r*warps;
        if (row >= p.rows) break;
        #pragma unroll
        for (int t=0; t<Tokens; ++t) {
            float y = acc[r][t];
            #pragma unroll
            for (int i=16; i; i/=2) y += __shfl_down_sync(all_lanes, y, i);
            if (lane == 0 && start+t < p.tokens)
                out[int64_t(start+t) * p.rows + row] = T(y + (bias ? float(bias[row]) : 0.f));
        }
    }
}

// One warp per pre-reconstructed FP16 row. Keep project<__half,1,2,true>'s
// exact lane assignment, FP32 accumulation order and final reduction tree.
template<int FixedWidth>
__global__ void cached_head(const __half *x, const __half *weight, __half *out,
                            int rows, int width) {
    const int lane = threadIdx.x % 32;
    const int row = int(blockIdx.x) * warps + int(threadIdx.x) / 32;
    if (row >= rows) return;
    const int n = FixedWidth ? FixedWidth : width;
    const __half *w = weight + int64_t(row) * n;
    float y = 0.f;
    // Issue independent coalesced loads without splitting the accumulator.
    #pragma unroll 4
    for (int g=0; g<n/128; ++g) {
        #pragma unroll
        for (int i=0; i<4; ++i) {
            const int col = 128*g + 32*i + lane;
            y += float(x[col]) * float(w[col]);
        }
    }
    #pragma unroll
    for (int i=16; i; i/=2) y += __shfl_down_sync(all_lanes, y, i);
    if (lane == 0) out[row] = __float2half_rn(y + 0.f);
}

extern "C" const char *rq_cached_head(const __half *x, const __half *weight,
                                      __half *out, int rows, int width, cudaStream_t stream) {
    if (!x || !weight || !out || rows<=0 || width<=0 || width%128)
        return "invalid cached head projection";
    const int blocks = 1 + (rows - 1) / warps;
    if (width == 2560)
        cached_head<2560><<<blocks,threads,0,stream>>>(x, weight, out, rows, width);
    else
        cached_head<0><<<blocks,threads,0,stream>>>(x, weight, out, rows, width);
    const cudaError_t status = cudaGetLastError();
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

// Tensor Core prefill: one decoded 32x128 tile serves 32 prompt tokens.
// Each warp computes one 16x16 quadrant. A 16-half skew keeps shared rows
// 32-byte aligned while staggering their starting banks.
namespace wmma = nvcuda::wmma;
__global__ void prefill(Params p, const __half *x, const __half *bias, __half *out) {
    constexpr int pitch = 144;
    __shared__ __align__(32) __half acts[32][pitch];
    __shared__ __align__(32) __half weights[32][pitch];
    __shared__ __align__(32) float sums[32][32];
    __shared__ float book[256];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row0 = int(blockIdx.x) * 32, start = int(blockIdx.y) * 32;
    const int warp_x = (warp % 2) * 16, warp_y = (warp / 2) * 16;
    const int groups = p.width / 128;
    for (int i=threadIdx.x; i<(1<<p.bits); i+=threads) book[i] = p.book[i];
    __syncthreads();
    wmma::fragment<wmma::accumulator,16,16,16,float> acc;
    wmma::fill_fragment(acc, 0.f);
    for (int g=0; g<groups; ++g) {
        const int col = g * 128 + lane;
        for (int j=warp; j<32; j+=warps) {
            const int row = row0 + j;
            float v[4], w[4] = {};
            #pragma unroll
            for (int i=0; i<4; ++i) {
                const int c = col + 32*i;
                v[i] = start+j < p.tokens ? float(x[int64_t(start+j)*p.width + c]) : 0.f;
                if (!p.inverse) v[i] *= p.signs[c];
            }
            if (!p.inverse) hadamard(v, lane);
            if (row < p.rows) {
                const int chunk = p.chunks ? row / p.chunk_rows : 0;
                const uint32_t *words = p.chunks ?
                    reinterpret_cast<const uint32_t *>(p.chunks[2*chunk]) : p.words;
                const void *scales = p.chunks ?
                    reinterpret_cast<const void *>(p.chunks[2*chunk+1]) : p.scales;
                unpack_group(p, words, scales, book, int64_t(row - chunk*p.chunk_rows)*groups+g,
                             lane, w);
            }
            #pragma unroll
            for (int i=0; i<4; ++i) {
                acts[j][lane+32*i] = __float2half_rn(p.inverse ? v[i] : v[i]*norm);
                weights[j][lane+32*i] = __float2half_rn(
                    p.inverse ? w[i]*norm*p.signs[col+32*i] : w[i]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k=0; k<128; k+=16) {
            wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> a;
            wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::col_major> b;
            wmma::load_matrix_sync(a, &acts[warp_y][k], pitch);
            wmma::load_matrix_sync(b, &weights[warp_x][k], pitch);
            wmma::mma_sync(acc, a, b, acc);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&sums[warp_y][warp_x], acc, 32, wmma::mem_row_major);
    __syncthreads();
    const int row = row0 + lane;
    if (row < p.rows) {
        const float add = bias ? float(bias[row]) : 0.f;
        for (int j=warp; j<32 && start+j<p.tokens; j+=warps) {
            out[int64_t(start+j)*p.rows + row] = __float2half_rn(sums[j][lane]+add);
        }
    }
}

template<class T, int Tokens, int Rows>
void launch(Params p, const void *x, const void *bias, void *out, cudaStream_t stream) {
    const dim3 grid((p.rows+warps*Rows-1)/(warps*Rows), (p.tokens+Tokens-1)/Tokens);
    project<T,Tokens,Rows><<<grid,threads,0,stream>>>(p, static_cast<const T *>(x),
        static_cast<const T *>(bias), static_cast<T *>(out));
}

extern "C" const char *rq_scalar(
    const void *x, const uint32_t *words, const void *scales, const __half *offsets,
    const __half *steps, const float *book, const int8_t *signs, const void *bias,
    void *out, const int64_t *chunks, __half *rotated, int tokens, int width, int rows, int bits,
    int scale_block, int chunk_rows, int inverse, int fp16, int replay, int head_w6,
    int device, cudaStream_t stream) {
    if (!x || !words || !scales || !book || !signs || !out || width<=0 || width%128 ||
        tokens<1 || tokens>65535*4 || rows<1 || rows>INT32_MAX-32 ||
        bits<2 || bits>8 || scale_block<1 || bool(offsets)!=bool(steps) ||
        (head_w6 && (tokens != 1 || bits != 6 || !inverse || !fp16 || offsets || bias || replay)) ||
        (replay && (!fp16 || chunks || bias || (rotated && inverse))) ||
        (chunks && (chunk_rows<1 || offsets))) return "invalid scalar projection";
    cudaError_t status = cudaSetDevice(device);
    if (status!=cudaSuccess) return cudaGetErrorString(status);
    Params p = {words, scales, offsets, steps, book, signs, chunks, tokens, width,
                rows, bits, scale_block, chunk_rows, bool(inverse)};
    if (head_w6) {
        // Two independent rows hide shuffle latency while limiting register pressure.
        constexpr int tile = 2 * warps;
        project<__half,1,2,true><<<(rows+tile-1)/tile,threads,0,stream>>>(
            p, static_cast<const __half *>(x), nullptr, static_cast<__half *>(out));
    } else if (replay) {
        const int64_t total = (int64_t(rows) + (rotated ? tokens : 0)) * (width / 128);
        const int64_t blocks = (total + warps - 1) / warps;
        const int grid = blocks > 65535 ? 65535 : int(blocks);
        reconstruct<<<grid,threads,0,stream>>>(p, static_cast<const __half *>(x),
            rotated, static_cast<__half *>(out));
    } else if (tokens >= 16 && fp16) {
        const dim3 grid((rows+31)/32, (tokens+31)/32);
        prefill<<<grid,threads,0,stream>>>(p, static_cast<const __half *>(x),
            static_cast<const __half *>(bias), static_cast<__half *>(out));
    } else if (tokens >= 4) {
        if (fp16) launch<__half,4,1>(p,x,bias,out,stream);
        else launch<float,4,1>(p,x,bias,out,stream);
    } else {
        if (fp16) launch<__half,1,4>(p,x,bias,out,stream);
        else launch<float,1,4>(p,x,bias,out,stream);
    }
    status = cudaGetLastError();
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}
#endif
}  // namespace scalar
