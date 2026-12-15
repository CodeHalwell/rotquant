// Qwen4 routed MLP only. Descriptor fields are byte offsets into a single
// immutable arena, followed by code width and affine scale block length.
#include <stdint.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define MOE_INLINE __device__ __forceinline__
#else
#define MOE_INLINE inline
#endif

namespace moe {
struct Matrix {
    int words, scales, offsets, steps, book, signs, bits, scale_block;
};
static_assert(sizeof(Matrix) == 8 * sizeof(int32_t), "unexpected descriptor padding");

// Each group of 32 columns starts at a word boundary, even at W3.
// Only lanes 10 and 21 of a W3 group need a second word.
template<int Bits>
MOE_INLINE unsigned code(const uint32_t *words, unsigned lane) {
    const unsigned pos = lane * Bits;
    const unsigned j = pos / 32, shift = pos % 32;
    unsigned value = words[j] >> shift;
    if constexpr (Bits == 3)
        if (shift > 29) value |= words[j+1] << (32-shift);
    return value & ((1u << Bits)-1);
}

#ifdef __CUDACC__
constexpr int threads = 128, warps = threads/32, topk = 8;
constexpr unsigned mask = 0xffffffffu;

MOE_INLINE void butterfly(float &a, float &b) {
    const float l = a, r = b;
    a = l + r;
    b = l - r;
}

// A route is a (token, selected slot) pair. Rotate once per route, not per
// matrix row. For the second rotation each warp overwrites its own gate
// block after consuming gate and up from disjoint halves of the same row.
template<bool Down, bool Split=false>
__global__ void rotate(const uint8_t *data, const Matrix *mat, int count,
                       const int64_t *ids, const float *x, float *dest) {
    constexpr int width = Down ? 512 : 2048;
    constexpr int stride = Down ? 1024 : 2048;
    const int warp = blockIdx.x*warps + threadIdx.x/32;
    const int route = warp / (width/128);
    const int64_t expert = ids[route];
    if (expert < 0 || expert >= count) return;
    const int index = Split ? 3*expert + 2*Down : 2*expert + Down;
    const auto *signs = reinterpret_cast<const int8_t *>(data + mat[index].signs);
    const int lane = threadIdx.x % 32;
    const int col = (warp % (width/128))*128 + lane;
    const float *src = x + (Down ? route : route/topk)*stride;
    float a[4];
    #pragma unroll
    for (int i=0; i<4; ++i) {
        const int c = col+32*i;
        float v = src[c];
        if constexpr (Down) v = (v / (1.f + expf(-v))) * src[512+c];
        a[i] = v * signs[c];
    }
    #pragma unroll
    for (int s=1; s<32; s*=2) {
        #pragma unroll
        for (int i=0; i<4; ++i) {
            const float other = __shfl_xor_sync(mask, a[i], s);
            a[i] = (lane & s) ? other-a[i] : a[i]+other;
        }
    }
    butterfly(a[0], a[1]);
    butterfly(a[2], a[3]);
    butterfly(a[0], a[2]);
    butterfly(a[1], a[3]);
    #pragma unroll
    for (int i=0; i<4; ++i)
        dest[route*stride+col+32*i] = a[i] * 0.08838834764831844f;
}

MOE_INLINE float scale(const uint8_t *data, const Matrix &m, int index) {
    if (!m.scale_block)
        return float(reinterpret_cast<const __half *>(data + m.scales)[index]);
    const int j = index / m.scale_block;
    const float offset = float(reinterpret_cast<const __half *>(data + m.offsets)[j]);
    const float step = float(reinterpret_cast<const __half *>(data + m.steps)[j]);
    return offset + step * data[m.scales + index];
}

template<int Bits, int Width>
MOE_INLINE float dot(const uint8_t *data, const Matrix &m, const float *book,
                     const float *x, int row, int lane) {
    constexpr int groups = Width/128;
    const uint32_t *words = reinterpret_cast<const uint32_t *>(data + m.words);
    float acc = 0.f;
    #pragma unroll 4
    for (int g=0; g<groups; ++g) {
        const int index = row*groups+g;
        const float mult = scale(data, m, index);
        #pragma unroll
        for (int i=0; i<4; ++i) {
            unsigned symbol;
            if constexpr (Bits==1) {
                const int col = 32*i + lane;
                const unsigned value = data[m.words + 26*index + col/5];
                const int r = col%5;
                const unsigned divisor = r==0 ? 1 : r==1 ? 3 : r==2 ? 9 : r==3 ? 27 : 81;
                symbol = (value / divisor) % 3;
            } else {
                symbol = code<Bits>(words + (index*4+i)*Bits, lane);
            }
            const float w = __fmul_rn(book[symbol], mult);
            acc += x[g*128 + 32*i + lane] * w;
        }
    }
    return acc;
}

template<bool Down, bool Split=false>
__global__ void project(const uint8_t *data, const Matrix *mat, int count,
                        const int64_t *ids, const float *x, float *out) {
    constexpr int width = Down ? 512 : 2048;
    constexpr int stride = Down ? 1024 : 2048;
    constexpr int rows = Down ? 2048 : 1024;
    const int route = blockIdx.x / (rows/warps);
    const int64_t expert = ids[route];
    if (expert < 0 || expert >= count) return;
    const int base = (blockIdx.x % (rows/warps))*warps;
    const int offset = Split && !Down && base>=512 ? 512 : 0;
    const int index = Split ? 3*expert + (Down ? 2 : offset/512) : 2*expert + Down;
    const Matrix m = mat[index];
    __shared__ float book[16];
    if (threadIdx.x < (m.bits==1 ? 3u : (1u << m.bits)))
        book[threadIdx.x] = reinterpret_cast<const float *>(data + m.book)[threadIdx.x];
    __syncthreads();
    const int lane = threadIdx.x % 32;
    const int row = base + threadIdx.x/32 - offset;
    const float *src = x + route*stride;
    float y = Split && m.bits == 1 ? dot<1,width>(data, m, book, src, row, lane)
            : Split && m.bits == 2 ? dot<2,width>(data, m, book, src, row, lane)
            : m.bits == 3 ? dot<3,width>(data, m, book, src, row, lane)
                          : dot<4,width>(data, m, book, src, row, lane);
    #pragma unroll
    for (int s=16; s; s/=2) y += __shfl_down_sync(mask, y, s);
    if (!lane) out[route*rows+row+offset] = y;
}

// Fixed slot order, no atomics. Invalid device IDs produce a nonfinite row
// without indexing the expert arena or reading unwritten scratch.
__global__ void combine(const int64_t *ids, const float *scores, const float *routed,
                        int count, float *out) {
    const int i = blockIdx.x*threads + threadIdx.x;
    const int first = i/2048*topk;
    float y = 0.f;
    #pragma unroll
    for (int j=0; j<topk; ++j) {
        const int route = first+j;
        if (ids[route] < 0 || ids[route] >= count) {
            out[i] = __int_as_float(0x7fc00000);
            return;
        }
        y += scores[route] * routed[route*2048 + i%2048];
    }
    out[i] = y;
}

template<bool Split>
const char *launch(const uint8_t *data, const Matrix *mat, const float *x,
                              const int64_t *ids, const float *scores, float *scratch,
                              float *out, int count, int tokens, cudaStream_t stream) {
    if (!data || !mat || !x || !ids || !scores || !scratch || !out ||
        count<8 || count>256 || tokens<1 || tokens>INT32_MAX/(topk*3072))
        return "invalid routed projection";
    const int n = tokens*topk;
    float *middle = scratch + n*2048;
    rotate<false,Split><<<n*16/warps,threads,0,stream>>>(data,mat,count,ids,x,scratch);
    project<false,Split><<<n*1024/warps,threads,0,stream>>>(data,mat,count,ids,scratch,middle);
    rotate<true,Split><<<n*4/warps,threads,0,stream>>>(data,mat,count,ids,middle,middle);
    project<true,Split><<<n*2048/warps,threads,0,stream>>>(data,mat,count,ids,middle,scratch);
    combine<<<tokens*2048/threads,threads,0,stream>>>(ids,scores,scratch,count,out);
    const cudaError_t status = cudaGetLastError();
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}
extern "C" const char *rq_moe(const uint8_t *data, const Matrix *mat, const float *x,
                              const int64_t *ids, const float *scores, float *scratch,
                              float *out, int count, int tokens, cudaStream_t stream) {
    return launch<false>(data,mat,x,ids,scores,scratch,out,count,tokens,stream);
}
extern "C" const char *rq_moe_split(const uint8_t *data, const Matrix *mat, const float *x,
                                    const int64_t *ids, const float *scores, float *scratch,
                                    float *out, int count, int tokens, cudaStream_t stream) {
    return launch<true>(data,mat,x,ids,scores,scratch,out,count,tokens,stream);
}
#endif
} // namespace moe
