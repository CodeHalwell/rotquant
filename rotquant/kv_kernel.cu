// Split-KV decoding. Each block reduces one (query head, page) directly from
// the resident bitstream. A second pass merges the page statistics in FP32.
#include <stdint.h>

#ifdef __CUDACC__
#define RQ_INLINE __device__ __forceinline__
#else
#define RQ_INLINE inline
#endif

RQ_INLINE uint32_t rq_code(const uint32_t* row, int col, int bits) {
    int pos = col * bits, shift = pos & 31;
    uint32_t word = row[pos >> 5] >> shift;
    // A final code ending exactly on the boundary never reads beyond the row.
    if (shift + bits > 32) word |= row[(pos >> 5) + 1] << (32 - shift);
    return word & ((1u << bits) - 1);
}

// ScalarCodebook.encode uses lower_bound, assigning exact boundary values
// to the lower code. Each warp produces exactly "bits" complete words.
RQ_INLINE uint32_t rq_index(float value, const float* bounds, int bits) {
    uint32_t index = 0;
    for (int i = 0; i < (1 << bits) - 1; ++i) index += value > bounds[i];
    return index;
}

RQ_INLINE uint32_t rq_part(uint32_t code, int lane, int bits, int word) {
    int pos = lane * bits - word * 32;
    if (pos >= 0 && pos < 32) return code << pos;
    if (pos < 0 && pos > -bits) return code >> -pos;
    return 0;
}

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>

namespace {
constexpr int WARPS = 4;

struct Page {
    int64_t bits[2], data[2], scales[2], books[2], tokens, start;
};
static_assert(sizeof(Page) == 80);

__global__ void encode(const float* input, const __half* scales, const float* bounds,
                       uint32_t* output, int bits, int shift, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;  // n is warp-aligned
    int lane = threadIdx.x & 31;
    float normalized = __fdiv_rn(input[i], __half2float(scales[i >> shift]));
    uint32_t code = rq_index(normalized, bounds, bits);
    for (int word = 0; word < bits; ++word) {
        uint32_t val = rq_part(code, lane, bits, word);
        #pragma unroll
        for (int k = 16; k; k >>= 1) val |= __shfl_down_sync(0xffffffff, val, k);
        if (!lane) output[(i >> 5) * bits + word] = val;
    }
}

template<int D>
RQ_INLINE float element(const Page &p, int which, int row, int col, int group_shift) {
    int bits = p.bits[which];
    if (!bits) return reinterpret_cast<const float*>(p.data[which])[row * D + col];
    auto codes = reinterpret_cast<const uint32_t*>(p.data[which]) + row * (D / 32) * bits;
    auto scales = reinterpret_cast<const __half*>(p.scales[which]);
    auto grid = reinterpret_cast<const float*>(p.books[which]);
    return grid[rq_code(codes, col, bits)] * __half2float(scales[(row * D + col) >> group_shift]);
}

// Replay reconstructs a single token-major FP32 K/V pair for PyTorch.
__global__ void unpack_page(const Page *page, float *pair, int shift, int elements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    int which = blockIdx.y;
    // Every group consists of complete 32-code runs, each starting on a word.
    pair[int64_t(which) * elements + i] = element<32>(*page, which, i >> 5, i & 31, shift);
}

// Signs precede the FWHT on entry and follow it on exit. Each row fits a CTA.
__global__ void fwht(const float *input, const int8_t *signs, float *out, int block, bool inverse) {
    __shared__ float tmp[256];
    int i = threadIdx.x;
    int pos = blockIdx.x * blockDim.x + i;
    float v = input[pos];
    if (!inverse) v *= signs[i];
    for (int s = 1; s < block; s <<= 1) {
        float peer;
        if (s < 32) {
            peer = __shfl_xor_sync(0xffffffff, v, s);
        } else {
            tmp[i] = v;
            __syncthreads();
            peer = tmp[i ^ s];
            __syncthreads();
        }
        v = (i & s) ? peer - v : v + peer;
    }
    // PyTorch's scalar division uses a rounded reciprocal on CUDA.
    v *= 1.f / sqrtf(float(block));
    out[pos] = inverse ? v * signs[i] : v;
}

template<int D>
__global__ void reduce_pages(const float* query, const Page *table, const float *mask,
                             float *scratch, int kv_heads, int groups, int shift,
                             int length, float scale) {
    constexpr int N = D / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int h = blockIdx.y;
    const Page &p = table[blockIdx.x];
    const int head = h / groups;
    float r[N], acc[N] = {};
    #pragma unroll
    for (int i = 0; i < N; ++i) r[i] = query[h * D + lane + 32 * i];

    float max_score = -CUDART_INF_F, denominator = 0.f;
    for (int t = warp; t < p.tokens; t += WARPS) {
        int row = t * kv_heads + head;
        float sum = 0;
        #pragma unroll
        for (int i = 0; i < N; ++i)
            sum = fmaf(r[i], element<D>(p, 0, row, lane + 32 * i, shift), sum);
        #pragma unroll
        for (int stride = 16; stride; stride >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, stride);
        float score = __shfl_sync(0xffffffff, sum, 0) * scale;
        if (mask) score += mask[int64_t(h) * length + p.start + t];
        if (score == -CUDART_INF_F) continue;
        float next = fmaxf(max_score, score);
        float prev = __expf(max_score - next), weight = __expf(score - next);
        denominator = denominator * prev + weight;
        max_score = next;
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            float v = element<D>(p, 1, row, lane + 32 * i, shift);
            acc[i] = fmaf(weight, v, prev * acc[i]);
        }
    }

    __shared__ float val[WARPS][D], peak[WARPS], norm[WARPS];
    if (!lane) { peak[warp] = max_score; norm[warp] = denominator; }
    #pragma unroll
    for (int i = 0; i < N; ++i) val[warp][lane + 32 * i] = acc[i];
    __syncthreads();

    float* dst = scratch + (int64_t(h) * gridDim.x + blockIdx.x) * (D + 2);
    float peak_all = -CUDART_INF_F;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) peak_all = fmaxf(peak_all, peak[w]);
    float factors[WARPS];
    float normalizer = 0.f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) {
        factors[w] = norm[w] == 0 ? 0.f : __expf(peak[w] - peak_all);
        normalizer += factors[w] * norm[w];
    }
    if (!threadIdx.x) { dst[D] = peak_all; dst[D + 1] = normalizer; }
    for (int i = threadIdx.x; i < D; i += WARPS * 32) {
        float s = 0.f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) s = fmaf(val[w][i], factors[w], s);
        dst[i] = s;
    }
}

template<int D>
__global__ void merge(const float *scratch, float *output, int pages) {
    int h = blockIdx.x, c = threadIdx.x;
    float peak = -CUDART_INF_F, num = 0.f, den = 0.f;
    const float *row = scratch + int64_t(h) * pages * (D + 2);
    for (int p = 0; p < pages; ++p, row += D + 2) {
        if (!row[D+1]) continue;
        float next = fmaxf(peak, row[D]);
        float prev = __expf(peak - next), w = __expf(row[D] - next);
        num = num * prev + w * row[c];
        den = den * prev + w * row[D+1];
        peak = next;
    }
    output[h * D + c] = num / fmaxf(1.f, den);
}

template<int D>
cudaError_t launch(const float *query, const Page *table, const float *mask,
                   float *scratch, float *output, int heads, int groups, int pages,
                   int shift, int length, float scale, cudaStream_t stream) {
    reduce_pages<D><<<dim3(pages, heads * groups), WARPS * 32, 0, stream>>>(
        query, table, mask, scratch, heads, groups, shift, length, scale);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    merge<D><<<heads * groups, D, 0, stream>>>(scratch, output, pages);
    return cudaGetLastError();
}
}  // namespace

extern "C" const char* rq_kv_pack(const float* input, const __half* scales, const float* bounds,
                                  uint32_t* output, int bits, int shift, int n, cudaStream_t stream) {
    encode<<<(n + 127) / 128, 128, 0, stream>>>(input, scales, bounds, output, bits, shift, n);
    auto status = cudaGetLastError();
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

extern "C" const char* rq_kv_rotate(const float* input, const int8_t* signs, float* output,
                                    int rows, int dim, int block, int inverse, cudaStream_t stream) {
    fwht<<<rows, dim, 0, stream>>>(input, signs, output, block, inverse);
    auto status = cudaGetLastError();
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

// Keep the private Page type out of the exported C ABI (internal linkage).
extern "C" const char* rq_kv_unpack(const void *page, float *pair, int shift, int elements,
                                    cudaStream_t stream) {
    dim3 blocks((elements + 127u) / 128u, 2);
    unpack_page<<<blocks, 128, 0, stream>>>(static_cast<const Page*>(page), pair, shift, elements);
    auto status = cudaGetLastError();
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}

extern "C" const char* rq_kv_decode(const float *query, const void *pages_ptr, const float *mask,
                                    float *scratch, float *output, int heads, int groups, int pages,
                                    int dim, int shift, int length, float scale, cudaStream_t stream) {
    auto kernel = dim == 256 ? launch<256> : (dim == 128 ? launch<128> : launch<64>);
    auto status = kernel(query, static_cast<const Page*>(pages_ptr), mask, scratch, output, heads, groups, pages,
                         shift, length, scale, stream);
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}
#endif
