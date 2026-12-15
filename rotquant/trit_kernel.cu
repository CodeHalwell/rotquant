// RotQuant PTQ1_0 fused signed FWHT and packed projection.
// The byte layout follows PrismML-Eng/llama.cpp. See trits.py for attribution.
// Compile this file alone with nvcc. Host tests exercise the same lane arithmetic.
#include <stdint.h>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define RQ_DEVICE __device__ __forceinline__
#else
#define RQ_DEVICE inline
#endif

namespace rotquant {
constexpr int tile_width = 1024;
constexpr int group_width = 128;
constexpr int group_bytes = 28;
constexpr int threads = 256;
constexpr int warp_rows = 4;
constexpr int rows_per_tile = threads / 32 * warp_rows;

// A separate index per butterfly means both operands are owned by one thread.
RQ_DEVICE void butterfly(float *tile, int index, int stride) {
    const int left = index + (index & ~(stride - 1));
    const float a = tile[left], b = tile[left + stride];
    tile[left] = a + b;
    tile[left + stride] = a - b;
}

template<int Tokens>
RQ_DEVICE void accumulate(float (&sum)[Tokens], const float *x,
                          int lane, unsigned packed, float scale) {
    // First 16 lanes store columns 0..79, next 8 store 80..119, then
    // two lanes store 120..127. Lanes 26 and 27 transported the FP16 scale.
    if (lane >= 26) return;
    const int stride = lane < 16 ? 16 : (lane < 24 ? 8 : 2);
    const int first = lane + (lane < 16 ? 0 : (lane < 24 ? 64 : 96));
    #pragma unroll
    for (int digit = 0; digit < 5; ++digit) {
        if (digit != 4 || lane < 24) {
            packed = (packed & 255u) * 3u;
            const float weight = (int(packed >> 8) - 1) * scale;
            #pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                sum[t] += x[t * tile_width + first + digit * stride] * weight;
            }
        }
    }
}

#ifdef __CUDACC__
template<class T> __device__ __forceinline__ float round_input(float x) {
    return x;
}
template<> __device__ __forceinline__ float round_input<__half>(float x) {
    return __half2float(__float2half_rn(x));
}

template<class T, int Tokens>
__global__ void fused(const T *__restrict__ x, const uint8_t *__restrict__ blocks,
                      const int8_t *__restrict__ signs, const T *__restrict__ bias,
                      T *__restrict__ out, int ntokens, int width, int rows,
                      int rotation, float norm) {
    __shared__ float tile[Tokens * tile_width];
    const int start = int(blockIdx.y) * Tokens;
    const int lane = int(threadIdx.x) & 31;
    const int row0 = int(blockIdx.x) * rows_per_tile + int(threadIdx.x) / 32;
    const int groups = (width + group_width - 1) / group_width;
    float sum[warp_rows][Tokens] = {};

    // tile_width is a multiple of every supported rotation and the scale group.
    // No row predicate may skip a block-wide barrier, including the final tile.
    for (int base = 0; base < width; base += tile_width) {
        #pragma unroll
        for (int i = 0; i < Tokens * tile_width; i += threads) {
            const int index = i + int(threadIdx.x);
            const int col = base + index % tile_width;
            const int token = start + index / tile_width;
            float v = col < width && token < ntokens
                ? float(x[int64_t(token) * width + col]) * signs[col] : 0.0f;
            // The first five stages involve only neighbouring lanes.
            for (int stride = 1; stride < 32 && stride < rotation; stride *= 2) {
                const float other = __shfl_xor_sync(0xffffffffu, v, stride);
                v = (lane & stride) ? other - v : v + other;
            }
            tile[index] = v;
        }
        __syncthreads();
        for (int stride = 32; stride < rotation; stride *= 2) {
            #pragma unroll
            for (int i = 0; i < Tokens * tile_width / 2; i += threads) {
                butterfly(tile, i + int(threadIdx.x), stride);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int i = 0; i < Tokens * tile_width; i += threads) {
            const int index = i + int(threadIdx.x);
            tile[index] = round_input<T>(tile[index] * norm);
        }
        __syncthreads();

        for (int c = 0; c < tile_width && base + c < width; c += group_width) {
            const int group = (base + c) / group_width;
            #pragma unroll
            for (int r = 0; r < warp_rows; ++r) {
                const int row = row0 + r * (threads / 32);
                if (row < rows) {
                    const int64_t offset = (int64_t(row) * groups + group) * group_bytes;
                    const unsigned raw = lane < group_bytes ? blocks[offset + lane] : 0u;
                    const unsigned lo = __shfl_sync(0xffffffffu, raw, 26);
                    const unsigned hi = __shfl_sync(0xffffffffu, raw, 27);
                    const float scale = __half2float(__ushort_as_half(lo | (hi << 8)));
                    accumulate(sum[r], tile + c, lane, raw, scale);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < warp_rows; ++r) {
        const int row = row0 + r * (threads / 32);
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            float v = sum[r][t];
            #pragma unroll
            for (int stride = 16; stride != 0; stride /= 2) {
                v += __shfl_down_sync(0xffffffffu, v, stride);
            }
            if (lane == 0 && row < rows && start + t < ntokens) {
                const float add = bias ? float(bias[row]) : 0.0f;
                out[int64_t(start + t) * rows + row] = T(v + add);
            }
        }
    }
}

template<class T, int Tokens>
void launch(const void *x, const uint8_t *blocks, const int8_t *signs, const void *bias,
            void *out, int ntokens, int width, int rows, int rotation, cudaStream_t stream) {
    const dim3 grid((rows + rows_per_tile - 1) / rows_per_tile, (ntokens + Tokens - 1) / Tokens);
    fused<T, Tokens><<<grid, threads, 0, stream>>>(
        static_cast<const T *>(x), blocks, signs, static_cast<const T *>(bias),
        static_cast<T *>(out), ntokens, width, rows, rotation, 1.0f / sqrtf(float(rotation)));
}

// A null result means that the asynchronous launch was accepted. Runtime
// faults are reported upon synchronization of the calling PyTorch stream.
extern "C" const char *rq_trit_project(
    const void *x, const uint8_t *blocks, const int8_t *signs, const void *bias,
    void *out, int ntokens, int width, int rows, int rotation, int fp16,
    int device, cudaStream_t stream) {
    if (!x || !blocks || !signs || !out || width <= 0 || width > INT32_MAX - tile_width ||
        rows <= 0 || rows > INT32_MAX - rows_per_tile || ntokens <= 0 || ntokens > 65535 * 4 ||
        rotation <= 0 || rotation > tile_width || (rotation & (rotation-1)) ||
        width % rotation || (fp16 != 0 && fp16 != 1)) {
        return "invalid PTQ1_0 kernel dimensions";
    }
    cudaError_t status = cudaSetDevice(device);
    if (status != cudaSuccess) return cudaGetErrorString(status);
    if (ntokens < 4) {
        if (fp16) launch<__half, 1>(x, blocks, signs, bias, out, ntokens, width, rows, rotation, stream);
        else launch<float, 1>(x, blocks, signs, bias, out, ntokens, width, rows, rotation, stream);
    } else {
        if (fp16) launch<__half, 4>(x, blocks, signs, bias, out, ntokens, width, rows, rotation, stream);
        else launch<float, 4>(x, blocks, signs, bias, out, ntokens, width, rows, rotation, stream);
    }
    status = cudaGetLastError();
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}
#endif
}  // namespace rotquant
