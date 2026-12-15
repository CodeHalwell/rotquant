// One complete warp searches the 41 MSE candidates for one 128-value group.
// Prepared RMS and candidate tensors are supplied by the reference quantizer.
#include <stdint.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <math_constants.h>
#define SCALE_INLINE __device__ __forceinline__
#else
#define SCALE_INLINE inline
#endif

namespace rq_scale {
constexpr int candidates = 41;
constexpr int threads = 128;
constexpr unsigned mask = 0xffffffffu;

// The lower bin wins on an exact midpoint, as in bucketize(right=False).
// Build with contraction disabled: eager Torch rounds multiply, subtract
// and square separately, which can change the winner for near ties.
template<int Levels, class Table>
SCALE_INLINE float squared_error(float x, float scale, const Table &table) {
    const float value = x / scale;
    int idx = 0;
    #pragma unroll
    for (int step = Levels / 2; step; step >>= 1) {
        const float split = table.bound(idx + step - 1);
        idx += value > split ? step : 0;
    }
    const float delta = x - table.center(idx) * scale;
    return delta * delta;
}

template<int Levels, class Table>
SCALE_INLINE float lane_error(float x0, float x1, float x2, float x3,
                              float scale, const Table &table) {
    const float a = squared_error<Levels>(x0, scale, table);
    const float b = squared_error<Levels>(x1, scale, table);
    const float c = squared_error<Levels>(x2, scale, table);
    const float d = squared_error<Levels>(x3, scale, table);
    return ((a + b) + c) + d;
}

#ifdef __CUDACC__
// One centroid and its upper bound per lane. All lanes participate in each
// lookup, including when the requested indices differ across the warp.
struct WarpTable {
    float centroid, upper;
    SCALE_INLINE float center(int idx) const { return __shfl_sync(mask, centroid, idx); }
    SCALE_INLINE float bound(int idx) const { return __shfl_sync(mask, upper, idx); }
};

template<int Levels>
__global__ void search(const float4 *__restrict__ groups, const float *__restrict__ rms,
                       const float *__restrict__ grid, const float *__restrict__ book,
                       float *__restrict__ result, int n) {
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * (threads / 32) + threadIdx.x / 32;
    if (row >= n) return;
    const float4 x = groups[static_cast<int64_t>(row) * 32 + lane];
    const float base = rms[row];
    const float c = book[lane % Levels];
    const WarpTable table{c, (c + __shfl_down_sync(mask, c, 1)) * 0.5f};

    float best_scale = base;
    float best_error = CUDART_INF_F;
    #pragma unroll 1
    for (int i = 0; i < candidates; ++i) {
        const float raw = base * grid[i];
        const float scale = raw < 1.e-12f ? 1.e-12f : raw;
        float error = lane_error<Levels>(x.x, x.y, x.z, x.w, scale, table);
        // ATen's contiguous length-128 FP32 sum uses four adjacent values
        // per lane followed by a descending warp reduction.
        #pragma unroll
        for (int step = 16; step > 0; step >>= 1)
            error += __shfl_down_sync(mask, error, step);
        if (error < best_error) {
            best_error = error;
            best_scale = raw;
        }
    }
    if (lane == 0) result[row] = best_scale;
}

extern "C" const char *rq_moe_scale(const float4 *groups, const float *rms,
                                    const float *grid, const float *book, float *result,
                                    int n, int levels, cudaStream_t stream) {
    if (!groups || !rms || !grid || !book || !result ||
        n <= 0 || (levels != 8 && levels != 16) || reinterpret_cast<uintptr_t>(groups) % 16)
        return "invalid MSE scale search arguments";
    constexpr int warps = threads / 32;
    const int blocks = (n - 1) / warps + 1;
    if (levels == 8)
        search<8><<<blocks, threads, 0, stream>>>(groups, rms, grid, book, result, n);
    else
        search<16><<<blocks, threads, 0, stream>>>(groups, rms, grid, book, result, n);
    const cudaError_t status = cudaGetLastError();
    return status == cudaSuccess ? nullptr : cudaGetErrorString(status);
}
#endif
} // namespace rq_scale
