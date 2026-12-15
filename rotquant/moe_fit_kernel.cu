// Each warp fits one group, then reconstructs from its exact stored symbols
// and FP16 scale. A matrix has all its scales first, then consecutive pages.
#include <stdint.h>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#define FIT_INLINE __device__ __forceinline__
#else
#define FIT_INLINE inline
#endif

namespace rq_fit {
template<int Bits>
FIT_INLINE uint8_t packed_byte(const unsigned *codes, int i) {
    unsigned byte = 0;
    if constexpr (Bits == 1) {
        #pragma unroll
        for (int j=4; j>=0; --j) {
            const int k = i*5 + j;
            byte = byte*3 + (k < 128 ? codes[k] : 0u);
        }
    } else {
        const int start = (8*i) / Bits;
        #pragma unroll
        for (int j=0; j<(Bits == 4 ? 2 : 4); ++j) {
            // At W3 the last byte only needs codes 125..127.
            if (start+j < 128) byte |= codes[start+j] << (j*Bits);
        }
        byte >>= (8*i) % Bits;
    }
    return uint8_t(byte);
}

#ifdef __CUDACC__
constexpr unsigned mask = 0xffffffffu;
constexpr int warps = 4;
constexpr float floor_scale = 0x1p-24f;  // smallest positive half

FIT_INLINE void combine(float &a, float &b) {
    float l=a, r=b;
    a=l+r;
    b=l-r;
}

// Each lane holds columns l, l+32, l+64 and l+96.
FIT_INLINE void transform(float *x, int lane) {
    #pragma unroll
    for (int step=1; step<32; step*=2) {
        #pragma unroll
        for (int j=0; j<4; ++j) {
            float other = __shfl_xor_sync(mask,x[j],step);
            x[j] = (lane & step) ? other-x[j] : x[j]+other;
        }
    }
    combine(x[0],x[1]);
    combine(x[2],x[3]);
    combine(x[0],x[2]);
    combine(x[1],x[3]);
    #pragma unroll
    for (int j=0; j<4; ++j) x[j] *= 0.08838834764831844f;
}

FIT_INLINE float sum(float x) {
    #pragma unroll
    for (int step=16; step; step>>=1) x += __shfl_xor_sync(mask,x,step);
    return x;
}

template<int Bits>
struct Dictionary {
    float center, upper;

    FIT_INLINE int index(float x, float scale) const {
        if constexpr (Bits == 1)
            return int(x > -0.5f*scale) + int(x > 0.5f*scale);
        int idx=0;
        #pragma unroll
        for (int s=1<<(Bits-1); s; s>>=1) {
            const float pivot=__shfl_sync(mask,upper,idx+s-1);
            if (x > scale*pivot) idx += s;
        }
        return idx;
    }

    FIT_INLINE float value(int idx) const {
        if constexpr (Bits == 1) return float(idx-1);
        return __shfl_sync(mask,center,idx);
    }
};

template<int Bits>
FIT_INLINE float refine(const float *x, Dictionary<Bits> book, float scale) {
    // Lloyd steps: nearest symbol, then least-squares scale at fixed symbols.
    #pragma unroll 1
    for (int iter=0; iter<4; ++iter) {
        float xy=0.f, yy=0.f;
        #pragma unroll
        for (int j=0; j<4; ++j) {
            const float y=book.value(book.index(x[j],scale));
            xy += x[j]*y;
            yy += y*y;
        }
        xy=sum(xy);
        yy=sum(yy);
        if (yy > 0.f) scale=fmaxf(xy/yy,floor_scale);
    }
    return __half2float(__float2half_rn(scale));
}

template<int Bits>
FIT_INLINE float choose(const float *x, Dictionary<Bits> book, float rms, int *codes) {
    float best=CUDART_INF_F, selected=0.f;
    #pragma unroll 1
    for (int k=0; k<(Bits == 1 ? 4 : 3); ++k) {
        const float factor = k==0 ? 0.85f : k==1 ? 1.f : k==2 ? 1.2f : 1.6f;
        float scale=refine(x,book,fmaxf(rms*factor,floor_scale));
        // Reassign and compare *after* the final rounding to stored precision.
        int trial[4];
        float error=0.f;
        #pragma unroll
        for (int j=0; j<4; ++j) {
            trial[j]=book.index(x[j],scale);
            const float difference=x[j]-__fmul_rn(book.value(trial[j]),scale);
            error += difference*difference;
        }
        error=sum(error);
        if (error < best) {
            best=error;
            selected=scale;
            #pragma unroll
            for (int j=0; j<4; ++j) codes[j]=trial[j];
        }
    }
    return selected;
}

template<int Bits>
__global__ void fit(const float *weights, const int8_t *signs, const float *centers,
                    uint8_t *packed, float *restored, int *invalid,
                    int width, int groups, int total) {
    constexpr int levels = Bits == 1 ? 3 : (1<<Bits);
    constexpr int bytes = Bits == 1 ? 26 : 16*Bits;
    const int warp=threadIdx.x/32, lane=threadIdx.x%32;
    const int group=blockIdx.x*warps+warp;
    if (group>=total) return;
    const int matrix=group/groups, local=group%groups;
    const int64_t pos=int64_t(group)*128+lane;
    const int64_t column=int64_t(matrix)*width+(local%(width/128))*128+lane;
    const float c=centers[lane%levels], next=__shfl_down_sync(mask,c,1);
    const Dictionary<Bits> book{c,(c+next)*0.5f};
    bool valid=isfinite(c) && (lane>=levels-1 || c<next);
    if constexpr (Bits == 1) valid &= c==float(lane%3-1);
    float x[4];
    int diag[4];
    #pragma unroll
    for (int j=0; j<4; ++j) {
        diag[j]=signs[column+32*j];
        valid &= diag[j]==1 || diag[j]==-1;
        x[j]=weights[pos+32*j]*diag[j];
    }
    transform(x,lane);
    float power=0.f;
    #pragma unroll
    for (int j=0; j<4; ++j) power+=x[j]*x[j];
    power=sum(power);
    if (!__all_sync(mask,valid && isfinite(power))) {
        if (!lane) atomicExch(invalid,1);
        return;
    }
    int indices[4]={};
    const float scale=choose(x,book,sqrtf(power/128.f),indices);
    if (!(scale>0.f && isfinite(scale))) {
        if (!lane) atomicExch(invalid,1);
        return;
    }
    auto base=packed+int64_t(matrix)*groups*(2+bytes);
    if (!lane) reinterpret_cast<__half *>(base)[local]=__float2half_rn(scale);
    __shared__ unsigned symbols[warps][128];
    #pragma unroll
    for (int j=0; j<4; ++j) {
        symbols[warp][lane+32*j]=indices[j];
        x[j]=__fmul_rn(book.value(indices[j]),scale);
    }
    __syncwarp(mask);
    auto page=base+int64_t(groups)*2+int64_t(local)*bytes;
    #pragma unroll
    for (int i=lane; i<bytes; i+=32) page[i]=packed_byte<Bits>(symbols[warp],i);
    transform(x,lane);
    #pragma unroll
    for (int j=0; j<4; ++j) restored[pos+32*j]=x[j]*diag[j];
}

extern "C" const char *rq_moe_fit(const float *weights, const int8_t *signs,
        const float *centers, uint8_t *packed, float *restored, int *invalid,
        int bits, int width, int groups, int total, cudaStream_t stream) {
    if (!weights || !signs || !centers || !packed || !restored || !invalid ||
        width<=0 || width%128 || groups<=0 || total<=0 || total%groups ||
        groups%(width/128)) return "invalid fitting arguments";
    const int blocks=(total-1)/warps+1;
    #define RUN(B) fit<B><<<blocks,32*warps,0,stream>>>(weights, signs, centers, packed, \
        restored, invalid, width, groups, total)
    switch (bits) {
        case 1: RUN(1); break;
        case 2: RUN(2); break;
        case 3: RUN(3); break;
        case 4: RUN(4); break;
        default: return "unsupported expert precision";
    }
    #undef RUN
    cudaError_t status=cudaGetLastError();
    return status==cudaSuccess ? nullptr : cudaGetErrorString(status);
}
#endif
} // namespace rq_fit
