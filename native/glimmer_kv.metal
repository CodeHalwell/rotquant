// The Python reference supplies independent K and V signs and Lloyd-Max grids.
// Each SIMD group rotates a complete 128-channel head in registers.
inline float4 rq_fwht(float4 x, uint lane) {
    float4 a = float4(x.x+x.y,x.x-x.y,x.z+x.w,x.z-x.w);
    x = float4(a.xy+a.zw,a.xy-a.zw);
    #pragma unroll
    for (uint s=1; s<32; s*=2) {
        float4 other = simd_shuffle_xor(x, ushort(s));
        x = (lane&s) ? other-x : x+other;
    }
    return x*0.08838834764831845f;
}

inline uint rq_nearest(float x) {
    uint index=0;
    #pragma unroll
    for (uint step=(1u<<(RQ_BITS-1));step;step>>=1) {
        if (x>rq_bounds[index+step-1]) index+=step;
    }
    return index;
}

// A row uses one scale word followed by 64 or 128 bytes of indices.
// Scale storage rounds to binary16, with a full word for aligned access.
constant uint rq_stride=1+4*RQ_BITS;
inline void rq_write(device uint *ptr, float4 x, uint row, uint lane, bool value) {
    x=rq_fwht(x*(value ? rq_vsign[lane] : rq_ksign[lane]),lane);
    float scale=float(half(max(sqrt(simd_sum(dot(x,x))/128.f),1.e-6f)));
    device uint *p=ptr+row*rq_stride;
    if (!lane) p[0]=as_type<uint>(scale);
    x/=scale;
    uint q=rq_nearest(x.x)|(rq_nearest(x.y)<<RQ_BITS)|
           (rq_nearest(x.z)<<(2*RQ_BITS))|(rq_nearest(x.w)<<(3*RQ_BITS));
#if RQ_BITS == 4
    ((device ushort *)(p+1))[lane]=ushort(q);
#else
    p[lane+1]=q;
#endif
}

inline float4 rq_read(device const uint *ptr,uint row,uint lane) {
    device const uint *p=ptr+row*rq_stride;
#if RQ_BITS == 4
    uint q=((device const ushort *)(p+1))[lane];
#else
    uint q=p[lane+1];
#endif
    constexpr uint mask=(1u<<RQ_BITS)-1;
    float4 v=float4(rq_grid[q&mask],rq_grid[(q>>RQ_BITS)&mask],
                    rq_grid[(q>>(2*RQ_BITS))&mask],rq_grid[q>>(3*RQ_BITS)]);
    return v*as_type<float>(p[0]);
}

kernel void rq_prefill(device const float4 *x,device uint *cache,
                       uint tid [[thread_position_in_grid]]) {
    rq_write(cache,x[tid],tid/32,tid%32,(tid&64)!=0);
}

kernel void rq_restore(device const uint *cache,device float4 *out,
                       uint tid [[thread_position_in_grid]]) {
    uint lane=tid%32;
    float4 x=rq_read(cache,tid/32,lane);
    out[tid]=rq_fwht(x,lane)*((tid&64)?rq_vsign[lane]:rq_ksign[lane]);
}
