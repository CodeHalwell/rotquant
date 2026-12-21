#include <metal_stdlib>
using namespace metal;

// Muse Glimmer 1.5. One SIMD group per 128-channel head, 16 query heads per KV head.
// The phase at position zero is the identity for global attention.
inline float4 gl_head(float4 v, float4 norm, float4 phase) {
    float inv = rsqrt(simd_sum(dot(v,v)) * (1.f/128.f) + 1.e-5f);
    float4 a = (v*inv)*norm;
    return a*phase.xxzz + a.yxwz*phase.yyww*float4(-1,1,-1,1);
}

kernel void gl_kv(device const float4 *k, device const float4 *v,
                  device const float4 *norm, device const float4 *phase,
                  device float4 *cache, constant uint &pos, constant uint &angle,
                  uint id [[thread_position_in_grid]]) {
    uint lane = id&31, token=id/64;
    uint phase_id = (angle==0xffffffffu ? 0 : angle+token);
    float4 key = gl_head(k[id], norm[lane], phase[phase_id*32+lane]);
#ifdef RQ_BITS
    uint row=(pos+token)*4+((id/32)&1);
    rq_write((device uint *)cache,key,row,lane,false);
    rq_write((device uint *)cache,v[id],row+2,lane,true);
#else
    cache[(pos+token)*128+(id&63)] = key;
    cache[(pos+token)*128+64+(id&63)] = v[id];
#endif
}

#ifdef GL_SPLIT_ATTENTION
// One threadgroup per query head. Eight SIMD groups scan disjoint positions,
// then combine their unnormalised outputs using a single common softmax peak.
kernel void gl_attention(device const float4 *query, device const float4 *gate,
                         device const float4 *norm, device const float4 *phase,
                         device const float4 *cache, device float4 *out,
                         constant uint &pos, constant uint &angle,
                         uint head [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float4 sums[256];
    threadgroup float2 stats[8];
    uint lane = tid&31, part = tid>>5, id = head*32+lane;
    uint token=head/32, last=pos+token;
    uint phase_id = (angle==0xffffffffu ? 0 : angle+token);
    float4 q = gl_head(query[id], norm[lane], phase[phase_id*32+lane]);
#ifdef RQ_BITS
    q=rq_fwht(q*rq_ksign[lane],lane);
    uint kv=(head>>4)&1;
#else
    uint kv = ((head>>4)&1)*32 + lane;
#endif
    float4 sum = 0.f;
    float peak = -FLT_MAX, total = 0.f;
    for (uint i=part; i<=last; i+=8) {
#ifdef RQ_BITS
        float4 key = rq_read((device const uint *)cache,i*4+kv,lane);
        float4 value = rq_read((device const uint *)cache,i*4+kv+2,lane);
#else
        float4 key=cache[i*128+kv], value=cache[i*128+kv+64];
#endif
        float s = simd_sum(dot(q,key))*rsqrt(128.f);
        float next = max(peak,s);
        float a = exp(peak-next), b = exp(s-next);
        sum = sum*a + value*b;
        total = total*a + b;
        peak = next;
    }
    sums[tid] = sum;
    if (!lane) stats[part] = float2(peak,total);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part) return;
    float highest = simd_max(stats[lane&7].x);
    sum = 0.f;
    total = 0.f;
    for (uint j=0; j<min(8u,last+1); ++j) {
        float scale = exp(stats[j].x-highest);
        sum += sums[j*32+lane]*scale;
        total += stats[j].y*scale;
    }
#ifdef RQ_BITS
    sum=rq_fwht(sum,lane)*rq_vsign[lane];
#endif
    out[id] = sum / (total*(1.f+exp(-gate[id])));
}
#else
kernel void gl_attention(device const float4 *query, device const float4 *gate,
                         device const float4 *norm, device const float4 *phase,
                         device const float4 *cache, device float4 *out,
                         constant uint &pos, constant uint &angle,
                         uint id [[thread_position_in_grid]]) {
    uint lane = id&31, kv = ((id>>9)&1)*32 + lane, token=id/1024;
    uint phase_id = (angle==0xffffffffu ? 0 : angle+token);
    float4 q = gl_head(query[id], norm[lane], phase[phase_id*32+lane]);
    float4 sum = cache[kv+64];
    float peak = simd_sum(dot(q,cache[kv]))*rsqrt(128.f);
    float total = 1.f;
    for (uint i=1; i<=pos+token; ++i) {
        float s = simd_sum(dot(q,cache[i*128+kv]))*rsqrt(128.f);
        float next = max(peak,s);
        float a = exp(peak-next), b = exp(s-next);
        sum = sum*a + cache[i*128+kv+64]*b;
        total = total*a + b;
        peak = next;
    }
    out[id] = sum / (total*(1.f+exp(-gate[id])));
}
#endif

kernel void gl_swiglu(device const float4 *gate, device const float4 *up,
                      device float4 *out, uint i [[thread_position_in_grid]]) {
    out[i] = (gate[i]/(1.f+exp(-gate[i]))) * up[i];
}

// A single 256-thread group handles one 6656-wide residual stream.
// Reduce the projection before adding it, then normalise for the next layer.
inline float gl_inv_rms(float sum, float eps, threadgroup float *partial, uint tid) {
    float sq = simd_sum(sum);
    if ((tid&31)==0) partial[tid>>5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum((tid&31)<8 ? partial[tid&31] : 0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return rsqrt(total * (1.f/6656.f) + eps);
}
kernel void gl_residual(device const float4 *projection, device const float4 *post,
                        device float4 *x, device const float4 *pre, device float4 *out,
                        uint token [[threadgroup_position_in_grid]],
                        uint tid [[thread_position_in_threadgroup]]) {
    projection+=token*1664;
    x+=token*1664;
    out+=token*1664;
    threadgroup float partial[8];
    float sum=0.f;
    for (uint i=tid;i<1664;i+=256) sum+=dot(projection[i],projection[i]);
    float a=gl_inv_rms(sum,1.e-8f,partial,tid);
    sum=0.f;
    for (uint i=tid;i<1664;i+=256) {
        float4 y=x[i]+projection[i]*a*post[i];
        x[i]=y;
        sum+=dot(y,y);
    }
    float b=gl_inv_rms(sum,1.e-5f,partial,tid);
    for (uint i=tid;i<1664;i+=256) out[i]=x[i]*b*pre[i];
}
