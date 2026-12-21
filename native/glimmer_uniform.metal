// Used only by the native command encoder with a Uniform cache. One SIMD
// group streams GC_ROWS adjacent rows with a single load of the input.
#ifndef GC_BATCH
#define GC_BATCH 1
#endif
inline void gu_dot(device const uint *p,device const uint *m,device const float4 *x,
                   device float *out,uint r,uint lane,uint stride) {
    const uint groups=m[0];
    device const float2 *coeff=(device const float2 *)(m+4+m[1]+1024);
    float acc[GC_BATCH][GC_ROWS]={};
    for(uint i=0;i<groups;i+=2){
        #ifdef GC_STREAM
        // Bound live registers when several verifier rows share each load.
        #pragma clang loop unroll(disable)
        #else
        #pragma unroll
        #endif
        for(uint t=0;t<2;t++){
            uint j=((i+t)*32+lane)*2;
            float4 x0[GC_BATCH], x1[GC_BATCH];
            float sumx[GC_BATCH];
            #pragma unroll
            for(uint b=0;b<GC_BATCH;b++) {
            uint base=b*groups*64+j;
            x0[b]=x[base];
            x1[b]=x[base+1];
            sumx[b]=dot(x0[b]+x1[b],float4(1));
            #ifdef GC_MASK
            // Leave each nibble in place. Compensate once on the activation
            // side, reusing the same powers of two across all output rows.
            constexpr float4 scale=float4(1.f,1.f/16,1.f/256,1.f/4096);
            x0[b]*=scale;
            x1[b]*=scale;
            #endif
            }
            #pragma unroll
            for(uint l=0;l<GC_ROWS;l++){
                uint g=(r+l)*groups+i+t;
                #ifdef GC_PACKED_ROWS
                bool mixed=m[3]==2;
                uint tag=mixed?gc_label(m,g):0;
                bool pair=mixed?bool(tag&(1u<<18)):(r+l>=m[2]);
                float2 ab=gc_ab(m,g,pair);
                uint q=mixed?gc_code(p+m[4+r+l]+(tag>>19),0,lane,pair?0:1)
                            :gc_code(p,g,lane,m[2]*groups);
                uint bits=pair?3:4, mask=pair?7:15;
                uint4 sh=uint4(0,1,2,3)*bits;
                float4 a=float4((uint4(q)>>sh)&mask);
                float4 b=float4((uint4(q>>(4*bits))>>sh)&mask);
                #else
                float2 ab=coeff[g];
                uint q=p[g*32+lane];
                #ifdef GC_MASK
                constexpr uint4 mask=uint4(15,240,3840,61440);
                float4 a=float4(uint4(q)&mask);
                float4 b=float4(uint4(q>>16)&mask);
                #elif defined(GC_BYTES)
                float4 lo=float4(as_type<uchar4>(q & 0x0f0f0f0fu));
                float4 hi=float4(as_type<uchar4>((q>>4) & 0x0f0f0f0fu));
                float4 a=float4(lo.x,hi.x,lo.y,hi.y);
                float4 b=float4(lo.z,hi.z,lo.w,hi.w);
                #else
                uint4 sh=uint4(0,4,8,12);
                float4 a=float4((uint4(q)>>sh)&15);
                float4 b=float4((uint4(q>>16)>>sh)&15);
                #endif
                #endif
                #pragma unroll
                for(uint k=0;k<GC_BATCH;k++)
                    acc[k][l]+=ab.x*(dot(a,x0[k])+dot(b,x1[k]))-ab.y*sumx[k];
            }
        }
    }
    #pragma unroll
    for(uint l=0;l<GC_ROWS;l++){
        #pragma unroll
        for(uint k=0;k<GC_BATCH;k++){
            float value=simd_sum(acc[k][l]);
            if(!lane)out[k*stride+r+l]=value;
        }
    }
}

kernel void gc_dot(device const uint *p,device const uint *m,device const float4 *x,
                   device float *out,uint id [[thread_position_in_grid]]) {
    // The vocabulary is split into row tiles, pre-offset by the host.
    gu_dot(p,m,x,out,(id>>5)*GC_ROWS,id&31,m[1]==6656 ? 6656 : 202048);
}

kernel void gl_qkvg(device const uint *qc,device const uint *qa,
                    device const uint *kc,device const uint *ka,
                    device const uint *vc,device const uint *va,
                    device const uint *gc,device const uint *ga,
                    device const float4 *x,device float *q,device float *k,
                    device float *v,device float *gate,uint id [[thread_position_in_grid]]) {
    uint r=(id>>5)*GC_ROWS,l=id&31;
    if (r<4096) gu_dot(qc,qa,x,q,r,l,4096);
    else if (r<4352) gu_dot(kc,ka,x,k,r-4096,l,256);
    else if (r<4608) gu_dot(vc,va,x,v,r-4352,l,256);
    else gu_dot(gc,ga,x,gate,r-4608,l,4096);
}

kernel void gl_pair(device const uint *gc,device const uint *ga,
                    device const uint *uc,device const uint *ua,
                    device const float4 *x,device float *gate,device float *up,
                    uint id [[thread_position_in_grid]]) {
    uint r=(id>>5)*GC_ROWS;
    if (r<19968) gu_dot(gc,ga,x,gate,r,id&31,19968);
    else gu_dot(uc,ua,x,up,r-19968,id&31,19968);
}
