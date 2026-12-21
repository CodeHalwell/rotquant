// Compiled after glimmer_rans.metal. Keep one 4-bit cache across decode positions.
// Preserve the two FP32 block coefficients so that all 16 reconstructions are unchanged.
kernel void gl_cache(device const uchar *packet, device const uint *lut,
                     device uint *codes, device float2 *coeff, device uint *bad,
                     uint stripe [[thread_position_in_grid]]) {
    device const uint *h = (device const uint *)packet;
    uint n=h[2], bits=h[3];
    device const float *book=(device const float *)(packet+h[4]);
    device const uchar *meta=packet+h[5];
    device const uint *starts=(device const uint *)(packet+h[6]);
    uint pos=starts[stripe], stop=starts[stripe+1], state=word(packet+pos);
    pos+=4;
    for (uint g=0; g<n; ++g) {
        uint group=stripe*n+g, shift=0, ctx=0;
        float scale,bias;
        if (bits==48) {
            device const uchar *p=meta+6*group;
            uint pair=uint(p[4])|(uint(p[5])<<8);
            scale=float(as_type<half>(ushort(p[0]|(uint(p[1])<<8))))*float(pair&63);
            bias=float(as_type<half>(ushort(p[2]|(uint(p[3])<<8))))*float((pair>>6)&63);
            shift=pair>>12;
        } else {
            uint offset=group*bits,r=bits/2;
            uint label=word(meta+(offset>>3))>>(offset&7);
            uint mask=(1u<<r)-1, s=(label>>r)&mask,k=label&mask;
            scale=book[s];
            bias=scale*float(k)*(16.f/float(1u<<r));
            shift=k>>(r-4);
            ctx=((s>>(r-3))<<2)|((k>>(r-6))&3);
            uint paired=bits==19?(label>>18)&1:h[8];
            if (paired) {
                shift >>= 1;
                ctx=((s>>(r-3))<<2)|((k>>(r-5))&3);
                scale*=0.98f;
                bias=fma(bias,0.98f,-0.5f*scale);
                scale*=2.f;
            }
            if(bits==19) ctx=(paired<<4)|((ctx>>1)&12)|(ctx&3);
        }
        coeff[group]=float2(scale,bias);
        for (uint j=0; j<32; ++j) {
            uint packed=0;
            #pragma unroll
            for (uint k=0; k<8; ++k) {
                uint rem=state&4095, entry=lut[4096*ctx+rem];
                packed|=((entry+shift)&15)<<(k*4);
                state=(state>>12)*(entry>>20)+rem-((entry>>4)&4095);
                while (state<(1u<<23) && pos<stop) state=(state<<8)|packet[pos++];
            }
            codes[group*32+j]=packed;
        }
    }
    bad[stripe]=(state!=(1u<<23) || pos!=stop);
}

// The 32 lanes of a SIMD group consume one 256-weight group per iteration.
inline void gl_row(device const uint *codes, device const float2 *coeff,
                   device const float4 *x, device float *out,
                   uint groups, uint row, uint lane) {
    float4 lo=0, hi=0;
    for (uint i=0;i<groups;++i) {
        uint group=row*groups+i;
        float2 ab=coeff[group];
        uint q=codes[group*32+lane];
        uint4 shift=uint4(0,4,8,12);
        float4 a=float4((uint4(q)>>shift)&15u);
        float4 b=float4((uint4(q>>16)>>shift)&15u);
        uint j=(i*32+lane)*2;
        lo=fma(fma(a,float4(ab.x),float4(-ab.y)),x[j],lo);
        hi=fma(fma(b,float4(ab.x),float4(-ab.y)),x[j+1],hi);
    }
    float sum=simd_sum(dot(lo+hi,float4(1)));
    if (lane==0) out[row]=sum;
}

kernel void gl_cached_dot(device const uint *codes, device const float2 *coeff,
                          device const float4 *x, device float *out,
                          constant uint &groups, uint id [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    gl_row(codes, coeff, x, out, groups, id>>5, lane);
}

// Run independent projections together. No concatenated weight copy is needed.
kernel void gl_qkvg(device const uint *qc, device const float2 *qa,
                    device const uint *kc, device const float2 *ka,
                    device const uint *vc, device const float2 *va,
                    device const uint *gc, device const float2 *ga,
                    device const float4 *x, device float *q, device float *k,
                    device float *v, device float *gate,
                    uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint r=id>>5;
    if (r<4096) gl_row(qc,qa,x,q,26,r,lane);
    else if (r<4352) gl_row(kc,ka,x,k,26,r-4096,lane);
    else if (r<4608) gl_row(vc,va,x,v,26,r-4352,lane);
    else gl_row(gc,ga,x,gate,26,r-4608,lane);
}

kernel void gl_pair(device const uint *gc, device const float2 *ga,
                    device const uint *uc, device const float2 *ua,
                    device const float4 *x, device float *gate, device float *up,
                    uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint r=id>>5;
    if (r<19968) gl_row(gc,ga,x,gate,26,r,lane);
    else gl_row(uc,ua,x,up,26,r-19968,lane);
}

kernel void gl_embedding(device const uint *codes, device const float2 *coeff,
                         device float *out, constant uint &start,
                         uint i [[thread_position_in_grid]]) {
    uint j=start+i;
    float2 ab=coeff[j/256];
    uint q=(codes[j/8]>>(4*(j%8)))&15;
    out[i]=fma(ab.x,float(q),-ab.y);
}

// Transient dense projection for prompt GEMM. Each thread writes eight weights.
kernel void gl_expand(device const uint *codes, device const float2 *coeff,
                      device float4 *out, uint i [[thread_position_in_grid]]) {
    float2 ab=coeff[i/32];
    uint q=codes[i];
    uint4 shift=uint4(0,4,8,12);
    out[2*i]=fma(float4((uint4(q)>>shift)&15u),float4(ab.x),float4(-ab.y));
    out[2*i+1]=fma(float4((uint4(q>>16)>>shift)&15u),float4(ab.x),float4(-ab.y));
}
