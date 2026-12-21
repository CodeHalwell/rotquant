// Two independent rANS stripes per thread. Reuse the existing index and
// accumulator order so the two schedules can share a single weight cache.
inline uint gd_refill(device const uchar *packet, uint pos, uint stop) {
    uint p=min(pos,stop-4u);
    uchar4 b=as_type<uchar4>(word(packet+p));
    return as_type<uint>(b.wzyx)<<((8u*(pos-p))&31u);
}

kernel void gd_dot(device const uchar *packet,device const uint *lut,
                   device const uint2 *points,device const float *x,device float *out,
                   device atomic_uint *bad,constant uint &width,constant uint &span,
                   uint id [[thread_position_in_grid]]) {
    device const uint *h=(device const uint *)packet;
    uint n=h[2], count=h[1]/n, parts=(n+span-1)/span, pairs=(count+1)/2;
#ifdef GD_STRIPE
    uint part=id%parts, first=2*(id/parts);
#else
    uint part=id/pairs, first=2*(id%pairs);
#endif
    // The last, odd stripe is decoded twice, and written only once.
    uint2 row=uint2(first,min(first+1,count-1));
    device const float *book=(device const float *)(packet+h[4]);
    device const uchar *meta=packet+h[5];
    device const uint *starts=(device const uint *)(packet+h[6]);
    uint2 stop,state,pos,base=row*(parts-1),input=(row*n*256u)%width;
    #pragma unroll
    for(uint k=0;k<2;k++) {
        uint start=starts[row[k]];
        stop[k]=starts[row[k]+1];
        uint2 seed=part?points[base[k]+part-1]:uint2(word(packet+start),start+4);
        if(seed.y<start+4 || seed.y>stop[k] || seed.x<(1u<<23) || seed.x>=(1u<<31)) {
            atomic_store_explicit(bad,1u,memory_order_relaxed);
            return;
        }
        pos[k]=seed.y; state[k]=seed.x;
    }
    uint begin=part*span,end=min(n,begin+span),bits=h[3];
    float2 sums=0;
    for(uint g=begin;g<end;g++) {
        uint2 ctx=0,shift=0;
        float2 scale,bias;
        #pragma unroll
        for(uint k=0;k<2;k++) {
            uint group=row[k]*n+g;
            if(bits==48) {
                device const ushort *p=(device const ushort *)meta+3*group;
                uint pair=p[2];
                scale[k]=float(as_type<half>(p[0]))*float(pair&63);
                bias[k]=float(as_type<half>(p[1]))*float((pair>>6)&63);
                shift[k]=pair>>12;
            } else {
                uint offset=group*bits,r=bits/2;
                uint label=word(meta+(offset>>3))>>(offset&7);
                uint mask=(1u<<r)-1,s=(label>>r)&mask,z=label&mask;
                uint paired=bits==19?(label>>18)&1:h[8];
                uint c=((s>>(r-3))<<2)|((z>>(r-(paired?5:6)))&3);
                ctx[k]=bits==19?(paired<<4)|((c>>1)&12)|(c&3):c;
                scale[k]=book[s];
                bias[k]=scale[k]*float(z)*(16.f/float(1u<<r));
                shift[k]=z>>(r-4);
                if(paired) {
                    shift[k]>>=1; scale[k]*=0.98f;
                    bias[k]=fma(bias[k],0.98f,-0.5f*scale[k]); scale[k]*=2.f;
                }
            }
        }
        ctx<<=12;
        for(uint j=0;j<64;j++) {
            uint4 a,b;
            uint2 reservoir=0;
            #pragma unroll
            for(uint l=0;l<4;l++) {
                uint2 index=ctx+(state&4095u);
                uint2 e=uint2(lut[index.x],lut[index.y]);
                if(!(l&1u)) reservoir=uint2(gd_refill(packet,pos.x,stop.x),gd_refill(packet,pos.y,stop.y));
                uint2 q=(e+shift)&15u;
                a[l]=q.x; b[l]=q.y;
                state=(state>>12)*(e>>20)+((e>>4)&4095u);
                uint2 bytes=select(uint2(0),uint2(1),state<(1u<<23))+
                            select(uint2(0),uint2(1),state<(1u<<15));
                uint2 bitsRead=bytes<<3;
                state=(state<<bitsRead)|((reservoir>>((32u-bitsRead)&31u))&((uint2(1)<<bitsRead)-1u));
                reservoir<<=bitsRead;
                pos+=bytes;
            }
            float4 wa=fma(float4(a),float4(scale.x),float4(-bias.x));
            float4 wb=fma(float4(b),float4(scale.y),float4(-bias.y));
            sums.x+=dot(wa,((device const float4 *)(x+input.x))[g*64+j]);
            sums.y+=dot(wb,((device const float4 *)(x+input.y))[g*64+j]);
        }
    }
    #pragma unroll
    for(uint k=0;k<2;k++){
        uint2 expected=part+1<parts?points[base[k]+part]:uint2(1u<<23,stop[k]);
        if(any(uint2(state[k],pos[k])!=expected))
            atomic_store_explicit(bad,1u,memory_order_relaxed);
        if(first+k<count) out[(first+k)*parts+part]=sums[k];
    }
}
