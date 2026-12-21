// Dynamic rANS restart points, indexed once at load. Each partial dot verifies
// both its final state and byte cursor against the next point (or the row end).
kernel void gj_tables(device const uchar *packet, device uint *lut,
                      uint i [[thread_position_in_grid]]) {
    device const ushort *cdf=(device const ushort *)(packet+64);
#ifdef GJ_PAIRS
    uint t=i>>8, q=i&255;
    uint a=cdf[257*t+q], b=cdf[257*t+q+1];
    for(uint j=a;j<b;++j) lut[t*4096+j]=((b-a)<<20)|((j-a)<<8)|q;
#else
    uint t=i>>4, q=i&15;
    uint a=cdf[17*t+q], b=cdf[17*t+q+1];
    for(uint j=a;j<b;++j) lut[t*4096+j]=((b-a)<<20)|((j-a)<<4)|q;
#endif
}

template<bool Index, bool Tile = false>
inline void gj_run(device const uchar *packet,device const uint *lut,
                   device uint2 *points,device const float *x, device float *out,
                   device uint *bad, uint width, uint span, uint id, uint first=0) {
    device const uint *h=(device const uint *)packet;
    uint n=h[2],bits=h[3],parts=(n+span-1)/span;
#ifdef GJ_BY_PART
    // Adjacent lanes work on the same interval across stripes. The short
    // final interval now runs on its own instead of idling in each SIMD group.
    uint stripes=h[1]/n;
    uint stripe=Index?id:id%stripes, part=Index?0:id/stripes;
    if(!Index && !Tile) id=stripe*parts+part;
#else
    uint stripe=Index?id:id/parts, part=Index?0:id%parts;
#endif
    if(Tile) { stripe=id/parts+first; part=id%parts; }
    device const float *book=(device const float *)(packet+h[4]);
    device const uchar *meta=packet+h[5];
    device const uint *starts=(device const uint *)(packet+h[6]);
    uint base=stripe*(parts-1);
    uint pos=starts[stripe],stop=starts[stripe+1];
    uint state=word(packet+pos);
    pos+=4;
    if(!Index && part) {
        uint2 seed=points[base+part-1];
        state=seed.x; pos=seed.y;
    }
#ifdef GJ_SHARED
    if (pos < starts[stripe]+4 || pos > stop || state < (1u<<23) || state >= (1u<<31)) {
        atomic_store_explicit((device atomic_uint *)bad,1u,memory_order_relaxed);
        if (!Index && !Tile) out[id]=0;
        return;
    }
#endif
    uint begin=part*span,end=Index?n:min(begin+span,n);
    float acc=0;
    if(!Index && !Tile) x+=(stripe*n*256)%width;
    for(uint g=begin;g<end;g++) {
        if(Index && g && g%span==0) points[base+g/span-1]=uint2(state,pos);
        uint group=stripe*n+g,shift=0,ctx=0;
        float scale=0,bias=0;
        if(bits==48) {
            if(!Index) {
                device const ushort *p=(device const ushort *)meta+3*group;
                uint pair=p[2];
                scale=float(as_type<half>(p[0]))*float(pair&63);
                bias=float(as_type<half>(p[1]))*float((pair>>6)&63);
                shift=pair>>12;
            }
        } else {
            uint offset=group*bits,r=bits/2;
            uint label=word(meta+(offset>>3))>>(offset&7);
            uint mask=(1u<<r)-1,s=(label>>r)&mask,k=label&mask;
            uint paired=bits==19?(label>>18)&1:h[8];
            ctx=((s>>(r-3))<<2)|((k>>(r-(paired?5:6)))&3);
            if(bits==19) ctx=(paired<<4)|((ctx>>1)&12)|(ctx&3);
            if(!Index) {
                scale=book[s]; bias=scale*float(k)*(16.f/float(1u<<r));
                shift=k>>(r-4);
                if(paired) {
                    shift>>=1; scale*=0.98f;
                    bias=fma(bias,0.98f,-0.5f*scale); scale*=2.f;
                }
            }
        }
        device const uint *tbl=lut+4096*ctx;
        for(uint j=0;j<256;j+=4) {
            uint4 codes;
#ifdef GJ_PREFETCH
            uint reservoir=0;
#ifdef GJ_QUAD
            uint origin=pos;
#endif
#endif
#ifdef GJ_PAIRS
            constexpr uint symbols=2;
#else
            constexpr uint symbols=4;
#endif
            #pragma unroll
            for(uint l=0;l<symbols;l++) {
#ifdef GJ_PREFETCH
                // Two symbols need at most four bytes. Keep reads within the
                // stripe even at EOF. An overrun fails the cursor check below.
#ifdef GJ_QUAD
                // A second pair needs four bytes only if both symbols take
                // two. Refill before any symbol with fewer than two left.
                if (!l || (l>=2 && pos-origin>2u)) {
                    origin=pos;
#else
                if (!(l&1)) {
#endif
                    uint p=min(pos,stop-4);
                    uchar4 b=as_type<uchar4>(word(packet+p));
                    reservoir=as_type<uint>(b.wzyx)<<((8*(pos-p))&31);
                }
#endif
                uint e=tbl[state&4095];
#ifdef GJ_PAIRS
                codes[l*2]=(e+shift)&15;
                codes[l*2+1]=((e>>4)+shift)&15;
                state=(state>>12)*(e>>20)+((e>>8)&4095);
#else
                codes[l]=(e+shift)&15;
                state=(state>>12)*(e>>20)+((e>>4)&4095);
#endif
#ifdef GJ_PREFETCH
#ifdef GJ_CLZ
                // After the CDF step state is in [2^11,2^31). Leading
                // zero counts 1..8, 9..16 and 17..20 need 0, 1 and 2 bytes.
                uint shiftBits=(clz(state)-1u)&24u;
                uint nbytes=shiftBits>>3;
#else
                uint nbytes=uint(state<(1u<<23))+uint(state<(1u<<15));
                uint shiftBits=nbytes<<3;
#endif
#ifdef GJ_EXTRACT
                uint payload=shiftBits ? reservoir>>((32-shiftBits)&31) : 0u;
#else
                uint payload=(reservoir>>((32-shiftBits)&31))&((1u<<shiftBits)-1);
#endif
                state=(state<<shiftBits)|payload;
                reservoir<<=shiftBits;
                pos+=nbytes;
#else
                // With a 12-bit CDF two renormalisation bytes always suffice.
                if(state<(1u<<23) && pos<stop) state=(state<<8)|packet[pos++];
                if(state<(1u<<23) && pos<stop) state=(state<<8)|packet[pos++];
#endif
            }
            if(!Index) {
                float4 w=fma(float4(codes),float4(scale),float4(-bias));
                if(Tile) ((device float4 *)out)[((stripe-first)*n+g)*64+j/4]=w;
                else acc+=dot(w,((device const float4 *)x)[g*64+j/4]);
            }
        }
    }
    uint2 expected=uint2(1u<<23,stop);
    if(!Index && part+1<parts) expected=points[base+part];
#ifdef GJ_SHARED
    if(any(expected!=uint2(state,pos)))
        atomic_store_explicit((device atomic_uint *)bad,1u,memory_order_relaxed);
#else
    bad[id]=any(expected!=uint2(state,pos));
#endif
    if(!Index && !Tile) out[id]=acc;
}

kernel void gj_index(device const uchar *packet,device const uint *lut,
                     device uint2 *points,device uint *bad,constant uint &span,
                     uint id [[thread_position_in_grid]]) {
    gj_run<true>(packet,lut,points,(device const float *)packet,(device float *)bad,bad,1,span,id);
}
kernel void gj_dot(device const uchar *packet,device const uint *lut,
                   device uint2 *points,device const float *x,device float *out,
                   device uint *bad,constant uint &width,constant uint &span,
                   uint id [[thread_position_in_grid]]) {
    gj_run<false>(packet,lut,points,x,out,bad,width,span,id);
}
#ifdef GJ_SHARED
kernel void gj_tile(device const uchar *packet,device const uint *lut,
                    device uint2 *points,device float *out,device uint *bad,
                    constant uint &span,constant uint &first,uint id [[thread_position_in_grid]]) {
    gj_run<false,true>(packet,lut,points,out,out,bad,1,span,id,first);
}
#endif
