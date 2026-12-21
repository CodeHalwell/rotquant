#include <metal_stdlib>
using namespace metal;

// Expand compact per-projection CDFs into one reusable 512 KiB lookup buffer.
kernel void gl_tables(device const uchar *packet, device uint *lut,
                      uint i [[thread_position_in_grid]]) {
    device const ushort *cdf=(device const ushort *)(packet+64);
    uint t=i>>4, q=i&15;
    uint a=cdf[17*t+q], b=cdf[17*t+q+1];
    for(uint j=a;j<b;++j) lut[t*4096+j]=((b-a)<<20)|(a<<4)|q;
}

inline uint word(device const uchar *p) {
    return uint(p[0]) | (uint(p[1])<<8) | (uint(p[2])<<16) | (uint(p[3])<<24);
}

template<bool Dot>
inline void unpack(device const uchar *packet,device const uint *lut,device float *out,
                   device uint *bad,device const float *input,uint stripe,uint width,
                   uint first=0) {
    device const uint *h=(device const uint *)packet;
    uint n=h[2], bits=h[3];
    device const float *book=(device const float *)(packet+h[4]);
    device const uchar *meta=packet+h[5];
    device const uint *starts=(device const uint *)(packet+h[6]);
    uint pos=starts[stripe],stop=starts[stripe+1];
    uint state=word(packet+pos);
    pos+=4;
    float sum=0;
    device const float *x=input;
    if(Dot) x+=((stripe*n*256)%width);
    for(uint g=0;g<n;++g) {
        uint group=stripe*n+g, shift=0, ctx=0;
        float scale, bias;
        if(bits==48) {
            device const uchar *p=meta+6*group;
            uint pair=uint(p[4])|(uint(p[5])<<8);
            scale=float(as_type<half>(ushort(p[0]|(uint(p[1])<<8))))*float(pair&63);
            bias=float(as_type<half>(ushort(p[2]|(uint(p[3])<<8))))*float((pair>>6)&63);
            shift=pair>>12;
        } else {
            uint offset=group*bits, r=bits/2;
            uint label=word(meta+(offset>>3))>>(offset&7);
            uint mask=(1u<<r)-1, s=(label>>r)&mask, k=label&mask;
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
        for(uint j=0;j<256;++j) {
            uint rem=state&4095,entry=lut[4096*ctx+rem];
            float w=fma(scale,float((entry+shift)&15),-bias);
            if(Dot) sum=fma(w,x[g*256+j],sum);
            else out[(group-first*n)*256+j]=w;
            state=(state>>12)*(entry>>20)+rem-((entry>>4)&4095);
            while(state<(1u<<23) && pos<stop) state=(state<<8)|packet[pos++];
        }
    }
    bad[stripe-first]=(state!=(1u<<23) || pos!=stop);
    if(Dot) out[stripe]=sum;
}

kernel void gl_decode(device const uchar *packet,device const uint *lut, device float *out,
                      device uint *bad,uint stripe [[thread_position_in_grid]]) {
    unpack<false>(packet,lut,out,bad,out,stripe,1);
}
// Embedding lookup needs only the independently coded stripes of one row.
kernel void gl_lookup(device const uchar *packet,device const uint *lut,device float *out,
                      device uint *bad,constant uint &first,uint id [[thread_position_in_grid]]) {
    unpack<false>(packet,lut,out,bad,out,id+first,1,first);
}
kernel void gl_dot(device const uchar *packet,device const uint *lut,device float *out,
                   device uint *bad,device const float *x,constant uint &width,
                   uint stripe [[thread_position_in_grid]]) {
    unpack<true>(packet,lut,out,bad,x,stripe,width);
}
