#ifndef GC_DOT
#define GC_DOT false
#endif
// Compiled with glimmer_rans.metal. 256 weights per block, 32 lanes.
// In the 3-bit part each group holds 32 low shorts followed by 32 high bytes.
kernel void gc_pack(device const uint *src,device uchar *dst, device atomic_uint *bad,
                    uint i [[thread_position_in_grid]]) {
    uint q=src[i];
    if (q & 0x88888888) atomic_store_explicit(bad,1,memory_order_relaxed);
    uint v=0;
    #pragma unroll
    for(uint k=0;k<8;k++) v|=((q>>(k*4))&7)<<(k*3);
    device uchar *g=dst+(i>>5)*96;
    ((device ushort *)g)[i&31]=ushort(v);
    g[64+(i&31)]=uchar(v>>16);
}

// Mode 2 stores the row start in words and a local word offset above the 19-bit label.
inline uint gc_label(device const uint *m,uint g) { return m[4+m[1]+1024+g]; }
kernel void gc_repack(device const uint *src, device const uint *m, device uint *dst,
                      device atomic_uint *bad, uint id [[thread_position_in_grid]]) {
    uint g=id>>5,lane=id&31,meta=gc_label(m,g);
    uint q=src[id];
    dst+=m[4+g/m[0]]+(meta>>19);
    if(!(meta&(1u<<18))) { dst[lane]=q; return; }
    if(q&0x88888888) atomic_store_explicit(bad,1,memory_order_relaxed);
    uint v=0;
    #pragma unroll
    for(uint k=0;k<8;k++) v|=((q>>(k*4))&7)<<(k*3);
    ((device ushort *)dst)[lane]=ushort(v);
    ((device uchar *)dst)[64+lane]=uchar(v>>16);
}

// Header is [groups per row, rows, full rows, exact]. Next come the output
// row indices, two scale tables and the integer metadata or exact float pairs.
inline float2 gc_ab(device const uint *info, uint group, bool pair) {
    device const uint *book=info+4+info[1];
    device const uint *labels=book+1024;
    if (info[3]==1) return ((device const float2 *)labels)[group];
    uint label=labels[group];
    float s=as_type<float>(book[(pair?512:0)+((label>>9)&511)]);
    float b=s*float(label&511)*(1.f/32.f);
    if (pair) {
        s*=0.98f;
        b=fma(b,0.98f,-0.5f*s);
        s*=2.f;
    }
    return float2(s,b);
}

inline uint gc_code(device const uint *p, uint group, uint lane, uint full) {
    if(group<full) return p[group*32+lane];
    device const uchar *g=(device const uchar *)(p+full*32+(group-full)*24);
    return uint(((device const ushort *)g)[lane])|(uint(g[64+lane])<<16);
}

inline void gc_row(device const uint *p,device const uint *m,device const float4 *x,
                   device float *out,uint r,uint lane) {
    uint groups=m[0],full=m[2]*groups;
    bool adaptive=m[3]==2;
    float4 lo=0,hi=0;
    for (uint i=0;i<groups;i++) {
        uint g=r*groups+i;
        uint label=adaptive?gc_label(m,g):0;
        bool pair=adaptive?bool(label&(1u<<18)):r>=m[2];
        uint stride=pair?3:4, mask=pair?7:15;
        uint4 sh=uint4(0,1,2,3)*stride;
        float2 ab=gc_ab(m,g,pair);
        uint q=adaptive?gc_code(p+m[4+r]+(label>>19),0,lane,pair?0:1):gc_code(p,g,lane,full);
        float4 a=float4((uint4(q)>>sh)&mask);
        float4 b=float4((uint4(q>>(stride*4))>>sh)&mask);
        uint j=(i*32+lane)*2;
        lo=fma(fma(a,float4(ab.x),float4(-ab.y)),x[j],lo);
        hi=fma(fma(b,float4(ab.x),float4(-ab.y)),x[j+1],hi);
    }
    float val=simd_sum(dot(lo+hi,float4(1)));
    if(lane==0) out[adaptive?r:m[4+r]]=val;
}


// Two rows share activations in a SIMD group. Specialise the bit width outside
// the reduction loop and handle the single possible mixed pair separately.
template<bool Pair, bool Dot>
inline void gc_two(device const uint *p, device const uint *m,
                   device const float4 *x, device float *out, uint r, uint lane) {
    uint groups=m[0],full=m[2]*groups;
    constexpr uint stride=Pair?3:4,mask=Pair?7:15;
    float4 lo[2]={},hi[2]={};
    float acc[2]={};
    for(uint i=0;i<groups;i+=2) {
        #pragma unroll
        for(uint t=0;t<2;t++) {
            uint j=((i+t)*32+lane)*2;
            float4 x0=x[j],x1=x[j+1];
            float sumx=dot(x0+x1,float4(1));
            #pragma unroll
            for(uint l=0;l<2;l++) {
                uint g=(r+l)*groups+i+t;
                float2 ab=gc_ab(m,g,Pair);
                uint q;
                if(Pair) {
                    device const uchar *z=(device const uchar *)(p+full*32+(g-full)*24);
                    q=uint(((device const ushort *)z)[lane])|(uint(z[64+lane])<<16);
                } else q=p[g*32+lane];
                uint4 sh=uint4(0,1,2,3)*stride;
                float4 a=float4((uint4(q)>>sh)&mask);
                float4 b=float4((uint4(q>>(stride*4))>>sh)&mask);
                if(Dot) acc[l]+=ab.x*(dot(a,x0)+dot(b,x1))-ab.y*sumx;
                else {
                    lo[l]=fma(fma(a,float4(ab.x),float4(-ab.y)),x0,lo[l]);
                    hi[l]=fma(fma(b,float4(ab.x),float4(-ab.y)),x1,hi[l]);
                }
            }
        }
    }
    #pragma unroll
    for(uint l=0;l<2;l++) {
        float v=simd_sum(Dot?acc[l]:dot(lo[l]+hi[l],float4(1)));
        if(lane==0) out[m[4+r+l]]=v;
    }
}
#ifdef GC_MIXED_TWO
// Reuse one activation load for two adjacent adaptive rows. The precision
// and start of each codeword are uniform across the 32 lanes of a block.
inline void gc_mixed_two(device const uint *p, device const uint *m,
                         device const float4 *x, device float *out, uint r, uint lane) {
    uint groups=m[0];
    device const uint *row0=p+m[4+r], *row1=p+m[5+r];
    device const uint *tags=m+4+m[1]+1024+r*groups;
    float acc[2]={};
    float4 lo[2]={},hi[2]={};
    for(uint i=0;i<groups;i+=2) {
        #pragma unroll
        for(uint t=0;t<2;t++) {
            uint j=((i+t)*32+lane)*2;
            float4 x0=x[j],x1=x[j+1];
            #ifdef GC_MIXED_DOT
            float sumx=dot(x0+x1,float4(1));
            #endif
            #pragma unroll
            for(uint l=0;l<2;l++) {
                uint tag=tags[l*groups+i+t];
                bool pair=bool(tag&(1u<<18));
                device const uint *base=(l?row1:row0)+(tag>>19);
                uint q=gc_code(base,0,lane,pair?0:1);
                float2 ab=gc_ab(m,(r+l)*groups+i+t,pair);
                uint stride=pair?3:4, mask=pair?7:15;
                uint4 sh=uint4(0,1,2,3)*stride;
                float4 a=float4((uint4(q)>>sh)&mask);
                float4 b=float4((uint4(q>>(stride*4))>>sh)&mask);
                #ifdef GC_MIXED_DOT
                acc[l]+=ab.x*(dot(a,x0)+dot(b,x1))-ab.y*sumx;
                #else
                lo[l]=fma(fma(a,float4(ab.x),float4(-ab.y)),x0,lo[l]);
                hi[l]=fma(fma(b,float4(ab.x),float4(-ab.y)),x1,hi[l]);
                #endif
            }
        }
    }
    #pragma unroll
    for(uint l=0;l<2;l++) {
        #ifndef GC_MIXED_DOT
        acc[l]=dot(lo[l]+hi[l],float4(1));
        #endif
        float v=simd_sum(acc[l]);
        if(!lane) out[r+l]=v;
    }
}
#endif

template<bool Dot>
inline void gc_block(device const uint *p,device const uint *m,device const float4 *x,
                     device float *out,uint r,uint lane) {
    if(m[3]==2) {
        #ifdef GC_MIXED_TWO
        gc_mixed_two(p,m,x,out,r,lane);
        #else
        gc_row(p,m,x,out,r,lane);
        gc_row(p,m,x,out,r+1,lane);
        #endif
    }
    else if(r>=m[2]) gc_two<true,Dot>(p,m,x,out,r,lane);
    else if(r+2<=m[2]) gc_two<false,Dot>(p,m,x,out,r,lane);
    else {
        gc_row(p,m,x,out,r,lane);
        gc_row(p,m,x,out,r+1,lane);
    }
}
#ifndef GC_PACKED_ROWS
kernel void gc_single(device const uint *p,device const uint *m,device const float4 *x,
                   device float *out,uint id [[thread_position_in_grid]]) {
    gc_row(p,m,x,out,id>>5,id&31);
}

kernel void gc_dot(device const uint *p,device const uint *m,device const float4 *x,
                   device float *out,uint id [[thread_position_in_grid]]) {
    gc_block<GC_DOT>(p,m,x,out,(id>>5)*2,id&31);
}

kernel void gl_qkvg(device const uint *qc, device const uint *qa,
                    device const uint *kc, device const uint *ka,
                    device const uint *vc, device const uint *va,
                    device const uint *gc, device const uint *ga,
                    device const float4 *x, device float *q, device float *k,
                    device float *v, device float *gate,
                    uint id [[thread_position_in_grid]]) {
    uint r=(id>>5)*2,l=id&31;
    if (r<4096) gc_block<GC_DOT>(qc,qa,x,q,r,l);
    else if (r<4352) gc_block<GC_DOT>(kc,ka,x,k,r-4096,l);
    else if (r<4608) gc_block<GC_DOT>(vc,va,x,v,r-4352,l);
    else gc_block<GC_DOT>(gc,ga,x,gate,r-4608,l);
}

kernel void gl_pair(device const uint *gc, device const uint *ga,
                    device const uint *uc, device const uint *ua,
                    device const float4 *x, device float *gate, device float *up,
                    uint id [[thread_position_in_grid]]) {
    uint r=(id>>5)*2;
    if (r<19968) gc_block<GC_DOT>(gc,ga,x,gate,r,id&31);
    else gc_block<GC_DOT>(uc,ua,x,up,r-19968,id&31);
}

kernel void gc_expand(device const uint *p,device const uint *m,device float4 *out,
                      constant uint &offset, uint id [[thread_position_in_grid]]) {
    uint g=offset*m[0]+(id>>5), lane=id&31,full=m[0]*m[2];
    bool adaptive=m[3]==2;
    uint label=adaptive?gc_label(m,g):0;
    bool pair=adaptive?bool(label&(1u<<18)):g>=full;
    float2 ab=gc_ab(m,g,pair);
    uint q=adaptive?gc_code(p+m[4+g/m[0]]+(label>>19),0,lane,pair?0:1):gc_code(p,g,lane,full);
    uint stride=pair?3:4, mask=pair?7:15;
    uint4 sh=uint4(0,1,2,3)*stride;
    uint row=g/m[0], col=(g%m[0])*32+lane;
    uint j=(((adaptive?row:m[4+row])-offset)*m[0]*32+col)*2;
    out[j]=fma(float4((uint4(q)>>sh)&mask),float4(ab.x),float4(-ab.y));
    out[j+1]=fma(float4((uint4(q>>(4*stride))>>sh)&mask),float4(ab.x),float4(-ab.y));
}
#endif
