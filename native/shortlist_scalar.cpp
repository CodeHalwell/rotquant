// Streaming research format. Each 128-value group holds an FP16 scale
// followed by bit planes (16 bytes per plane). All byte order is little endian.
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
constexpr int N = 128;
using half_t = _Float16;
constexpr float book2[] = {0.452780f, 1.510418f};
constexpr float book3[] = {0.245094f, 0.756005f, 1.343909f, 2.151946f};

template<int stride> inline void stage(float * v) {
    for (int i = 0; i < N; i += 2*stride)
        for (int j = 0; j < stride; ++j) {
            const float a = v[i+j], b = v[i+j+stride];
            v[i+j] = a+b;
            v[i+j+stride] = a-b;
        }
}
inline void transform(float * v) {
    stage<1>(v); stage<2>(v); stage<4>(v); stage<8>(v);
    stage<16>(v); stage<32>(v); stage<64>(v);
}
template<int bits> inline float level(int x) {
    if constexpr(bits==1) return 1;
    if constexpr(bits==2) return book2[x];
    return book3[x];
}
template<int bits, bool refine> inline void encode(const float * x, uint8_t * out) {
    float energy = 0, dot = 0, norm = 0;
    if constexpr(bits>1) {
        for (int i=0; i<N; ++i) energy += x[i]*x[i];
    }
    const float s = std::sqrt(energy/N);
    alignas(64) uint8_t q[N];
    for(int i=0; i<N; ++i) {
        float a = std::fabs(x[i]);
        int m = 0;
        if constexpr(bits==2) m = a > 0.981599f*s;
        if constexpr(bits==3) m = (a > 0.5005495f*s) + (a > 1.049957f*s) + (a > 1.7479275f*s);
        float c = level<bits>(m);
        q[i] = m*2 + (x[i]<0);
        dot += a*c;
        norm += c*c;
    }
    half_t scale = half_t(dot/norm);
    // Alternate nearest levels and least squares in the stored FP16 format.
    // Each assignment uses the actual rounded scale from the preceding pass.
    if constexpr(refine && bits>1) {
        for(int pass=0;pass<3;++pass) {
            float old = float(scale);
            dot = norm = 0;
            for(int i=0;i<N;++i) {
                const float a = std::fabs(x[i]);
                int m;
                if constexpr(bits==2) m = a > 0.981599f*old;
                else m = (a > 0.5005495f*old) + (a > 1.049957f*old) + (a > 1.7479275f*old);
                const float c = level<bits>(m);
                q[i] = m*2 + (x[i]<0);
                dot += a*c;
                norm += c*c;
            }
            scale = half_t(dot/norm);
            if(float(scale)==old) break;
        }
    }
    std::memcpy(out, &scale, 2);
    for(int p=0;p<bits;++p) for(int j=0;j<16;++j) {
        unsigned b=0;
        for(int t=0;t<8;++t) b |= ((q[16*t+j] >> p)&1)<<t;
        out[2+16*p+j]=uint8_t(b);
    }
}
template<int bits> inline void decode(const uint8_t * in, float * y) {
    half_t scale;
    std::memcpy(&scale,in,2);
    for(int t=0;t<8;++t) for(int j=0;j<16;++j) {
        int q = 0;
        for(int p=0;p<bits;++p) q |= ((in[2+16*p+j]>>t)&1)<<p;
        const float a=float(scale)*level<bits>(q>>1);
        y[t*16+j]=(q&1)? -a:a;
    }
}
template<int bits, bool refine=false> int apply(const float * x, float * y, uint8_t * packed,
                           const float * signs, int width, int count) {
    for(int row=0;row<count;row+=N) {
        uint8_t * f = packed+(row/N)*(2+16*bits);
        alignas(64) float v[N];
        const float * mask = signs ? signs + row%width : nullptr;
        if(x) {
            if(mask) {
                for(int j=0;j<N;++j) v[j]=x[row+j]*mask[j];
                transform(v);
                encode<bits,refine>(v, f);
            } else encode<bits,refine>(x+row, f);
        }
        if(y) {
            if(mask) {
                decode<bits>(f, v);
                transform(v);
                for(int j=0;j<N;++j) y[row+j] = v[j]*mask[j]*(1.0f/N);
            } else decode<bits>(f, y+row);
        }
    }
    return 0;
}
}
extern "C" int rq_stream(const float * x, float * y, uint8_t * packed,
                         const float * signs, int width, int n, int bits) {
    if(!packed || (!x && !y) || width<=0 || width%N || n<=0 || n%width) return -1;
    switch (bits) {
        case 1: return apply<1>(x,y,packed,signs,width,n);
        case 2: return apply<2>(x,y,packed,signs,width,n);
        case 3: return apply<3>(x,y,packed,signs,width,n);
        default: return -1;
    }
}


extern "C" int rq_stream_refit(const float * x, float * y, uint8_t * packed,
                               const float * signs, int width, int n, int bits) {
    if(!packed || !x || width<=0 || width%N || n<=0 || n%width) return -1;
    if(bits==2) return apply<2,true>(x,y,packed,signs,width,n);
    if(bits==3) return apply<3,true>(x,y,packed,signs,width,n);
    return -1;
}
