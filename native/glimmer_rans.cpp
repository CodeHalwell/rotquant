// One independently addressable byte-rANS stream per contiguous row stripe.
// Input is the pinned Muse Glimmer QAT subset of GGML Q4_K.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {
constexpr int P = 12, M = 1 << P, LOWER = 1 << 23, TABLES = 32;
constexpr int HEADER = 64, BOOK = HEADER + TABLES * 17 * 2;
struct Group {
    float scale, bias;
    uint32_t label;
    int shift, ctx;
};
inline float halfval(const uint8_t* q) {
    _Float16 h;
    std::memcpy(&h, q, 2);
    return float(h);
}
inline int code(const uint8_t *q, int j) {
    return (q[(j / 64) * 32 + (j % 32)] >> ((j & 32) ? 4 : 0)) & 15;
}
inline void put(uint8_t *p, uint32_t v) { std::memcpy(p, &v, 4); }
inline int align4(int x) { return (x+3)&~3; }
}

static int pack_stream(const uint8_t *raw, int blocks, int stripe, int bits, int pair_codes,
                       uint8_t *dst, int capacity, float *reference, const uint8_t *flags) {
    if ((bits==19) != (flags!=nullptr) || pair_codes!=(flags?2:!!pair_codes)) return -1;
    if ((pair_codes && bits==48) || !raw || !dst || blocks <= 0 || blocks > 6000000 || stripe<1 || stripe>128 ||
        blocks%stripe || !(bits==16 || bits==18 || bits==19 || bits==20 || bits==24 || bits==48)) return -1;
    const bool exact = bits==48;
    const int half = exact ? 0 : bits/2, levels = 1<<half;
    const int meta = BOOK + 4*levels;
    const int index = align4(meta+(blocks*bits+7)/8);
    const int bytes = index + 4*(blocks/stripe+1);
    if (capacity < bytes) return -2;
    std::memset(dst,0,bytes);
    // Header offsets in bytes. The codebook is stored in FP32.
    const uint32_t hdr[] = {0x31475251, uint32_t(blocks), uint32_t(stripe), uint32_t(bits),
                            BOOK, uint32_t(meta),uint32_t(index),uint32_t(bytes), uint32_t(pair_codes)};
    std::memcpy(dst,hdr,sizeof(hdr));
    std::vector<Group> groups(blocks);
    std::vector<float> logs(blocks);
    double mean = 0;
    for (int i=0;i<blocks;++i) {
        const auto *p=raw+i*144;
        for (int j=4;j<16;j+=4)
            if (p[j+1]!=p[j] || p[j+2]!=p[j] || p[j+3]!=p[j]) return -3;
        const int a=p[4]&63, b=p[8]&63;
        if (a!=((p[12]&15)|((p[4]>>6)<<4)) || b!=((p[12]>>4)|((p[8]>>6)<<4))) return -4;
        float s=halfval(p)*a, bias=halfval(p+2)*b;
        if (!std::isfinite(s) || !std::isfinite(bias) || s<0 || bias<0) return -5;
        groups[i]={s,bias,0,0,0};
        logs[i]=std::log2(std::max(s,1.e-12f));
        mean+=logs[i];
    }
    mean/=blocks;
    // Allocate more steps near the centre of the log-scale distribution.
    std::vector<float> book(levels);
    for(int j=0;j<levels;++j) {
        const float t=(2.f*j+1)/levels-1.f;
        book[j]=std::exp2(float(mean)+0.72f*t+0.9f*std::pow(t,5.f)+5.f*std::pow(t,21.f));
        std::memcpy(dst+BOOK+4*j,&book[j],4);
    }
    uint32_t hist[TABLES][16]={};
    for (int i=0;i<blocks;++i) {
        auto &g=groups[i];
        const int pair_flag=flags?flags[i]:pair_codes;
        if (pair_flag>1) return -8;
        const auto *p=raw+i*144;
        const float z=g.scale>0 ? g.bias/g.scale : 0.f;
        if (!exact && (!(z>=0 && z<=16) || (g.scale==0 && g.bias!=0))) return -6;
        if (exact) {
            g.shift=int(std::clamp(z,0.f,15.f));
            std::memcpy(dst+meta+6*i,p,4);
            uint16_t pair=(p[4]&63) | ((p[8]&63)<<6) | (g.shift<<12);
            std::memcpy(dst+meta+6*i+4,&pair,2);
        } else {
            int j=std::lower_bound(book.begin(),book.end(),g.scale)-book.begin();
            if (j==levels || (j && g.scale-book[j-1]<book[j]-g.scale)) --j;
            int k=std::clamp(int(z*(levels/16)+0.5f),0,levels-1);
            g.scale=book[j]; g.bias=g.scale*k*(16.f/levels);
            g.shift=k>>(half-4);
            g.ctx=((j>>(half-3))<<2)|((k>>(half-6))&3);
            g.label=(j<<half)|k|(flags?(pair_flag<<18):0);
            const int offset=i*bits;
            uint32_t word=g.label<<(offset&7);
            for(int t=0;t<(bits+(offset&7)+7)/8;++t) dst[meta+(offset>>3)+t]|=word>>(8*t);
        }
        // Adjacent QAT codes share one reconstruction for selected vocabulary rows.
        // Keep the pair midpoint, with a small variance correction for rounding.
        if (pair_flag) {
            g.shift >>= 1;
            g.ctx=((g.ctx>>2)<<2)|((int(g.label)>>(half-5))&3);
            g.scale*=0.98f;
            g.bias=std::fma(g.bias,0.98f,-0.5f*g.scale);
            g.scale*=2.f;
        }
        if (flags) g.ctx=(pair_flag<<4)|((g.ctx>>1)&12)|(g.ctx&3);
        auto *h=hist[g.ctx];
        for (int j=0;j<256;++j) {
            const int q=code(p+16,j)>>pair_flag;
            ++h[(q-g.shift)&15];
            if(reference) reference[i*256+j]=std::fma(g.scale,float(q),-g.bias);
        }
    }
    uint32_t freq[TABLES][16], base[TABLES][16];
    for(int t=0;t<TABLES;++t) {
        double n=0;
        for(int j=0;j<16;++j) n+=hist[t][j];
        int sum=0;
        for(int j=0;j<16;++j) {
            freq[t][j]=n ? std::max(1,int(std::round(hist[t][j]*double(M)/n))) : M/16;
            sum+=freq[t][j];
        }
        while(sum!=M) {
            int best=0; double merit=-1e100;
            for(int j=0;j<16;++j) {
                if (sum>M && freq[t][j]<=1) continue;
                double x=(hist[t][j]*double(M)-n*freq[t][j])*(sum<M ? 1 : -1);
                if(x>merit){best=j;merit=x;}
            }
            int inc=sum<M ? 1 : -1; freq[t][best]+=inc;sum+=inc;
        }
        uint16_t start=0;
        for(int j=0;j<=16;++j){
            std::memcpy(dst+HEADER+2*(t*17+j),&start,2);
            if(j<16){base[t][j]=start;start+=freq[t][j];}
        }
    }
    int cursor=bytes;
    std::vector<uint8_t> buf(2*stripe*256+4);
    for(int start=0; start<blocks; start+=stripe) {
        auto *end=buf.data()+buf.size(), *next=end;
        uint32_t x=LOWER;
        for(int i=start+stripe-1; i>=start; --i) {
            const auto &g=groups[i];
            const uint8_t *q=raw+i*144+16;
            const int pair_flag=flags?flags[i]:pair_codes;
            const auto *f=freq[g.ctx], *b=base[g.ctx];
            for(int j=255;j>=0;--j){
                const int symbol=((code(q,j)>>pair_flag)-g.shift)&15;
                const uint32_t h=f[symbol];
                while(x>=h<<19) {*--next=uint8_t(x); x>>=8;}
                const uint32_t quotient=x/h;
                x=(quotient<<P)+(x-quotient*h)+b[symbol];
            }
        }
        next-=4; put(next,x);
        if (end-next>capacity-cursor) return -7;
        put(dst+index+4*(start/stripe),cursor);
        std::memcpy(dst+cursor,next,end-next);
        cursor+=end-next;
    }
    put(dst+index+4*(blocks/stripe),cursor);
    return cursor;
}

extern "C" int gl_pack(const uint8_t *raw, int blocks, int stripe, int bits, int pair_codes,
                       uint8_t *dst, int capacity, float *reference) {
    return pack_stream(raw,blocks,stripe,bits,pair_codes,dst,capacity,reference,nullptr);
}

extern "C" int gl_pack_blocks(const uint8_t *raw, int blocks, int stripe, int bits, int pair_codes,
                             uint8_t *dst, int capacity, float *reference, const uint8_t *flags) {
    return pack_stream(raw,blocks,stripe,bits,pair_codes,dst,capacity,reference,flags);
}
