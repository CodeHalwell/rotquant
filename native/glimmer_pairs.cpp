// Convert verified Glimmer packets into two-symbol byte-rANS at load time.
// The original packet is checked by inspect_packet before this entry point.
// Its scale book and group labels are copied byte for byte.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {
constexpr unsigned M=4096, LOW=1u<<23, OLD=64+32*17*2, NEW=64+32*257*2;
using U=uint32_t;
using Byte=uint8_t;
using Histogram=std::array<U,32*256>;
U get(const Byte *p) { U u; std::memcpy(&u,p,4); return u; }
void put(Byte *p,U u) { std::memcpy(p,&u,4); }

template<class Task>
bool run(U threads, Task task) {
    std::vector<std::thread> group;
    std::array<int,8> success{};
    try {
        for(U i=0;i<threads;++i) group.emplace_back([&,i]{
            try { success[i]=task(i); } catch(...) { success[i]=0; }
        });
    } catch(...) {
        for(auto &t:group)t.join();
        return false;
    }
    for(auto &t:group)t.join();
    return std::all_of(success.begin(),success.begin()+threads,[](int ok){return ok;});
}

// Allocate exactly 4096 states. Unobserved pairs do not need a slot.
// The unused companion of a constant symbol keeps frequency below 4096.
void normalise(const U *hist,uint16_t *cdf) {
    double count=0;
    for(int i=0;i<256;++i)count+=hist[i];
    int total=0, freq[256];
    for(int i=0;i<256;++i){
        freq[i]=count ? (hist[i]?std::max(1,int(std::round(double(hist[i])*M/count))):0):16;
        total+=freq[i];
    }
    while(total!=M){
        int best=-1,inc=total<int(M)?1:-1;
        double score=-1e99;
        for(int i=0;i<256;++i) {
            if (!hist[i] || (inc<0 && freq[i]<=1)) continue;
            double x=(double(hist[i])*M-count*freq[i])*inc;
            if(x>score) {best=i;score=x;}
        }
        freq[best]+=inc; total+=inc;
    }
    for(int i=0;i<256;++i)if(freq[i]==M){freq[i]--;freq[i^1]++;}
    cdf[0]=0;
    for(int i=0;i<256;++i)cdf[i+1]=cdf[i]+freq[i];
}

int convert(const Byte *src,U length,Byte *dst,U capacity,U workers) {
    if (!src || !dst || length<OLD || get(src)!=0x31475251 || !workers || workers>8) return -1;
    U blocks=get(src+4),stripe=get(src+8),bits=get(src+12),meta=get(src+20),
      index=get(src+24),body=get(src+28),pair=get(src+32);
    if (!stripe || stripe>128 || !blocks || blocks>6000000 || blocks%stripe ||
        !(bits==18 || bits==19 || bits==48) || get(src+16)!=OLD ||
        pair>2 || ((bits==19)!=(pair==2)) || (bits==48 && pair) ||
        meta!=OLD+(bits==48?4:2048) || index!=meta+4*((blocks*bits+31)/32) ||
        body!=index+4*(blocks/stripe+1) || body>length || body+NEW-OLD>capacity) return -2;
    const U streams=blocks/stripe;
    workers=std::min(workers,streams);
    std::vector<U> lut(32*M);
    for(U t=0;t<32;++t) {
        uint16_t cdf[17]; std::memcpy(cdf,src+64+34*t,sizeof(cdf));
        if(cdf[0] || cdf[16]!=M) return -3;
        for(U q=0;q<16;++q){
            U a=cdf[q],b=cdf[q+1];
            if(a>=b || b>M)return -3;
            for(U j=a;j<b;++j)lut[t*M+j]=((b-a)<<20)|((j-a)<<4)|q;
        }
    }
    if(get(src+index)!=body || get(src+index+4*streams)!=length)return -4;
    std::vector<Histogram> hist(workers,Histogram{});
    std::vector<Byte> symbol(blocks*128),ctx(blocks);
    auto start=[&](U t){return streams*t/workers;};
    if(!run(workers,[&](U t){
        for(U i=start(t);i<start(t+1);++i){
            U p=get(src+index+4*i),stop=get(src+index+4*(i+1));
            if(p<body || stop>length || p>stop || stop-p<4)return false;
            U state=get(src+p); p+=4;
            if(state<LOW || state>=(1u<<31))return false;
            for(U g=i*stripe;g<(i+1)*stripe;++g){
                U c=0;
                if(bits!=48){
                    U off=g*bits,v=get(src+meta+off/8)>>(off%8);
                    U flag=bits==19?(v>>18)&1:pair;
                    c=(((v>>15)&7)<<2)|((v>>(flag?4:3))&3);
                    if(bits==19)c=(flag<<4)|((c>>1)&12)|(c&3);
                }
                ctx[g]=c;
                const U *table=lut.data()+c*M;
                for(U j=0;j<128;++j){
                    U z=0;
                    for(U k=0;k<2;++k){
                        U e=table[state&4095];
                        z|=(e&15)<<(4*k);
                        state=(state>>12)*(e>>20)+((e>>4)&4095);
                        while(state<LOW){if(p==stop)return false;state=(state<<8)|src[p++];}
                    }
                    symbol[g*128+j]=Byte(z); ++hist[t][c*256+z];
                }
            }
            if(state!=LOW || p!=stop)return false;
        }
        return true;
    }))return -5;

    std::memcpy(dst,src,64);
    put(dst,0x32505247);
    for(int off=16;off<=28;off+=4)put(dst+off,get(src+off)+NEW-OLD);
    std::memcpy(dst+NEW,src+OLD,index-OLD);
    std::array<uint16_t,32*257> cdf;
    for(U t=1;t<workers;++t)for(U j=0;j<32*256;++j)hist[0][j]+=hist[t][j];
    for(U c=0;c<32;++c)normalise(hist[0].data()+c*256,cdf.data()+c*257);
    std::memcpy(dst+64,cdf.data(),sizeof(cdf));
    std::vector<std::vector<Byte>> pages(workers);
    std::vector<U> offsets(streams);
    if(!run(workers,[&](U t){
        auto &page=pages[t];
        page.reserve(length/workers);
        std::vector<Byte> buf(4+stripe*256);
        for(U i=start(t);i<start(t+1);++i){
            U state=LOW;
            auto end=buf.data()+buf.size(),next=end;
            for(U g=(i+1)*stripe;g-->i*stripe;){
                const auto *base=cdf.data()+ctx[g]*257;
                for(U j=128;j-->0;){
                    U q=symbol[g*128+j],a=base[q],freq=base[q+1]-a;
                    if(!freq)return false;
                    while(state>=freq<<19){*--next=Byte(state);state>>=8;}
                    U v=state/freq;
                    state=(v<<12)+(state-v*freq)+a;
                }
            }
            next-=4;put(next,state);offsets[i]=page.size();
            page.insert(page.end(),next,end);
        }
        return true;
    }))return -6;
    U cursor=body+NEW-OLD;
    for(U t=0;t<workers;++t) {
        if(pages[t].size()>capacity-cursor)return -7;
        for(U i=start(t);i<start(t+1);++i)put(dst+index+(NEW-OLD)+4*i,cursor+offsets[i]);
        std::memcpy(dst+cursor,pages[t].data(),pages[t].size());cursor+=pages[t].size();
    }
    put(dst+index+(NEW-OLD)+4*streams,cursor);
    return int(cursor);
}
}

extern "C" int gl_pairs(const Byte *src,U length,Byte *dst,U capacity,U workers) {
    try {return convert(src,length,dst,capacity,workers);} catch(...) {return -8;}
}
