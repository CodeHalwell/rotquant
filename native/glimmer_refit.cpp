// Fit 8 reconstruction levels to a QAT block. Preserve the original Q4_K
// layout for the downstream pair encoder. The byte stream needs no new mode.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
float half(const uint8_t *p) {
    _Float16 v;
    std::memcpy(&v,p,2);
    return float(v);
}
void store(uint8_t *p, float v) {
    _Float16 h = v;
    std::memcpy(p,&h,2);
}
int level(int q, int phase) {
    return std::clamp((q+phase)/2,0,7);
}
}

// One call per contiguous batch of selected rows. The caller gives one
// positive input energy per column and validates the source shard digest.
extern "C" int gl_refit(uint8_t *p, int rows, int width, const float *energy) {
    if (!p || !energy || rows<=0 || width<=0 || width%256) return -1;
    for (int r=0;r<rows;++r) for(int col=0;col<width;col+=256,p+=144) {
        float s=half(p)*(p[4]&63), b=half(p+2)*(p[8]&63);
        if (!std::isfinite(s) || !std::isfinite(b) || s<0 || b<0) return -2;
        if (s<1e-8f) continue;
        float hist[16]={};
        for(int j=0;j<128;++j) {
            int idx=col+2*(j&~31)+(j&31);
            int v=p[16+j];
            hist[v&15]+=energy[idx];
            hist[v>>4]+=energy[idx+32];
        }
        // Regress original code on the paired code, trying the two alternative
        // edge saturations. Evaluate the actual constrained affine mapping.
        double best=1e100;
        int phase=0;
        float scale=s,bias=b;
        for(int delta : {0,1,-1}) {
            double n=0,x=0,y=0,xx=0,xy=0;
            for(int j=0;j<16;++j) {
                double t=level(j,delta), h=hist[j];
                n+=h; x+=h*t; y+=h*j; xx+=h*t*t; xy+=h*t*j;
            }
            double det=xx*n-x*x;
            if(det<1e-8) continue;
            double a=std::clamp((xy*n-x*y)/det,1.6,2.4);
            double offset=(y-a*x)/n;
            double u=a*s/1.96;
            double z=std::clamp((b-offset*s)/0.98+0.5*u,0.0,15.96*u);
            double err=0;
            for(int j=0;j<16;++j) {
                double e=0.98*((2*level(j,delta)+0.5)*u-z)-(s*j-b);
                err+=hist[j]*e*e;
            }
            if (err<best) {best=err; phase=delta; scale=u; bias=z;}
        }
        if (best==1e100) continue;
        store(p,scale);store(p+2,bias);
        std::memset(p+4,1,8); std::memset(p+12,17,4);
        for(int j=16;j<144;++j) {
            int v=p[j];
            p[j]=2*level(v&15,phase)+32*level(v>>4,phase);
        }
    }
    return 0;
}
