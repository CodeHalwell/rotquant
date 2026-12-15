// Metal route evaluation for the mapped Qwen4 split layer format. Dispatch
// all eight experts in parallel. The surrounding ggml graph still owns the
// router, rank-nine response, shared expert and final weighted reduction.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "qwen4_metal.h"

#include <algorithm>
#include <mutex>
#include <string>
#include <unistd.h>

namespace rq4 {
namespace {

constexpr char shader[] = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Matrix { uint scales, codes, signs, book, bits; };
struct Input { float x[2048]; int ids[8]; };

#define PARAMS device const uchar *file [[buffer(0)]], \
    constant Matrix *mat [[buffer(1)]], device const Input *inputs [[buffer(2)]], \
    device float *rotated [[buffer(3)]], device float *middle [[buffer(4)]], \
    device float *output [[buffer(5)]], constant ushort *trits [[buffer(6)]], \
    device const float4 *lut [[buffer(7)]], uint index [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]

template<bool Down>
inline void rotate_input(device const uchar *file, constant Matrix *mat,
                         device const Input *inputs, device float *rotated,
                         device const float *middle, uint index, ushort lane) {
    constexpr uint width = Down ? 512 : 2048;
    uint route = index / (width / 4);
    uint col = (index % (width / 4) / 32) * 128 + lane;
    uint slot = inputs[route / 8].ids[route % 8];
    device const char *signs = (device const char *)(file + mat[3*slot + (Down ? 2 : 0)].signs);
    device const float *x = Down ? middle + route * 1024 : inputs[route / 8].x;
    float4 a;
    for (int j = 0; j < 4; ++j) {
        uint c = col + 32*j;
        float v = x[c];
        if (Down) v = (v / (1.0f + precise::exp(-v))) * x[512+c];
        a[j] = v * float(signs[c]);
    }
    for (ushort step = 1; step < 32; step *= 2) {
        float4 other = simd_shuffle_xor(a, step);
        a = (lane & step) ? other - a : a + other;
    }
    float4 b = float4(a.x+a.y, a.x-a.y, a.z+a.w, a.z-a.w);
    a = float4(b.xy+b.zw, b.xy-b.zw) * 0.08838834764831844f;
    for (int j = 0; j < 4; ++j) rotated[route*width + col + 32*j] = a[j];
}

template<int Bits, int Groups>
inline float dot_row(device const uchar *file, Matrix m, device const float *x,
                     uint row, ushort lane, constant ushort *trits, device const float4 *lut) {
    constexpr uint stride = Bits == 1 ? 26 : Bits * 16;
    device const half *scales = (device const half *)(file + m.scales);
    float4 sum = 0;
    for (int g = 0; g < Groups; ++g) {
        uint group = row * Groups + g;
        float scale = float(scales[group]);
        device const uchar *q = file + m.codes + stride * group;
        float4 w;
        if (Bits == 1) {
            uint col = 4*lane;
            uint j = col / 5;
            uint tr = trits[q[j]] | (uint(trits[q[j+1]]) << 10);
            w = lut[(tr >> (2*(col%5))) & 255];
        } else if (Bits == 2) {
            w = lut[256 + q[lane]];
        } else if (Bits == 3) {
            uint j = 3*lane/2;
            uint word = q[j] | (uint(q[j+1]) << 8);
            w = lut[512 + ((word >> (4*(lane%2))) & 4095)];
        } else {
            device const float2 *pairs = (device const float2 *)(lut + 4608);
            w = float4(pairs[q[2*lane]], pairs[q[2*lane+1]]);
        }
        sum = fma(((device const float4 *)x)[32*g+lane], w*scale, sum);
    }
    return simd_sum((sum.x+sum.z)+(sum.y+sum.w));
}

template<bool Down>
inline void projection(device const uchar *file, constant Matrix *mat,
                       device const Input *inputs, device const float *rotated,
                       device float *out, constant ushort *trits, device const float4 *lut, uint index, ushort lane) {
    constexpr uint rows = Down ? 2048 : 1024;
    constexpr int groups = Down ? 4 : 16;
    uint warp = index / 32, route = warp / rows, row = warp % rows;
    uint slot = inputs[route / 8].ids[route % 8];
    Matrix m = mat[3*slot + (Down ? 2 : row/512)];
    if (!Down) row %= 512;
    device const float *x = rotated + route * 128 * groups;
    float y = m.bits == 1 ? dot_row<1,groups>(file, m, x, row, lane, trits, lut)
            : m.bits == 2 ? dot_row<2,groups>(file, m, x, row, lane, trits, lut)
            : m.bits == 3 ? dot_row<3,groups>(file, m, x, row, lane, trits, lut)
                          : dot_row<4,groups>(file, m, x, row, lane, trits, lut);
    if (lane == 0) out[warp] = y;
}

kernel void rq4_input(PARAMS) {
    rotate_input<false>(file, mat, inputs, rotated, middle, index, lane);
}
kernel void rq4_gate_up(PARAMS) {
    projection<false>(file, mat, inputs, rotated, middle, trits, lut, index, lane);
}
kernel void rq4_silu(PARAMS) {
    rotate_input<true>(file, mat, inputs, rotated, middle, index, lane);
}
kernel void rq4_down(PARAMS) {
    projection<true>(file, mat, inputs, rotated, output, trits, lut, index, lane);
}
struct Layout { uint hidden, ids, scores; };
struct Correction { float coeff[256][9]; float basis[9][2048]; };
kernel void rq4_pack(device const float *hidden [[buffer(0)]],
                     device const int *ids [[buffer(1)]],
                     device Input *packed [[buffer(2)]],
                     constant Layout &layout [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    uint t = i / 2048, j = i % 2048;
    packed[t].x[j] = hidden[layout.hidden*t + j];
    // Invalid indices must never access the layer mmap. The final kernel
    // checks the original ids again and propagates an invalid result.
    if (j < 8) packed[t].ids[j] = clamp(ids[layout.ids*t + j], 0, 255);
}
kernel void rq4_combine(device const float *values [[buffer(0)]],
                        device const int *ids [[buffer(1)]],
                        device const float *scores [[buffer(2)]],
                        device const Correction *correction [[buffer(3)]],
                        device float *dst [[buffer(4)]],
                        constant Layout &layout [[buffer(5)]],
                        uint i [[thread_position_in_grid]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    uint t = i / 2048, j = i % 2048;
    float y = 0, latent = 0;
    for (uint k=0; k<8; ++k) {
        int id = ids[t*layout.ids + k];
        if (id < 0 || id >= 256) { dst[i] = NAN; return; }
        float s = scores[t*layout.scores + k];
        y += s * values[(t*8+k)*2048+j];
        if (lane < 9) latent += s * correction->coeff[id][lane];
    }
    for (ushort r=0; r<9; ++r)
        y += simd_broadcast(latent, r) * correction->basis[r][j];
    dst[i] = y;
}
)MSL";

constexpr int batch = MetalExperts::graph_batch;
struct Matrix { std::uint32_t scales, codes, signs, book, bits; };
struct Input { float x[2048]; std::int32_t ids[8]; };
static_assert(sizeof(Matrix) == 20 && sizeof(Input) == 8224);
static_assert((MetalExperts::graph_rows(1) - 1) * 2048 * 4 >=
              sizeof(Input) + 8 * (2048 + 1024 + 2048) * 4);

void check(bool success, const char *failure, NSError *error = nil) {
    if (success) return;
    throw std::runtime_error(std::string("RotQuant Metal: ") + failure +
                             (error ? std::string(": ") + error.localizedDescription.UTF8String : ""));
}

struct Context {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline[6];
    id<MTLBuffer> input, rotated, middle, out, trits;
    std::mutex mutex;

    Context() {
        device = MTLCreateSystemDefaultDevice();
        check(device && device.hasUnifiedMemory, "an Apple unified-memory GPU is required");
        queue = [device newCommandQueue];
        check(queue != nil, "command queue creation failed");
        MTLCompileOptions *options = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
        } else {
#endif
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            options.fastMathEnabled = NO;
#pragma clang diagnostic pop
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        }
#endif
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:shader]
                                                    options:options error:&error];
        check(library != nil, "kernel compilation failed", error);
        NSArray<NSString *> *names = @[@"rq4_input", @"rq4_gate_up", @"rq4_silu", @"rq4_down",
                                      @"rq4_pack", @"rq4_combine"];
        for (int i = 0; i < 6; ++i) {
            auto fn = [library newFunctionWithName:names[i]];
            check(fn != nil, "missing kernel");
            pipeline[i] = [device newComputePipelineStateWithFunction:fn error:&error];
            check(pipeline[i] != nil, "pipeline creation failed", error);
            check(pipeline[i].threadExecutionWidth == 32 &&
                  pipeline[i].maxTotalThreadsPerThreadgroup >= 128, "unsupported SIMD width");
        }
        input = [device newBufferWithLength:batch*sizeof(Input) options:MTLResourceStorageModeShared];
        rotated = [device newBufferWithLength:batch*8*2048*4 options:MTLResourceStorageModePrivate];
        middle = [device newBufferWithLength:batch*8*1024*4 options:MTLResourceStorageModePrivate];
        out = [device newBufferWithLength:batch*8*2048*4 options:MTLResourceStorageModeShared];
        std::uint16_t codes[256];
        for (int i = 0; i < 256; ++i) codes[i] = std::uint16_t(expert_detail::trits[i]);
        trits = [device newBufferWithBytes:codes length:sizeof(codes) options:MTLResourceStorageModeShared];
        check(input && rotated && middle && out && trits, "scratch allocation failed");
    }
};

Context &context() {
    static Context state;
    return state;
}

std::uint32_t offset(const std::uint8_t *base, std::size_t size, const void *ptr, std::size_t len) {
    auto start = reinterpret_cast<std::uintptr_t>(ptr) - reinterpret_cast<std::uintptr_t>(base);
    check(start <= size && len <= size - start && start % 4 == 0, "invalid layer span");
    return std::uint32_t(start);
}

}  // namespace

struct MetalExperts::Impl {
    id<MTLBuffer> file, descriptors, lut, correction;

    Impl(const std::uint8_t *base, std::size_t size, const Projection (*matrix)[3]) {
        @autoreleasepool {
            const auto page = std::size_t(getpagesize());
            check(base && size && matrix && size <= (1u << 30) &&
                  reinterpret_cast<std::uintptr_t>(base) % page == 0, "expected page-aligned layer mmap");
            Matrix views[256*3];
            const float *books[5]={};
            for (int e = 0; e < 256; ++e) {
                for (int k = 0; k < 3; ++k) {
                    const auto &p = matrix[e][k];
                    check(p.width == (k == 2 ? 512 : 2048) && p.rows == (k == 2 ? 2048 : 512),
                          "wrong split matrix geometry");
                    const auto packed = offset(base, size, p.packed, bytes(p.bits, p.rows, p.width));
                    const auto signs = offset(base, size, p.signs, p.width);
                    const auto book = offset(base, size, p.book, 4*expert_detail::levels(p.bits));
                    if (!books[p.bits]) books[p.bits] = p.book;
                    if (p.book!=books[p.bits])
                        check(!std::memcmp(p.book, books[p.bits], 4*expert_detail::levels(p.bits)),
                              "non-shared codebook");
                    views[3*e+k] = {packed, packed + 16384u, signs, book, std::uint32_t(p.bits)};
                }
            }
            auto device = context().device;
            const std::size_t rounded = (size + page - 1) / page * page;
            file = [device newBufferWithBytesNoCopy:const_cast<std::uint8_t *>(base)
                          length:rounded options:MTLResourceStorageModeShared deallocator:nil];
            descriptors = [device newBufferWithBytes:views length:sizeof(views)
                               options:MTLResourceStorageModeShared];
            lut = [device newBufferWithLength:4736*16 options:MTLResourceStorageModeShared];
            check(lut != nil, "LUT allocation failed");
            auto *data = static_cast<float *>(lut.contents);
            for (int b=1; b<=4; ++b) {
                if (!books[b]) continue;
                int total = b==3 ? 4096 : 256;
                int per = b==4 ? 2 : 4;
                int nbits = b==1 ? 2 : b;
                int start = b==4 ? 4608*4 : (b-1)*256*4;
                for (int i=0; i<total; ++i) {
                    for (int j=0; j<per; ++j) {
                        int symbol = (i >> (nbits*j)) & ((1<<nbits)-1);
                        data[start + per*i + j] = symbol == 3 && b==1 ? 0.f : books[b][symbol];
                    }
                }
            }
            check(file && descriptors, "failed to bind mapped split layer");
        }
    }

    void projections(Context &c, id<MTLComputeCommandEncoder> encoder, int count) {
        [encoder setBuffer:file offset:0 atIndex:0];
        [encoder setBuffer:descriptors offset:0 atIndex:1];
        [encoder setBuffer:c.trits offset:0 atIndex:6];
        [encoder setBuffer:lut offset:0 atIndex:7];
        constexpr int threads[] = {512, 1024*32, 128, 2048*32};
        for (int i = 0; i < 4; ++i) {
            [encoder setComputePipelineState:c.pipeline[i]];
            [encoder dispatchThreadgroups:MTLSizeMake(count*8*threads[i]/128, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (i != 3) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }

    void dispatch(Context &c, int count) {
        id<MTLCommandBuffer> commands = [c.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        check(encoder != nil, "compute encoder creation failed");
        [encoder setBuffer:c.input offset:0 atIndex:2];
        [encoder setBuffer:c.rotated offset:0 atIndex:3];
        [encoder setBuffer:c.middle offset:0 atIndex:4];
        [encoder setBuffer:c.out offset:0 atIndex:5];
        projections(c, encoder, count);
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        check(commands.status == MTLCommandBufferStatusCompleted, "expert execution failed", commands.error);
    }
};

MetalExperts::MetalExperts(const std::uint8_t *base, std::size_t size, const Projection (*matrix)[3])
    : impl_(std::make_unique<Impl>(base, size, matrix)) {}
MetalExperts::~MetalExperts() = default;

void MetalExperts::bind_graph(const float (*coeff)[9], const float (*basis)[2048]) {
    constexpr std::size_t a = 256*9*sizeof(float), b = 9*2048*sizeof(float);
    auto *device = context().device;
    impl_->correction = [device newBufferWithLength:a+b options:MTLResourceStorageModeShared];
    check(impl_->correction != nil, "rank-nine allocation failed");
    auto *ptr = static_cast<char *>(impl_->correction.contents);
    std::memcpy(ptr, coeff, a);
    std::memcpy(ptr+a, basis, b);
}

void MetalExperts::encode(void *raw, void *const *buffers, const std::size_t *offsets,
                          const std::size_t *strides, int tokens) {
    auto &c = context();
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)raw;
    id<MTLBuffer> x = (__bridge id<MTLBuffer>)buffers[0];
    id<MTLBuffer> ids = (__bridge id<MTLBuffer>)buffers[1];
    id<MTLBuffer> scores = (__bridge id<MTLBuffer>)buffers[2];
    id<MTLBuffer> dst = (__bridge id<MTLBuffer>)buffers[3];
    check(enc && x && ids && scores && dst && impl_->correction && tokens > 0 &&
          tokens <= 65536 && dst.length >= offsets[3] &&
          dst.length-offsets[3] >= std::size_t(graph_rows(tokens))*8192, "invalid graph workspace");
    const std::size_t widths[] = {2048, 8, 8};
    const std::size_t lengths[] = {x.length, ids.length, scores.length};
    std::uint32_t layout[3];
    for (int i=0; i<3; ++i) {
        check(strides[i]%4 == 0 && strides[i] >= widths[i]*4 && strides[i] <= (1u<<24) &&
              lengths[i] >= offsets[i] && lengths[i]-offsets[i] >=
              (tokens-1)*strides[i]+widths[i]*4, "invalid graph input stride");
        layout[i] = std::uint32_t(strides[i]/4);
    }
    // All six dispatches are recorded into ggml's existing encoder. The
    // scheduler tracks dependencies for the complete result including scratch.
    for (int start=0; start<tokens; start+=batch) {
        const int n = std::min(batch, tokens-start);
        const std::size_t scratch = offsets[3] + tokens*8192;
        const std::size_t rotated = scratch + n*sizeof(Input);
        const std::size_t middle = rotated + n*8*2048*4;
        const std::size_t values = middle + n*8*1024*4;
        if (start) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:c.pipeline[4]];
        [enc setBuffer:x offset:offsets[0]+start*strides[0] atIndex:0];
        [enc setBuffer:ids offset:offsets[1]+start*strides[1] atIndex:1];
        [enc setBuffer:dst offset:scratch atIndex:2];
        [enc setBytes:layout length:sizeof(layout) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n*16,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setBuffer:dst offset:rotated atIndex:3];
        [enc setBuffer:dst offset:middle atIndex:4];
        [enc setBuffer:dst offset:values atIndex:5];
        impl_->projections(c, enc, n);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:c.pipeline[5]];
        [enc setBuffer:dst offset:values atIndex:0];
        [enc setBuffer:ids offset:offsets[1]+start*strides[1] atIndex:1];
        [enc setBuffer:scores offset:offsets[2]+start*strides[2] atIndex:2];
        [enc setBuffer:impl_->correction offset:0 atIndex:3];
        [enc setBuffer:dst offset:offsets[3]+start*8192 atIndex:4];
        [enc setBytes:layout length:sizeof(layout) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n*16,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
}

void MetalExperts::run(const float *hidden, std::size_t hs, const std::int32_t *ids,
                       std::size_t is, float *output, std::size_t os, int tokens) {
    check(hidden && ids && output && tokens > 0 && hs >= 2048*4 && is >= 8*4 && os >= 2048*4,
          "invalid routed input or stride");
    auto &c = context();
    std::lock_guard<std::mutex> guard(c.mutex);
    for (int start = 0; start < tokens; start += batch) {
        @autoreleasepool {
            const int n = std::min(batch, tokens-start);
            auto *in = static_cast<Input *>(c.input.contents);
            for (int i = 0; i < n; ++i) {
                std::memcpy(in[i].x, reinterpret_cast<const char *>(hidden)+(start+i)*hs, 2048*4);
                std::memcpy(in[i].ids, reinterpret_cast<const char *>(ids)+(start+i)*is, 8*4);
                for (int id : in[i].ids) check(id >= 0 && id < 256, "invalid routed expert id");
            }
            impl_->dispatch(c, n);
            const auto *src = static_cast<const float *>(c.out.contents);
            auto *dst = reinterpret_cast<char *>(output) + start*8*os;
            if (os == 2048 * 4) {
                std::memcpy(dst, src, n*8*os);
            } else {
                for (int j = 0; j < n*8; ++j) std::memcpy(dst + j*os, src + j*2048, 2048*4);
            }
        }
    }
}

}  // namespace rq4
