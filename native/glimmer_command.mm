// One serial command buffer for the Glimmer transformer and vocabulary head.
// The caller retains PyTorch MPS storage. Each input can be a 256-byte
// aligned suballocation. The vocabulary output also has a per-tile offset.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstring>

struct Program {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> kernels[7];
};
struct Dispatch {
    uint32_t op, threads, group, count;
    void *buffers[13];
    uint32_t offset;
    int32_t local;
    uint32_t offsets[13];
};

// gc_forward waits for completion. Both source buffers are still owned
// by the Python step, and the caller copies before its next submission.
extern "C" int gc_read_hidden(Program *p, void *mid, void *last,
                               uint32_t rows, void *dst, size_t bytes) {
    @autoreleasepool {
        constexpr size_t stride = 6656 * sizeof(float);
        const unsigned layers = unsigned(mid != nullptr) + unsigned(last != nullptr);
        if (!p || !dst || !rows || rows > 8 || !layers ||
            bytes != stride * rows * layers) return -1;
        void *sources[] = {mid, last};
        size_t offset = 0;
        for (auto source : sources) {
            if (!source) continue;
            id<MTLBuffer> buf = (__bridge id<MTLBuffer>)source;
            if (buf.device != p->device || buf.storageMode != MTLStorageModeShared ||
                buf.length < stride * rows || !buf.contents) return -2;
            auto *data = static_cast<const char *>(buf.contents);
            for (uint32_t i = 0; i < rows; ++i)
                std::memcpy(static_cast<char *>(dst) + stride * (i * layers + offset),
                            data + stride * i, stride);
            ++offset;
        }
        return 0;
    }
}

extern "C" void *gc_init(const char *shader) {
    @autoreleasepool {
        auto *p=new Program{};
        p->device=MTLCreateSystemDefaultDevice();
        p->queue=[p->device newCommandQueue];
        if (!p->device.hasUnifiedMemory || !p->queue) { delete p; return nullptr; }
        NSError *error=nil;
        id<MTLLibrary> lib=[p->device newLibraryWithSource:[NSString stringWithUTF8String:shader]
                                                 options:nil error:&error];
        if (!lib) { NSLog(@"%@",error); delete p; return nullptr; }
        NSArray<NSString *> *ops=@[@"gl_qkvg",@"gl_kv",@"gl_attention",@"gc_dot",
                                  @"gl_residual",@"gl_pair",@"gl_swiglu"];
        for (int i=0;i<7;i++) {
            auto f=[lib newFunctionWithName:ops[i]];
            if (!f) { delete p; return nullptr; }
            p->kernels[i]=[p->device newComputePipelineStateWithFunction:f error:&error];
            if (!p->kernels[i] || p->kernels[i].threadExecutionWidth!=32) {
                NSLog(@"%@",error); delete p; return nullptr;
            }
        }
        return p;
    }
}

extern "C" void gc_free(Program *p) { delete p; }

extern "C" int gc_forward(Program *p,const Dispatch *ops,uint32_t n,uint32_t pos) {
    if (!p || !ops || !n || pos>=2048) return -1;
    @autoreleasepool {
        auto commands=[p->queue commandBuffer];
        auto encoder=[commands computeCommandEncoder];
        if (!encoder) return -2;
        constexpr uint32_t counts[]={13,5,6,4,5,7,3};
        for(uint32_t i=0;i<n;i++) {
            const auto &d=ops[i];
            if (d.op>=7 || d.count!=counts[d.op] || !d.group || d.group>256 ||
                !d.threads || d.threads%d.group) { [encoder endEncoding]; return -3; }
            [encoder setComputePipelineState:p->kernels[d.op]];
            for(uint32_t j=0;j<d.count;j++){
                id<MTLBuffer> buffer=(__bridge id<MTLBuffer>)d.buffers[j];
                NSUInteger offset=NSUInteger(d.offsets[j]) + (j+1==d.count ? d.offset : 0);
                if (!buffer || offset>=buffer.length || buffer.device!=p->device) {
                    [encoder endEncoding]; return -4;
                }
                [encoder setBuffer:buffer offset:offset atIndex:j];
            }
            if(d.op==1 || d.op==2) {
                // Negative means an entire batch of global heads uses phase 0.
                uint32_t angle=d.local<0 ? UINT32_MAX : (d.local ? pos : 0);
                [encoder setBytes:&pos length:4 atIndex:d.count];
                [encoder setBytes:&angle length:4 atIndex:d.count+1];
            }
            [encoder dispatchThreads:MTLSizeMake(d.threads,1,1)
                    threadsPerThreadgroup:MTLSizeMake(d.group,1,1)];
        }
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if(commands.status!=MTLCommandBufferStatusCompleted) {
            NSLog(@"%@",commands.error); return -5;
        }
        return 0;
    }
}
