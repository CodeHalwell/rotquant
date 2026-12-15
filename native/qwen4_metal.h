#pragma once

#include "qwen4_experts.h"
#include <memory>

namespace rq4 {

// One verified split expert layer. The caller keeps the page-aligned mmap
// live until destruction. Sign and book views must have passed rq4::validate.
class MetalExperts {
public:
    MetalExperts(const std::uint8_t *base, std::size_t length, const Projection (*matrix)[3]);
    ~MetalExperts();
    MetalExperts(const MetalExperts &) = delete;
    MetalExperts &operator=(const MetalExperts &) = delete;

    // Synchronous CPU graph callback. Strides are bytes, with one hidden
    // vector and eight indices per token, eight FP32 output vectors per token.
    void run(const float *hidden, std::size_t hidden_stride, const std::int32_t *ids,
             std::size_t id_stride, float *output, std::size_t output_stride, int tokens);

    // Direct ggml graph operation. A view exposes only the first 'tokens'
    // rows. The tail is workspace private to this operation's graph allocation.
    static constexpr int graph_batch = 128;
    static constexpr int graph_rows(int tokens) {
        return tokens + 22 * (tokens < graph_batch ? tokens : graph_batch);
    }
    void bind_graph(const float (*coeff)[9], const float (*basis)[2048]);
    // Metal buffers are hidden behind opaque pointers so this header is also
    // usable by the C++ graph builder. All offsets and strides here are bytes.
    void encode(void *encoder, void *const *buffers, const std::size_t *offsets,
                const std::size_t *strides, int tokens);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rq4
