// CPU encoder for circular 1-bit trellis-coded 128-dimensional rows.
// The standalone scalar lookup in qwen4_trellis.h is sufficient at inference.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace {
constexpr int width = 128;
constexpr int warm = 16;

template<int S> struct Encoder {
    alignas(64) float costs[2][S];
    alignas(64) std::uint32_t high[width][S];
    const float *book;

    explicit Encoder(const float *book) : book(book) {}

    // State j has predecessors j/2 and j/2+S/2. For each survivor, record
    // which predecessor won. Duplicating lanes removes indirect gathers.
    template<bool record>
    inline void step(float x, int i) {
        const float *src = costs[i & 1];
        float *dst = costs[(i + 1) & 1];
        auto *track = high[i];
#if defined(__aarch64__) && defined(__ARM_NEON)
        const auto v = vdupq_n_f32(x);
        for (int j = 0; j < S; j += 8) {
            auto l = vld1q_f32(src + j/2);
            auto h = vld1q_f32(src + j/2 + S/2);
            auto d0 = vsubq_f32(v, vld1q_f32(book + j));
            auto d1 = vsubq_f32(v, vld1q_f32(book + j + S));
            auto d2 = vsubq_f32(v, vld1q_f32(book + j + 4));
            auto d3 = vsubq_f32(v, vld1q_f32(book + j + S + 4));
            auto a = vfmaq_f32(vzip1q_f32(l, l), d0, d0);
            auto b = vfmaq_f32(vzip1q_f32(h, h), d1, d1);
            auto c = vfmaq_f32(vzip2q_f32(l, l), d2, d2);
            auto d = vfmaq_f32(vzip2q_f32(h, h), d3, d3);
            vst1q_f32(dst + j, vminq_f32(a, b));
            vst1q_f32(dst + j + 4, vminq_f32(c, d));
            if constexpr (record) {
                vst1q_u32(track + j, vcgtq_f32(a, b));
                vst1q_u32(track + j + 4, vcgtq_f32(c, d));
            }
        }
#else
        for (int j = 0; j < S; ++j) {
            float lo = x - book[j], hi = x - book[j + S];
            float a = std::fma(lo, lo, src[j/2]);
            float b = std::fma(hi, hi, src[j/2 + S/2]);
            dst[j] = std::min(a, b);
            if constexpr (record) track[j] = a > b ? S : 0;
        }
#endif
    }

    int back(int state, float *v, std::uint8_t *row) const {
        std::memset(row, 0, 16);
        for (int i = width - 1; i >= 0; --i) {
            int idx = state | (high[i][state] & S);
            v[i] = book[idx];
            row[i >> 3] |= (state & 1) << (i & 7);
            state = idx >> 1;
        }
        return state;
    }

    void solve(const float *x, std::uint8_t *row) {
        float y[width], v[width], xx = 0;
        for (int i = 0; i < width; ++i) xx = std::fma(x[i], x[i], xx);
        float init = std::max(1e-8f, 0.848f * std::sqrt(xx / width));
        for (int i = 0; i < width; ++i) y[i] = x[i] / init;
        // Initialize from the tail to encourage a circular path. If a
        // re-trace ending at first does not close it, constrain both ends.
        std::fill_n(costs[0], S, 0.f);
        for (int i = width - warm; i < width; ++i) step<false>(y[i], i);
        for (int i = 0; i < width; ++i) step<true>(y[i], i);
        int last = int(std::min_element(costs[0], costs[0] + S) - costs[0]);
        int first = back(last, v, row);
        if (first != last && back(first, v, row) != first) {
            std::fill_n(costs[0], S, 1e30f);
            costs[0][first] = 0;
            for (int i = 0; i < width; ++i) step<true>(y[i], i);
            back(first, v, row);
        }
        float vv = 0, xv = 0;
        for (int i = 0; i < width; ++i) {
            vv = std::fma(v[i], v[i], vv);
            xv = std::fma(x[i], v[i], xv);
        }
        float scale = vv > 0 ? xv / vv : 0;
        row[16] = std::uint8_t(std::clamp(std::nearbyint(scale * 400.f), 0.f, 255.f));
    }
};

template<int S>
void run(const float *x, const float *book, int n, int threads, std::uint8_t *packed) {
    std::atomic<int> at{0};
    auto worker = [&]() {
        auto enc = std::make_unique<Encoder<S>>(book);
        for (;;) {
            int start = at.fetch_add(16);
            if (start >= n) break;
            for (int j = start; j < std::min(n, start + 16); ++j)
                enc->solve(x + std::size_t(j)*width, packed + std::size_t(j)*17);
        }
    };
    if (threads == 1) return worker();
    std::vector<std::thread> pool;
    try {
        for (int i = 0; i < threads; ++i) pool.emplace_back(worker);
    } catch (...) {
        for (auto &t : pool) t.join();
        throw;
    }
    for (auto &t : pool) t.join();
}
} // namespace

extern "C" int rq4_trellis_encode(const float *x, const float *book, int n,
                                   int k, int threads, std::uint8_t *packed) {
    if (n < 0 || n > 1000000000 || threads <= 0 || threads > 64) return -1;
    try {
#define RUN(K) case K: run<1 << K>(x, book, n, threads, packed); return 0
        switch (k) {
            RUN(4); RUN(5); RUN(6); RUN(7); RUN(8); RUN(9);
            RUN(10); RUN(11); RUN(12); RUN(13); RUN(14);
            default: return -1;
        }
#undef RUN
    } catch (...) {
        return -2;
    }
}
