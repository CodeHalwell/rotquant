// Raw token-in, logits-out bridge for the pinned custom llama.cpp Qwen4 runtime.
// No text conversion, sampling, special-token insertion, or cross-document cache.
#include "llama.h"
#include "ggml-backend.h"

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr int width = 128, vocab_size = 248320;
using ids_row = std::array<int64_t, width>;

void require(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}

int integer(const char *s) {
    int value = -1;
    const char *end = s + std::strlen(s);
    auto result = std::from_chars(s, end, value);
    require(result.ec == std::errc{} && result.ptr == end && value >= 0, "invalid numeric argument");
    return value;
}

void check_token_map(const llama_vocab *vocab, const char *path) {
    require(llama_vocab_n_tokens(vocab) == vocab_size, "unexpected vocabulary size");
    std::ifstream expected(path, std::ios::binary);
    for (int i = 0; i < vocab_size; ++i) {
        uint64_t n = 0;
        expected.read(reinterpret_cast<char *>(&n), sizeof(n));
        require(expected && n <= 65536, "invalid token map");
        std::string text(n, '\0');
        expected.read(text.data(), n);
        const char *token = llama_vocab_get_text(vocab, i);
        require(expected && token && text == token, "GGUF token ID map differs");
    }
    require(expected.peek() == EOF, "unexpected extra token");
}

void decode(llama_context *ctx, const ids_row &ids, int start, int count, bool last_only) {
    // This pin predates llama_batch_ext. For raw token batches llama.cpp
    // broadcasts the per-token positions across all M-RoPE sections.
    auto batch = llama_batch_init(count, 0, 1);
    batch.n_tokens = count;
    for (int i = 0; i < count; ++i) {
        batch.token[i] = llama_token(ids[start + i]);
        batch.pos[i] = start + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = !last_only || i == count - 1;
    }
    const auto status = llama_decode(ctx, batch);
    llama_batch_free(batch);
    require(status == 0, "llama_decode failed");
}

void write_logits(llama_context *ctx, int index) {
    const float *logits = llama_get_logits_ith(ctx, index);
    require(logits && std::fwrite(logits, sizeof(float), vocab_size, stdout) == vocab_size,
            "missing or truncated logits");
}

void score(llama_model *model, const ids_row &ids, int threads, bool gpu, bool cached) {
    // Construct independent contexts to reset recurrent, PLE and attention state.
    auto params = llama_context_default_params();
    params.n_ctx = cached ? 2048 : 512;
    params.n_batch = params.n_ubatch = width;
    params.n_seq_max = 1;
    params.n_threads = threads;
    params.n_threads_batch = cached ? 8 : threads;
    params.offload_kqv = params.op_offload = gpu;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model, params), llama_free);
    require(ctx != nullptr, "failed to construct llama context");
    for (auto id : ids) require(id >= 0 && id < vocab_size, "invalid token ID");
    if (cached) {
        // Output rows 63..126 of the full score, predicting tokens 64..127.
        constexpr int prefix = 64;
        decode(ctx.get(), ids, 0, prefix, true);
        write_logits(ctx.get(), prefix - 1);
        for (int i = prefix; i < width - 1; ++i) {
            decode(ctx.get(), ids, i, 1, true);
            write_logits(ctx.get(), 0);
        }
    } else {
        decode(ctx.get(), ids, 0, width, false);
        for (int i = 0; i < width - 1; ++i) write_logits(ctx.get(), i);
    }
    require(std::fflush(stdout) == 0, "could not flush logits");
}
} // namespace

int main(int argc, char **argv) {
    try {
        const bool cached = argc == 8 && std::strcmp(argv[7], "--cached") == 0;
        require(argc == 7 || cached,
                "usage: score body.gguf ids.i64 tokens.bin gpu_layers threads document_count [--cached]");
        const int layers = integer(argv[4]), threads = integer(argv[5]), docs = integer(argv[6]);
        require(threads > 0 && docs > 0, "expected positive CPU thread and document counts");
        static_assert(sizeof(ids_row) == 1024 && sizeof(float) == 4);
        std::ifstream in(argv[2], std::ios::binary | std::ios::ate);
        require(in && in.tellg() == std::streamoff(docs) * std::streamoff(sizeof(ids_row)),
                "document count differs from 128-token i64 rows");
        in.seekg(0);
        ggml_backend_load_all();
        llama_backend_init();
        auto params = llama_model_default_params();
        if (layers) require(llama_supports_gpu_offload(), "GPU offload requested but unavailable");
        params.n_gpu_layers = layers;
        params.load_mtp = false;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], params), llama_model_free);
        require(model != nullptr, "could not load Qwen4 GGUF");
        char arch[128] = {};
        require(llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch)) > 0 &&
                std::strcmp(arch, "qwen4exp") == 0, "expected Qwen4 model");
        check_token_map(llama_model_get_vocab(model.get()), argv[3]);
        std::fprintf(stderr, "llama.cpp version: %s\n", llama_version());
        std::fprintf(stderr, "Qwen4 map verified, model bytes %llu, %s\n",
                     (unsigned long long) llama_model_size(model.get()), llama_print_system_info());
        for (int i = 0; i < docs; ++i) {
            ids_row row{};
            in.read(reinterpret_cast<char *>(row.data()), sizeof(row));
            require(bool(in), "truncated token IDs");
            score(model.get(), row, threads, layers != 0, cached);
        }
        require(in.peek() == EOF, "unexpected extra token IDs");
        model.reset();
        llama_backend_free();
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
