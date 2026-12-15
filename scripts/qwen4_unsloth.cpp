// Raw token-in, logits-out bridge for the pinned split Qwen4 GGUF controls.
// No text conversion, sampling, special-token insertion, or cross-document cache.
#include "llama.h"
#include "ggml-backend.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr int docs = 8, width = 128, vocab_size = 248320;
using ids_row = std::array<int64_t, width>;

void require(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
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

void score(llama_model *model, const ids_row &ids, int threads, bool gpu) {
    // Construct independent contexts to reset recurrent, PLE and attention state.
    auto params = llama_context_default_params();
    params.n_ctx = 512;
    params.n_batch = params.n_ubatch = width;
    params.n_seq_max = 1;
    params.n_threads = params.n_threads_batch = threads;
    params.offload_kqv = params.op_offload = gpu;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model, params), llama_free);
    require(ctx != nullptr, "failed to construct llama context");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    require(batch != nullptr, "failed to allocate input batch");
    for (llama_pos i = 0; i < width; ++i) {
        require(ids[i] >= 0 && ids[i] < vocab_size, "invalid token ID");
        require(llama_batch_ext_add_token(batch.get(), 0, llama_token(ids[i])) == i,
                "unexpected token index");
        require(llama_batch_ext_set_pos(batch.get(), i, &i), "invalid token position");
        require(llama_batch_ext_set_output_logits(batch.get(), i, true), "invalid logits request");
    }
    require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
            "llama_process failed");
    for (int i = 0; i < width - 1; ++i) {
        const float *logits = llama_get_logits_ith(ctx.get(), i);
        require(logits && std::fwrite(logits, sizeof(float), vocab_size, stdout) == vocab_size,
                "missing or truncated logits");
    }
    require(std::fflush(stdout) == 0, "could not flush logits");
}
} // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 6, "usage: score first.gguf ids.i64 tokens.bin gpu_layers threads");
        std::array<ids_row, docs> ids{};
        std::ifstream in(argv[2], std::ios::binary);
        in.read(reinterpret_cast<char *>(ids.data()), sizeof(ids));
        require(in && in.peek() == EOF, "expected eight 128-token i64 rows");
        const int layers = std::stoi(argv[4]), threads = std::stoi(argv[5]);
        require(threads > 0 && layers >= 0, "invalid CPU threads or GPU layers");
        ggml_backend_load_all();
        llama_backend_init();
        auto params = llama_model_default_params();
        params.n_gpu_layers = layers;
        params.load_mtp = false;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], params), llama_model_free);
        require(model != nullptr, "could not load split GGUF");
        char arch[128] = {};
        require(llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch)) > 0 &&
                std::strcmp(arch, "qwen4exp") == 0, "expected Qwen4 model");
        check_token_map(llama_model_get_vocab(model.get()), argv[3]);
        std::fprintf(stderr, "llama.cpp version: %s\n", llama_version());
        std::fprintf(stderr, "Qwen4 map verified, model bytes %llu, %s\n",
                     (unsigned long long) llama_model_size(model.get()), llama_print_system_info());
        for (const auto &row : ids) score(model.get(), row, threads, layers != 0);
        model.reset();
        llama_backend_free();
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
