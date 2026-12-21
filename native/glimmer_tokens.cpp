// Tokenize independent UTF-8 passages using only the pinned Glimmer vocabulary.
#include <llama.h>
#include <cstdint>
#include <cstdio>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    auto params = llama_model_default_params();
    params.vocab_only = true;
    auto model = llama_model_load_from_file(argv[1], params);
    if (!model) return 2;
    auto vocab = llama_model_get_vocab(model);
    uint32_t n;
    while (std::fread(&n, 4, 1, stdin) == 1) {
        if (n == 0 || n > 1 << 20) return 3;
        std::vector<char> text(n);
        if (std::fread(text.data(), 1, n, stdin) != n) return 4;
        std::vector<llama_token> ids(n + 16);
        int m = llama_tokenize(vocab, text.data(), n, ids.data(), ids.size(), true, false);
        if (m <= 0 || std::fwrite(&m, 4, 1, stdout) != 1 ||
            std::fwrite(ids.data(), sizeof(llama_token), m, stdout) != size_t(m)) return 5;
    }
    llama_model_free(model);
    return 0;
}
