// Integration for the pinned llama.cpp Qwen4Exp graph. The launcher verifies
// every file against the sealed manifest. No checkpoint paths from the GGUF
// are opened. Only local, read-only sidecars from the launcher are used.
#pragma once

#include "ggml.h"
#include "qwen4_body.h"
#include "qwen4_experts.h"
#ifdef RQ4_METAL_EXPERTS
#include "qwen4_metal.h"
#include "ggml-metal.h"
#endif
#include "../../vendor/nlohmann/json.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdio>
#include <fcntl.h>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rq4 {
using json = nlohmann::json;

inline void require(bool valid, const char * message) {
    if (!valid) throw std::runtime_error(message);
}

inline std::string setting(const char * name) {
    auto v = std::getenv(name);
    require(v != nullptr && *v, "Run a split RotQuant GGUF via scripts.qwen4_serve");
    return v;
}

struct Mapping {
    size_t size;
    const uint8_t * data;

    explicit Mapping(const std::string & path) {
        int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW);
        require(fd >= 0, "Cannot open RotQuant sidecar");
        struct stat info{};
        if (fstat(fd, &info) || !S_ISREG(info.st_mode) || info.st_size < 16 || info.st_size > (1LL << 30)) {
            close(fd);
            throw std::runtime_error("Invalid RotQuant sidecar file");
        }
        size = size_t(info.st_size);
        auto p = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        require(p != MAP_FAILED, "Failed to map RotQuant sidecar");
        data = static_cast<const uint8_t *>(p);
    }
    ~Mapping() { munmap(const_cast<uint8_t *>(data), size); }
    Mapping(const Mapping &) = delete;
    Mapping & operator=(const Mapping &) = delete;
};

struct Archive {
    Mapping file;
    json header;
    uint64_t base;
    explicit Archive(const std::string & path) : file(path) {
        std::memcpy(&base, file.data, 8);
        require(base <= file.size - 8 && base <= (1u << 20), "Invalid safetensors header");
        base += 8;
        header = json::parse(file.data + 8, file.data + base);
    }

    Bytes tensor(const char * key, const char * dtype, std::vector<size_t> shape, size_t bytes,
                 size_t alignment = 4) const {
        const auto & item = header.at(key);
        const auto & offsets = item.at("data_offsets");
        size_t a = offsets.at(0), b = offsets.at(1);
        require(a <= b && b <= file.size - base && b - a == bytes && item.at("dtype") == dtype &&
                item.at("shape") == shape && (base + a) % alignment == 0, "Invalid RotQuant tensor");
        return {file.data + base + a, bytes};
    }

    void check_ple_payload(std::initializer_list<const char *> keys) const {
        require(header.is_object() && header.size() == keys.size() + header.count("__metadata__"),
                "Unexpected PLE tensors");
        std::vector<std::pair<size_t, size_t>> spans;
        for (const char * key : keys) {
            const auto & item = header.at(key);
            const auto & offsets = item.at("data_offsets");
            require(offsets.is_array() && offsets.size() == 2 && offsets[0].is_number_unsigned() &&
                    offsets[1].is_number_unsigned(), "Invalid PLE offsets");
            for (const auto & d : item.at("shape"))
                require(d.is_number_unsigned(), "Invalid PLE dimension");
            spans.emplace_back(offsets[0].get<size_t>(), offsets[1].get<size_t>());
        }
        std::sort(spans.begin(), spans.end());
        size_t pos = 0;
        for (const auto & span : spans) {
            // A mixed shard may have no hot or no cold rows. tensor() also
            // checks each byte length against the shape declared by the layout.
            require(span.first == pos && span.second >= pos && span.second <= file.size - base,
                    "Invalid PLE tensor span");
            pos = span.second;
        }
        require(pos == file.size - base, "Trailing PLE bytes");
    }
};

struct Bank {
    Projection matrix[256][3];
    float coefficients[256][9];
    float basis[9][2048];
#ifdef RQ4_METAL_EXPERTS
    std::unique_ptr<MetalExperts> metal;
    bool direct = false;
#endif

    void bind(const Archive & layer, const ggml_fp16_t * coeff, const ggml_fp16_t * directions, float strength) {
        auto bits = static_cast<const int64_t *>(layer.tensor("bits", "I64", {256,3}, 256*3*8).data);
        auto signs = static_cast<const int8_t *>(layer.tensor("signs", "I8", {256,2048}, 256*2048).data);
        auto down = static_cast<const int8_t *>(layer.tensor("down_signs", "I8", {256,512}, 256*512).data);
        const float * books[5] = {};
        size_t levels[5] = {0,3,4,8,16};
        for (int i=1; i<=4; i++) {
            auto name = "book" + std::to_string(i);
            books[i] = static_cast<const float *>(layer.tensor(name.c_str(),"F32",{levels[i]},4*levels[i]).data);
        }
        size_t count = layer.header.at("codes").at("shape").at(0);
        auto packed = static_cast<const uint8_t *>(layer.tensor("codes","U8",{count},count).data);
        size_t offset = 0;
        for (int i=0; i<256; i++) {
            for (int j=0; j<3; j++) {
                auto b = bits[3*i+j];
                require(b >= 1 && b <= 4, "Invalid RotQuant expert precision");
                int rows = j==2 ? 2048 : 512, width = j==2 ? 512 : 2048;
                size_t length = bytes(int(b), rows, width);
                require(length <= count-offset, "Invalid RotQuant expert span");
                auto & p = matrix[i][j];
                p = {packed+offset, (j==2 ? down : signs)+i*width, books[b], int(b), rows, width};
                validate(p, length, width, levels[b]);
                offset += length;
            }
            for (int r=0; r<9; r++) coefficients[i][r] = ggml_fp16_to_fp32(coeff[i*9+r]);
        }
        require(offset == count, "Trailing RotQuant expert bytes");
        for (int r=0; r<9; r++) for (int k=0; k<2048; k++)
            basis[r][k] = strength * ggml_fp16_to_fp32(directions[r*2048+k]);
        const bool graph = std::getenv("RQ4_METAL_GRAPH") != nullptr;
        if (std::getenv("RQ4_METAL_EXPERTS") || graph) {
#ifdef RQ4_METAL_EXPERTS
            metal = std::make_unique<MetalExperts>(layer.file.data, layer.file.size, matrix);
            if (graph) {
#ifdef GGML_METAL_RQ4_API
                metal->bind_graph(coefficients, basis);
                direct = true;
#else
                throw std::runtime_error("Rebuild with the RotQuant Metal graph patch");
#endif
            }
#else
            throw std::runtime_error("Rebuild the Qwen4 server with --metal-experts");
#endif
        }
    }
};

struct Bundle {
    std::vector<std::unique_ptr<Archive>> files;
    std::vector<NGram> table;
    std::vector<Dense17> dense17;
    std::vector<DenseMixed> dense_mixed;
    std::vector<Trellis> trellis;
    std::vector<Bank> layers;
    std::vector<uint32_t> hot_ids;
    std::unique_ptr<Mapping> hot;
    static constexpr size_t rows = 1250028;

    explicit Bundle(const std::string & path, bool table_only = false) {
        if (!table_only) load_experts(path);
        load_table(table_only ? path : path+"/ngram");
        const char * extra = std::getenv("RQ4_HOT_FILE");
        if (table_only && extra) {
            hot = std::make_unique<Mapping>(extra);
            uint32_t count;
            std::memcpy(&count, hot->data + 8, sizeof(count));
            require(std::memcmp(hot->data,"RQ4HOT01",8)==0 && count && count<=7000 &&
                    hot->size==12+size_t(count)*260, "Invalid Qwen4 hot row payload");
            hot_ids.resize(count);
            std::memcpy(hot_ids.data(), hot->data + 12, count*4);
            for (uint32_t i=0; i<count; ++i) {
                require(hot_ids[i]<128*rows && (!i || hot_ids[i-1]<hot_ids[i]),
                        "Invalid Qwen4 hot row IDs");
            }
            std::fprintf(stderr, "RotQuant Qwen4: loaded %u BF16 hot rows\n", count);
        }
    }

    void lookup(size_t id, float * dst) const {
        require(id < 128 * rows && dst, "Invalid PLE lookup");
        if (hot) {
            const auto it = std::lower_bound(hot_ids.begin(), hot_ids.end(), id);
            if (it != hot_ids.end() && *it == id) {
                const auto * src = hot->data + 12 + hot_ids.size()*4 + (it-hot_ids.begin())*256;
                for (int i=0; i<128; ++i) {
                    uint16_t value;
                    std::memcpy(&value, src+2*i, sizeof(value));
                    const uint32_t bits = uint32_t(value) << 16;
                    std::memcpy(dst+i, &bits, sizeof(bits));
                }
                return;
            }
        }
        if (!dense17.empty()) dense17[id/rows].row(id%rows, dst);
        else if (!dense_mixed.empty()) dense_mixed[id/rows].row(id%rows, dst);
        else if (!trellis.empty()) trellis[id/rows].row(id%rows, dst);
        else table[id/rows].row(id%rows, dst);
    }

private:
    void load_experts(const std::string & path) {
        json meta;
        std::ifstream(path+"/manifest.json") >> meta;
        auto & route = meta.at("route_residual");
        float strength = route.at("strength");
        require(route.at("rank")==9 && (strength==1.f || strength==.5f), "Unsupported rank-nine correction");
        Archive correction(path+"/route_residual.safetensors");
        auto coeff = static_cast<const ggml_fp16_t *>(correction.tensor("coefficients","F16",{40,256,9},40*256*9*2).data);
        auto basis = static_cast<const ggml_fp16_t *>(correction.tensor("basis","F16",{40,9,2048},40*9*2048*2).data);
        layers.resize(40);
        for (int i=0; i<40; i++) {
            char name[32];
            std::snprintf(name,sizeof(name),"/layer%02d.safetensors",i);
            files.emplace_back(new Archive(path+name));
            layers[i].bind(*files.back(),coeff+i*256*9,basis+i*9*2048,strength);
        }
    }

    void load_table(const std::string & path) {
        json index;
        std::ifstream(path+"/manifest.json") >> index;
        const auto & config = index.at("config");
        const auto & layout = config.at("layout");
        const auto format = layout.value("format", "");
        const bool dense = format == "rotquant-qwen4-dense17-v1";
        const bool mixed = format == "rotquant-qwen4-dense-mixed-v1";
        const bool circular = format == "rotquant-qwen4-trellis-v1";
        unsigned state_bits = 0;
        if (circular) {
            const auto & bits = layout.at("state_bits");
            const auto & stride = layout.at("row_bytes");
            require(layout.size() == 5 && bits.is_number_unsigned() &&
                    (bits == 8 || bits == 10 || bits == 12) &&
                    stride.is_number_unsigned() && stride == Trellis::stride, "Invalid trellis PLE layout");
            state_bits = bits;
            require(setting("RQ4_DENSE17") == "trellis" + std::to_string(state_bits) &&
                    !std::getenv("RQ4_HOT_FILE") && !std::getenv("RQ4_SPARSE_PLE"),
                    "Invalid trellis PLE runtime settings");
        }
        unsigned mixed_bits = 0;
        if (mixed) {
            const auto & bits = layout.at("cold_bits");
            require(bits.is_number_unsigned() && bits >= 4 && bits <= 7,
                    "Invalid mixed PLE cold precision");
            mixed_bits = bits;
        }
        size_t row_bytes = Dense17::stride;
        if (dense && layout.count("row_bytes")) {
            const auto & bytes = layout.at("row_bytes");
            require(bytes.is_number_unsigned() && (bytes == 16 || bytes == 17),
                    "Invalid dense17 PLE row width");
            row_bytes = bytes;
        }
        const bool v2 = format == "rotquant-qwen4-sparse-ple-v2";
        const bool sparse = v2 || format == "rotquant-qwen4-sparse-ple-v1";
        bool projected = false;
        float amplitude = 0.0f;
        if (v2) {
            const auto & cold_bits = layout.at("cold_bits");
            const auto & noise = layout.at("amplitude");
            require(cold_bits.is_number_unsigned() && (cold_bits == 0 || cold_bits == 2) &&
                    noise.is_number_float() && noise >= 0.0 && noise <= 1.0,
                    "Invalid sparse PLE fallback settings");
            projected = cold_bits == 2;
            amplitude = noise.get<float>();
        }
        require(layout.at("rows_per_part") == rows && layout.at("width")==128 &&
                index.at("parts").size()==128, "Unsupported RotQuant PLE geometry");
        require((dense || mixed || circular) ? !layout.count("bits") :
                (layout.at("bits").is_array() && layout.at("bits").size()==128),
                "Unsupported RotQuant PLE bit layout");
        if (sparse || dense || mixed || circular) {
            require(layout.at("rows_per_part").is_number_unsigned() && layout.at("width").is_number_unsigned(),
                    "Invalid PLE geometry");
        }
        for (int i=0; i<128; i++) {
            const auto & part = index.at("parts").at(i);
            std::string digest = part.at("sha256");
            require(part.at("part")==i && digest.size()==64 &&
                    digest.find_first_not_of("0123456789abcdef")==std::string::npos, "Invalid PLE shard");
            char name[32];
            std::snprintf(name,sizeof(name),"/%03d-",i);
            files.emplace_back(new Archive(path+name+digest+".safetensors"));
            auto & file = *files.back();
            if (circular) {
                const auto & size = part.at("bytes");
                require(part.size() == 3 && part.at("part").is_number_unsigned() &&
                        size.is_number_unsigned() && size == file.file.size, "Invalid trellis PLE part");
                file.check_ple_payload({"rows", "bias", "book"});
                const auto levels = Trellis::levels(state_bits);
                trellis.emplace_back(rows, state_bits,
                    file.tensor("rows","U8",{rows,Trellis::stride},rows*Trellis::stride,1),
                    file.tensor("bias","F32",{128},128*4),
                    file.tensor("book","F32",{levels},levels*4));
                continue;
            }
            if (mixed) {
                const auto & kept = part.at("kept");
                require(part.at("part").is_number_unsigned() && kept.is_number_unsigned() &&
                        kept <= rows, "Invalid mixed PLE hot row count");
                file.check_ple_payload({"mask", "hot", "cold", "lut", "book", "scales", "bias"});
                constexpr size_t mask_bytes = ((rows + 63) / 64) * 8;
                constexpr size_t hs = DenseMixed::hot_stride;
                const size_t cs = DenseMixed::cold_stride(mixed_bits);
                const size_t levels = 1u << mixed_bits;
                const size_t n = kept;
                dense_mixed.emplace_back(rows,n,mixed_bits,
                    file.tensor("mask","U8",{mask_bytes},mask_bytes,1),
                    file.tensor("hot","U8",{n,hs},n*hs,1),
                    file.tensor("cold","U8",{rows-n,cs},(rows-n)*cs,1),
                    file.tensor("lut","F32",{levels,8},levels*8*4),
                    file.tensor("book","F32",{4},4*4),
                    file.tensor("scales","F32",{256},256*4),
                    file.tensor("bias","F32",{128},128*4));
                continue;
            }
            if (dense) {
                require(part.at("part").is_number_unsigned(), "Invalid dense17 PLE part");
                Bytes overrides;
                if (part.count("hot")) {
                    const auto & count = part.at("hot");
                    require(count.is_number_unsigned() && count >= 1 && count <= rows,
                            "Invalid dense17 PLE hot row count");
                    file.check_ple_payload({"rows", "lut", "scales", "bias", "hot"});
                    const size_t n = count;
                    overrides = file.tensor("hot","U8",{n,Dense17::hot_stride},n*Dense17::hot_stride,1);
                } else {
                    file.check_ple_payload({"rows", "lut", "scales", "bias"});
                }
                dense17.emplace_back(rows,
                                     file.tensor("rows","U8",{rows,row_bytes},rows*row_bytes,1),
                                     file.tensor("lut","F32",{256,8},256*8*4),
                                     file.tensor("scales","F32",{256},256*4),
                                     file.tensor("bias","F32",{128},128*4),overrides,row_bytes);
                continue;
            }
            const auto & precision = layout.at("bits").at(i);
            require(precision.is_number_unsigned() && precision <= 3 && (sparse || precision >= 1),
                    "Invalid Qwen4 PLE shard precision");
            unsigned b = precision;
            size_t stride = NGram::stride(b);
            std::vector<float> book;
            if (b>=2) book = config.at("centroids").at(std::to_string(b)).get<std::vector<float>>();
            if (sparse) {
                const auto & count = part.at("kept");
                require(part.at("part").is_number_unsigned() && count.is_number_unsigned() &&
                        count >= 1 && count <= rows, "Invalid sparse PLE row count");
                const size_t kept = count;
                constexpr size_t mask_bytes = ((rows + 63) / 64) * 8;
                constexpr size_t code_bytes = (rows + 3) / 4;
                if (projected) file.check_ple_payload({"rows", "signs", "mask", "fallback", "cold_codes"});
                else file.check_ple_payload({"rows", "signs", "mask", "fallback"});
                const auto codes = projected ?
                    file.tensor("cold_codes","U8",{code_bytes},code_bytes,1) : Bytes{};
                const auto fallback = projected ?
                    file.tensor("fallback","F32",{4,128},4*128*4) :
                    file.tensor("fallback","F32",{128},128*4);
                table.emplace_back(rows,b,file.tensor("rows","U8",{kept,stride},kept*stride,1),
                                   file.tensor("signs","I8",{128},128,1),Bytes{book.data(),book.size()*4},
                                   kept,file.tensor("mask","U8",{mask_bytes},mask_bytes,1),
                                   fallback,codes,unsigned(i),amplitude);
                continue;
            }
            table.emplace_back(rows,b,file.tensor("rows","U8",{rows,stride},rows*stride),
                               file.tensor("signs","I8",{128},128),Bytes{book.data(),book.size()*4});
        }
    }
};

inline float * row(ggml_tensor * x, int64_t n) {
    GGML_ASSERT(x->type==GGML_TYPE_F32 && x->nb[0]==sizeof(float));
    return reinterpret_cast<float *>(static_cast<char *>(x->data)+n*x->nb[1]);
}

inline void gather(ggml_tensor * dst, int ith, int nth, void * user) {
    auto & bundle = *static_cast<Bundle *>(user);
    const auto * ids = static_cast<const int32_t *>(dst->src[0]->data);
    for (int64_t n=ith; n<dst->ne[1]; n+=nth) {
        size_t id = size_t(ids[n]);
        GGML_ASSERT(id < 128*Bundle::rows);
        bundle.lookup(id, row(dst,n));
    }
}

// One independent task per expert and token. The following graph node joins
// all workers before reducing eight contributions in top-k order.
inline void experts(ggml_tensor * dst, int ith, int nth, void * user) {
    auto & bank = *static_cast<Bank *>(user);
    ggml_tensor * ids = dst->src[1];
#ifdef RQ4_METAL_EXPERTS
    if (bank.metal) {
        // One command stream handles this complete token batch. ggml joins
        // all CPU workers before combine reads the completed FP32 output.
        if (ith == 0) {
            GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t));
            bank.metal->run(row(dst->src[0], 0), dst->src[0]->nb[1],
                            static_cast<const int32_t *>(ids->data), ids->nb[1],
                            row(dst, 0), dst->nb[1], int(dst->ne[1] / 8));
            static const int reported = std::fprintf(stderr, "RotQuant Qwen4: Metal expert dispatch completed\n");
            (void) reported;
        }
        return;
    }
#endif
    alignas(64) float rotated[2048], gate[512], up[512];
    for (int64_t j=ith; j<dst->ne[1]; j+=nth) {
        int64_t n = j/8;
        auto id = *reinterpret_cast<const int32_t *>(static_cast<char *>(ids->data)+n*ids->nb[1]+(j%8)*ids->nb[0]);
        GGML_ASSERT(id>=0 && id<256);
        auto & p = bank.matrix[id];
        rotate(row(dst->src[0],n),p[0].signs,rotated,2048);
        project(p[0],rotated,gate,0,512);
        project(p[1],rotated,up,0,512);
        for (int k=0; k<512; k++) gate[k] = (gate[k]/(1.f+std::exp(-gate[k])))*up[k];
        matvec(p[2],gate,row(dst,j),0,2048);
    }
}

inline void combine(ggml_tensor * dst, int ith, int nth, void * user) {
    auto & bank = *static_cast<Bank *>(user);
    auto * ids = dst->src[1];
    for (int64_t j=ith; j<dst->ne[1]*8; j+=nth) {
        int64_t n = j/8;
        int begin = int(j%8)*256;
        auto * out = row(dst,n)+begin;
        float latent[9] = {};
        std::fill(out,out+256,0.f);
        for (int k=0; k<8; k++) {
            auto id = *reinterpret_cast<const int32_t *>(static_cast<char *>(ids->data)+n*ids->nb[1]+k*ids->nb[0]);
            GGML_ASSERT(id>=0 && id<256);
            float score = row(dst->src[2],n)[k];
            const auto * part = row(dst->src[0],n*8+k)+begin;
            for (int i=0; i<256; i++) out[i] += score*part[i];
            for (int r=0; r<9; r++) latent[r] += score*bank.coefficients[id][r];
        }
        for (int r=0; r<9; r++) for (int i=0; i<256; i++) out[i] += latent[r]*bank.basis[r][begin+i];
    }
}

#if defined(RQ4_METAL_EXPERTS) && defined(GGML_METAL_RQ4_API)
inline void require_metal_graph(ggml_tensor *, int, int, void *) {
    GGML_ABORT("RotQuant Qwen4 direct graph requires Metal placement");
}

inline void encode_graph(void * user, const ggml_tensor * op, void * encoder,
                         void * const * buffers, const size_t * offsets) {
    auto * metal = static_cast<MetalExperts *>(user);
    const size_t strides[] = {op->src[0]->nb[1], op->src[1]->nb[1], op->src[2]->nb[1]};
    const int tokens = int(op->src[0]->ne[1]);
    GGML_ASSERT(op->ne[1] == MetalExperts::graph_rows(tokens));
    try {
        metal->encode(encoder, buffers, offsets, strides, tokens);
    } catch (const std::exception & error) {
        GGML_ABORT("Qwen4 direct Metal graph: %s", error.what());
    }
    static const int reported = std::fprintf(stderr, "RotQuant Qwen4: encoded direct Metal expert graph\n");
    (void) reported;
}
#endif

inline ggml_tensor * routed(ggml_context * ctx, ggml_tensor * hidden, ggml_tensor * logits, Bank & bank) {
    int64_t tokens = hidden->ne[1];
    GGML_ASSERT(hidden->ne[0]==2048 && logits->ne[0]==256 && logits->ne[1]==tokens);
    // Prompt-only ubatches can select zero output rows in the last layer.
    // The empty residual has the required shape and needs no expert dispatch.
    if (tokens == 0) return hidden;
    auto ids = ggml_argsort_top_k(ctx,logits,8);
    auto chosen = ggml_get_rows(ctx,ggml_reshape_3d(ctx,logits,1,256,tokens),ids);
    auto scores = ggml_soft_max(ctx,ggml_reshape_2d(ctx,chosen,8,tokens));
#if defined(RQ4_METAL_EXPERTS) && defined(GGML_METAL_RQ4_API)
    if (bank.direct) {
        static const ggml_metal_rq4_dispatch impl = {require_metal_graph, encode_graph};
        static const bool registered = ggml_metal_rq4_register(&impl);
        GGML_ASSERT(registered && tokens > 0 && tokens <= 65536);
        ggml_tensor * sources[] = {hidden, ids, scores};
        auto op = ggml_custom_4d(ctx, GGML_TYPE_F32, 2048, MetalExperts::graph_rows(int(tokens)),
                                 1, 1, sources, 3, require_metal_graph, 1, bank.metal.get());
        ggml_set_name(op, "rq4_direct_metal");
        return ggml_view_2d(ctx, op, 2048, tokens, op->nb[1], 0);
    }
#endif
    ggml_tensor * args[] = {hidden,ids};
    int tasks = GGML_N_TASKS_MAX;
#ifdef RQ4_METAL_EXPERTS
    if (bank.metal) tasks = 1;
#endif
    auto values = ggml_custom_4d(ctx,GGML_TYPE_F32,2048,8*tokens,1,1,args,2,experts,tasks,&bank);
    ggml_set_name(values, tasks == 1 ? "rq4_experts_metal" : "rq4_experts_cpu");
    ggml_tensor * mix[] = {values,ids,scores};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,2048,tokens,1,1,mix,3,combine,GGML_N_TASKS_MAX,&bank);
}
} // namespace rq4
