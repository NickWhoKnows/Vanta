// Tests for vanta::gguf::File.
//
// 1. Round trip: write a GGUF with ggml's writer and check vanta reads exactly what ggml's own
//    reader sees: metadata, tensor shapes/types/offsets, data section start and tensor bytes.
// 2. Malformed input: bad magic, unsupported version, impossible sizes and every truncation of a
//    valid file must throw gguf::Error, never crash or over-allocate.

#include "model/gguf.h"

#include <ggml.h>
#include <gguf.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using vanta::gguf::Error;
using vanta::gguf::File;
using vanta::gguf::ValueType;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                                          \
    do {                                                                                                     \
        if (!(cond)) {                                                                                       \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);                    \
            ++g_failures;                                                                                    \
        }                                                                                                    \
    } while (0)

fs::path temp_path(const std::string &name) {
    const fs::path dir = fs::temp_directory_path() / "vanta_test_gguf";
    fs::create_directories(dir);
    return dir / name;
}

std::vector<uint8_t> read_all(const fs::path &p) {
    std::ifstream in(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_all(const fs::path &p, const uint8_t *data, size_t n) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(n));
}

bool throws_error(const fs::path &p) {
    try {
        File f(p.string());
    } catch (const Error &) {
        return true;
    }
    return false;
}

// Little-endian byte builder for hand-crafted files.
struct Bytes {
    std::vector<uint8_t> b;
    template <typename T> Bytes &put(T v) {
        const auto *p = reinterpret_cast<const uint8_t *>(&v);
        b.insert(b.end(), p, p + sizeof(T));
        return *this;
    }
    Bytes &str(const std::string &s) {
        put<uint64_t>(s.size());
        b.insert(b.end(), s.begin(), s.end());
        return *this;
    }
};

// ---------------------------------------------------------------------------

fs::path write_reference_model() {
    const fs::path path = temp_path("tiny.gguf");

    ggml_init_params params{16 * 1024 * 1024, nullptr, /*no_alloc=*/false};
    ggml_context *ctx = ggml_init(params);
    std::mt19937 rng(7);

    // BF16 weights, like the real Qwen BF16 file.
    ggml_tensor *embd = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 64, 10);
    ggml_set_name(embd, "token_embd.weight");
    std::normal_distribution<float> normal(0.0f, 0.02f);
    auto *embd_data = static_cast<ggml_bf16_t *>(embd->data);
    for (int64_t i = 0; i < ggml_nelements(embd); ++i)
        embd_data[i] = ggml_fp32_to_bf16(normal(rng));

    // F32 norm (BF16 GGUFs usually keep 1-D norms in F32).
    ggml_tensor *norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    ggml_set_name(norm, "blk.0.attn_norm.weight");
    for (int64_t i = 0; i < 64; ++i)
        static_cast<float *>(norm->data)[i] = 1.0f + static_cast<float>(i) * 0.01f;

    // Block-quantized type, to exercise block-size arithmetic; 3-D to exercise shapes.
    ggml_tensor *q8 = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, 64, 3, 2);
    ggml_set_name(q8, "blk.0.ffn_up.weight");
    std::uniform_int_distribution<int> byte(0, 255);
    for (size_t i = 0; i < ggml_nbytes(q8); ++i)
        static_cast<uint8_t *>(q8->data)[i] = static_cast<uint8_t>(byte(rng));

    gguf_context *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "qwen3");
    gguf_set_val_str(g, "general.name", "tiny\nmodel");
    gguf_set_val_u32(g, "qwen3.block_count", 1);
    gguf_set_val_u32(g, "qwen3.context_length", 4096);
    gguf_set_val_f32(g, "qwen3.rope.freq_base", 1000000.0f);
    gguf_set_val_f32(g, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_i32(g, "test.i32", -42);
    gguf_set_val_i64(g, "test.i64", -(int64_t{1} << 40));
    gguf_set_val_bool(g, "tokenizer.ggml.add_bos_token", false);
    const char *tokens[] = {"<|endoftext|>", "hello", " world", "\xe4\xbd\xa0"};
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", tokens, 4);
    const int32_t token_types[] = {3, 1, 1, 1};
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types, 4);
    gguf_add_tensor(g, embd);
    gguf_add_tensor(g, norm);
    gguf_add_tensor(g, q8);

    if (!gguf_write_to_file(g, path.string().c_str(), false)) {
        std::fprintf(stderr, "could not write %s\n", path.string().c_str());
        std::exit(1);
    }
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

void test_round_trip(const fs::path &path) {
    // ggml's reader is the reference.
    ggml_context *ref_ctx = nullptr;
    gguf_init_params params{false, &ref_ctx};
    gguf_context *ref = gguf_init_from_file(path.string().c_str(), params);
    CHECK(ref != nullptr);
    if (!ref) return;

    const File file(path.string());

    CHECK(file.version() == 3);
    CHECK(file.alignment() == gguf_get_alignment(ref));
    CHECK(file.data_offset() == gguf_get_data_offset(ref));

    // Metadata: same keys, same order.
    CHECK(static_cast<int64_t>(file.metadata().size()) == gguf_get_n_kv(ref));
    for (size_t i = 0; i < file.metadata().size(); ++i) {
        CHECK(file.metadata()[i].key == gguf_get_key(ref, static_cast<int64_t>(i)));
        CHECK(static_cast<int>(file.metadata()[i].value.type) ==
              gguf_get_kv_type(ref, static_cast<int64_t>(i)));
    }

    CHECK(file.get<std::string>("general.architecture") == "qwen3");
    CHECK(file.get<std::string>("general.name") == "tiny\nmodel");
    CHECK(file.get<int64_t>("qwen3.block_count") == 1);
    CHECK(file.get<int64_t>("qwen3.context_length") == 4096);
    CHECK(file.get<double>("qwen3.rope.freq_base") == 1000000.0);
    CHECK(std::abs(*file.get<double>("qwen3.attention.layer_norm_rms_epsilon") - 1e-6) < 1e-12);
    CHECK(file.get<int64_t>("test.i32") == -42);
    CHECK(file.get<int64_t>("test.i64") == -(int64_t{1} << 40));
    CHECK(file.get<bool>("tokenizer.ggml.add_bos_token") == false);

    // Wrong-type and missing lookups return nothing.
    CHECK(!file.get<int64_t>("general.architecture"));
    CHECK(!file.get<std::string>("qwen3.block_count"));
    CHECK(!file.get<int64_t>("tokenizer.ggml.add_bos_token")); // bools are not ints
    CHECK(file.find("does.not.exist") == nullptr);

    const auto *tok = file.find("tokenizer.ggml.tokens");
    CHECK(tok->type == ValueType::ARRAY && tok->array_type == ValueType::STRING);
    CHECK(tok->strings == (std::vector<std::string>{"<|endoftext|>", "hello", " world", "\xe4\xbd\xa0"}));

    const auto *tt = file.find("tokenizer.ggml.token_type");
    CHECK(tt->array_type == ValueType::INT32);
    CHECK(tt->ints == (std::vector<int64_t>{3, 1, 1, 1}));

    // Tensors: same names, types, shapes, offsets, sizes and bytes.
    CHECK(static_cast<int64_t>(file.tensors().size()) == gguf_get_n_tensors(ref));
    for (size_t i = 0; i < file.tensors().size(); ++i) {
        const auto &t   = file.tensors()[i];
        ggml_tensor *rt = ggml_get_tensor(ref_ctx, t.name.c_str());
        const auto idx  = static_cast<int64_t>(i);
        CHECK(rt != nullptr);
        if (!rt) continue;
        CHECK(t.name == gguf_get_tensor_name(ref, idx));
        CHECK(t.type == rt->type);
        CHECK(static_cast<int>(t.shape.size()) == ggml_n_dims(rt));
        for (size_t d = 0; d < t.shape.size(); ++d)
            CHECK(t.shape[d] == rt->ne[d]);
        CHECK(t.offset == gguf_get_tensor_offset(ref, idx));
        CHECK(t.n_bytes == ggml_nbytes(rt));
        CHECK(t.n_elements() == ggml_nelements(rt));
        CHECK(std::memcmp(file.tensor_data(t), rt->data, t.n_bytes) == 0);
    }

    const auto *embd = file.find_tensor("token_embd.weight");
    CHECK(embd && embd->type == GGML_TYPE_BF16 && embd->shape == (std::vector<int64_t>{64, 10}));
    CHECK(file.find_tensor("nope") == nullptr);

    gguf_free(ref);
    ggml_free(ref_ctx);
}

void test_malformed(const fs::path &valid) {
    const fs::path bad = temp_path("bad.gguf");

    CHECK(throws_error(temp_path("missing.gguf")));

    {
        write_all(bad, nullptr, 0);
        CHECK(throws_error(bad)); // empty
    }
    {
        Bytes b;
        b.put<uint32_t>(0x12345678).put<uint32_t>(3).put<uint64_t>(0).put<uint64_t>(0);
        write_all(bad, b.b.data(), b.b.size());
        CHECK(throws_error(bad)); // bad magic
    }
    {
        Bytes b;
        b.put<uint32_t>(vanta::gguf::MAGIC).put<uint32_t>(1).put<uint64_t>(0).put<uint64_t>(0);
        write_all(bad, b.b.data(), b.b.size());
        CHECK(throws_error(bad)); // v1 used 32-bit counts; unsupported
    }
    {
        Bytes b; // minimal valid file: no tensors, no metadata
        b.put<uint32_t>(vanta::gguf::MAGIC).put<uint32_t>(3).put<uint64_t>(0).put<uint64_t>(0);
        write_all(bad, b.b.data(), b.b.size());
        CHECK(!throws_error(bad));
    }
    {
        Bytes b; // array claiming 2^60 elements must be rejected before allocating
        b.put<uint32_t>(vanta::gguf::MAGIC).put<uint32_t>(3).put<uint64_t>(0).put<uint64_t>(1);
        b.str("k").put<uint32_t>(9).put<uint32_t>(0).put<uint64_t>(uint64_t{1} << 60);
        write_all(bad, b.b.data(), b.b.size());
        CHECK(throws_error(bad));
    }
    {
        Bytes b; // string longer than the file
        b.put<uint32_t>(vanta::gguf::MAGIC).put<uint32_t>(3).put<uint64_t>(0).put<uint64_t>(1);
        b.put<uint64_t>(uint64_t{1} << 40);
        write_all(bad, b.b.data(), b.b.size());
        CHECK(throws_error(bad));
    }
    {
        Bytes b; // unknown value type
        b.put<uint32_t>(vanta::gguf::MAGIC).put<uint32_t>(3).put<uint64_t>(0).put<uint64_t>(1);
        b.str("k").put<uint32_t>(99);
        write_all(bad, b.b.data(), b.b.size());
        CHECK(throws_error(bad));
    }
    {
        Bytes b; // nested array (not supported)
        b.put<uint32_t>(vanta::gguf::MAGIC).put<uint32_t>(3).put<uint64_t>(0).put<uint64_t>(1);
        b.str("k").put<uint32_t>(9).put<uint32_t>(9).put<uint64_t>(1).put<uint32_t>(0).put<uint64_t>(0);
        write_all(bad, b.b.data(), b.b.size());
        CHECK(throws_error(bad));
    }
    {
        Bytes b; // tensor whose data runs past the end of the file
        b.put<uint32_t>(vanta::gguf::MAGIC).put<uint32_t>(3).put<uint64_t>(1).put<uint64_t>(0);
        b.str("w").put<uint32_t>(1).put<int64_t>(1024).put<uint32_t>(GGML_TYPE_F32).put<uint64_t>(0);
        write_all(bad, b.b.data(), b.b.size());
        CHECK(throws_error(bad));
    }

    // Every truncation of a valid file that cuts into headers or tensor bytes must throw.
    const std::vector<uint8_t> bytes = read_all(valid);
    uint64_t needed;
    {
        const File f(valid.string());
        needed = f.data_offset();
        for (const auto &t : f.tensors())
            needed = std::max(needed, f.data_offset() + t.offset + t.n_bytes);
    }
    int not_thrown = 0;
    for (size_t len = 1; len < needed; ++len) {
        write_all(bad, bytes.data(), len);
        if (!throws_error(bad)) ++not_thrown;
    }
    CHECK(not_thrown == 0);

    fs::remove(bad);
}

} // namespace

int main() {
    const fs::path path = write_reference_model();
    test_round_trip(path);
    test_malformed(path);
    fs::remove_all(temp_path("").parent_path());

    if (g_failures) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
