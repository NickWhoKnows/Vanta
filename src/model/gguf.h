#pragma once

// GGUF file reader.
//
// File layout (little-endian):
//
//   u32  magic                "GGUF"
//   u32  version              2 or 3
//   u64  tensor_count
//   u64  metadata_kv_count
//   metadata_kv_count x  { string key, u32 value_type, value }
//   tensor_count      x  { string name, u32 n_dims, i64 ne[n_dims], u32 ggml_type, u64 offset }
//   padding up to `general.alignment` (default 32)
//   tensor data           tensor i lives at data_offset + offset_i
//
//   string = u64 length + bytes
//   array  = u32 element_type + u64 count + elements
//
// The file is memory-mapped, so tensor data is never copied.

#include <ggml.h> // ggml_type: GGUF tensor types are ggml's type ids

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace vanta::gguf {

// First 4 bytes of every GGUF file: the ASCII bytes "GGUF" read as a little-endian u32.
constexpr uint32_t MAGIC = 0x46554747;

struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

enum class ValueType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

const char *type_name(ValueType type);
bool        is_float(ValueType type);   // FLOAT32, FLOAT64
bool        is_integer(ValueType type); // every integer type, and BOOL

// A metadata value. Only the field(s) matching `type` are filled in.
struct Value {
    ValueType type       = ValueType::UINT8;
    ValueType array_type = ValueType::UINT8; // element type, when type == ARRAY

    int64_t     i = 0;   // integers and bools (0/1)
    double      f = 0.0; // floats
    std::string s;       // string

    std::vector<int64_t>     ints;    // array of integers or bools
    std::vector<double>      floats;  // array of floats
    std::vector<std::string> strings; // array of strings
};

struct KV {
    std::string key;
    Value       value;
};

struct TensorInfo {
    std::string          name;
    ggml_type            type = GGML_TYPE_F32;
    std::vector<int64_t> shape;       // ggml order: shape[0] is the row length
    uint64_t             offset  = 0; // from the start of the data section
    uint64_t             n_bytes = 0;

    int64_t n_elements() const;
};

class File {
public:
    // Maps and parses the file. Throws gguf::Error if it is missing, malformed or truncated.
    explicit File(const std::string &path);
    ~File();

    File(const File &)            = delete;
    File &operator=(const File &) = delete;

    size_t   file_size() const { return size_; }
    uint32_t version() const { return version_; }
    uint32_t alignment() const { return alignment_; }
    uint64_t data_offset() const { return data_offset_; } // where tensor data starts in the file

    // Metadata, in file order.
    const std::vector<KV> &metadata() const { return metadata_; }
    const Value           *find(const std::string &key) const; // nullptr if missing

    // Typed lookup. T is std::string, int64_t, double or bool.
    // Empty if the key is missing or stored as a different type.
    //   file.get<std::string>("general.architecture")   file.get<int64_t>("qwen35.block_count")
    template <typename T> std::optional<T> get(const std::string &key) const;

    // Tensors, in file order.
    const std::vector<TensorInfo> &tensors() const { return tensors_; }
    const TensorInfo              *find_tensor(const std::string &name) const; // nullptr if missing

    // The tensor's bytes, inside the mapped file.
    const void *tensor_data(const TensorInfo &tensor) const;

private:
    void parse();

    const uint8_t *data_ = nullptr; // the mapped file
    size_t         size_ = 0;

    uint32_t version_     = 0;
    uint32_t alignment_   = 32;
    uint64_t data_offset_ = 0;

    std::vector<KV>                         metadata_;
    std::vector<TensorInfo>                 tensors_;
    std::unordered_map<std::string, size_t> metadata_index_; // key  -> index in metadata_
    std::unordered_map<std::string, size_t> tensor_index_;   // name -> index in tensors_
};

template <typename T> std::optional<T> File::get(const std::string &key) const {
    const Value *v = find(key);
    if (!v) return std::nullopt;

    if constexpr (std::is_same_v<T, std::string>) {
        if (v->type == ValueType::STRING) return v->s;
    } else if constexpr (std::is_same_v<T, int64_t>) {
        if (is_integer(v->type) && v->type != ValueType::BOOL) return v->i;
    } else if constexpr (std::is_same_v<T, double>) {
        if (is_float(v->type)) return v->f;
    } else if constexpr (std::is_same_v<T, bool>) {
        if (v->type == ValueType::BOOL) return v->i != 0;
    } else {
        static_assert(sizeof(T) == 0, "File::get<T>: T must be std::string, int64_t, double or bool");
    }
    return std::nullopt;
}

} // namespace vanta::gguf
