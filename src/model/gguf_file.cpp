#include "model/gguf.h"
#include "model/gguf_reader.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <limits>
#include <new>

namespace vanta::gguf {

// ---------------------------------------------------------------------------
// ValueType / TensorInfo helpers
// ---------------------------------------------------------------------------

const char *type_name(ValueType type) {
    switch (type) {
    case ValueType::UINT8:
        return "u8";
    case ValueType::INT8:
        return "i8";
    case ValueType::UINT16:
        return "u16";
    case ValueType::INT16:
        return "i16";
    case ValueType::UINT32:
        return "u32";
    case ValueType::INT32:
        return "i32";
    case ValueType::UINT64:
        return "u64";
    case ValueType::INT64:
        return "i64";
    case ValueType::FLOAT32:
        return "f32";
    case ValueType::FLOAT64:
        return "f64";
    case ValueType::BOOL:
        return "bool";
    case ValueType::STRING:
        return "str";
    case ValueType::ARRAY:
        return "arr";
    }
    return "?";
}

bool is_float(ValueType type) {
    return type == ValueType::FLOAT32 || type == ValueType::FLOAT64;
}

bool is_integer(ValueType type) {
    return !is_float(type) && type != ValueType::STRING && type != ValueType::ARRAY;
}

int64_t TensorInfo::n_elements() const {
    int64_t n = 1;
    for (int64_t ne : shape)
        n *= ne;
    return n;
}

// ---------------------------------------------------------------------------
// File
// ---------------------------------------------------------------------------

File::File(const std::string &path) {
    // Map the whole file read-only. Tensor data is used straight from this mapping.
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw Error("gguf: cannot open " + path + ": " + std::strerror(errno));

    struct stat st{};
    fstat(fd, &st);
    size_ = static_cast<size_t>(st.st_size);

    void *addr = size_ > 0 ? mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    close(fd); // the mapping stays valid after the descriptor is closed
    if (addr == MAP_FAILED) throw Error("gguf: cannot map " + path + " (empty or unreadable)");
    data_ = static_cast<const uint8_t *>(addr);

    try {
        parse();
    } catch (...) {
        munmap(const_cast<uint8_t *>(data_), size_);
        throw;
    }
}

File::~File() {
    munmap(const_cast<uint8_t *>(data_), size_);
}

void File::parse() {
    Reader r{data_, size_};

    try {
        // 1. Header
        if (r.read<uint32_t>() != MAGIC) throw Error("gguf: not a GGUF file");

        version_ = r.read<uint32_t>();
        if (version_ != 2 && version_ != 3)
            throw Error("gguf: unsupported GGUF version " + std::to_string(version_));

        const uint64_t n_tensors = r.read<uint64_t>();
        const uint64_t n_kv      = r.read<uint64_t>();
        if (n_tensors > r.remaining() || n_kv > r.remaining())
            throw Error("gguf: header counts are larger than the file");

        // 2. Metadata
        for (uint64_t k = 0; k < n_kv; ++k) {
            std::string key      = r.read_string();
            Value value          = r.read_value(r.read_type());
            metadata_index_[key] = metadata_.size();
            metadata_.push_back({std::move(key), std::move(value)});
        }

        if (const Value *a = find("general.alignment")) {
            alignment_              = static_cast<uint32_t>(a->i);
            const bool power_of_two = alignment_ != 0 && (alignment_ & (alignment_ - 1)) == 0;
            if (a->type != ValueType::UINT32 || !power_of_two) throw Error("gguf: invalid general.alignment");
        }

        // 3. Tensor infos
        for (uint64_t k = 0; k < n_tensors; ++k) {
            TensorInfo t;
            t.name = r.read_string();

            const uint32_t n_dims = r.read<uint32_t>();
            if (n_dims > GGML_MAX_DIMS) throw Error("gguf: tensor '" + t.name + "' has too many dimensions");
            for (uint32_t d = 0; d < n_dims; ++d)
                t.shape.push_back(r.read<int64_t>());

            const uint32_t type = r.read<uint32_t>();
            if (type >= GGML_TYPE_COUNT || ggml_blck_size(static_cast<ggml_type>(type)) == 0) {
                throw Error("gguf: tensor '" + t.name + "' has unsupported type " + std::to_string(type));
            }

            t.type   = static_cast<ggml_type>(type);
            t.offset = r.read<uint64_t>();

            // Size in bytes. Quantized types store whole blocks of `block` elements per row.
            int64_t n = 1;
            for (int64_t ne : t.shape) {
                if (ne < 0 || (ne > 0 && n > std::numeric_limits<int64_t>::max() / ne)) {
                    throw Error("gguf: tensor '" + t.name + "' has an invalid shape");
                }
                n *= ne;
            }
            const int64_t block = ggml_blck_size(t.type);
            const int64_t row   = t.shape.empty() ? 1 : t.shape[0];
            if (row % block != 0)
                throw Error("gguf: tensor '" + t.name + "' row length is not a multiple of its block size");
            t.n_bytes = static_cast<uint64_t>(n / block) * ggml_type_size(t.type);

            tensor_index_[t.name] = tensors_.size();
            tensors_.push_back(std::move(t));
        }

        // 4. Tensor data starts at the next multiple of the alignment (only padded if there are tensors).
        data_offset_ = r.pos;
        if (!tensors_.empty()) data_offset_ = (data_offset_ + alignment_ - 1) / alignment_ * alignment_;
        if (data_offset_ > size_) throw Error("gguf: tensor data starts past the end of the file");

        const uint64_t data_size = size_ - data_offset_;
        for (const TensorInfo &t : tensors_) {
            if (t.offset % alignment_ != 0 || t.offset > data_size || t.n_bytes > data_size - t.offset) {
                throw Error("gguf: tensor '" + t.name +
                            "' data is misaligned or runs past the end of the file");
            }
        }
    } catch (const Error &e) {
        // Say where in the file parsing stopped.
        throw Error(std::string(e.what()) + " (at offset " + std::to_string(r.pos) + ")");
    } catch (const std::bad_alloc &) {
        // A corrupt length can still ask for more memory than is available.
        throw Error("gguf: out of memory while parsing (at offset " + std::to_string(r.pos) + ")");
    }
}

const Value *File::find(const std::string &key) const {
    auto it = metadata_index_.find(key);
    return it == metadata_index_.end() ? nullptr : &metadata_[it->second].value;
}

const TensorInfo *File::find_tensor(const std::string &name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const void *File::tensor_data(const TensorInfo &tensor) const {
    return data_ + data_offset_ + tensor.offset;
}

} // namespace vanta::gguf
