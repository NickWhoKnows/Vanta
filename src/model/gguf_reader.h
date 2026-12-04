#pragma once

// Low-level reader used by gguf_file.cpp to parse the mapped file.

#include "model/gguf.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace vanta::gguf {

// Reads little-endian values from the mapped file. Every read is bounds-checked, so a
// truncated or corrupt file throws instead of reading past the end.
struct Reader {
    const uint8_t *data;
    size_t size;
    size_t pos = 0;

    size_t remaining() const { return size - pos; }

    template <typename T> T read() {
        if (remaining() < sizeof(T)) throw Error("gguf: unexpected end of file");
        T value;
        std::memcpy(&value, data + pos, sizeof(T));
        pos += sizeof(T);
        return value;
    }

    std::string read_string();
    ValueType read_type();
    int64_t read_int(ValueType t);    // any integer width (or bool), widened to int64_t
    double read_float(ValueType t);   // f32 or f64, widened to double
    Value read_value(ValueType type); // one metadata value of the given type
};

} // namespace vanta::gguf
