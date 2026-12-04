#include "model/gguf_reader.h"

#include <limits>

namespace vanta::gguf {

std::string Reader::read_string() {
    const uint64_t len = read<uint64_t>();
    if (len > remaining()) throw Error("gguf: string runs past the end of the file");
    std::string s(reinterpret_cast<const char *>(data + pos), len);
    pos += len;
    return s;
}

ValueType Reader::read_type() {
    const uint32_t t = read<uint32_t>();
    if (t > static_cast<uint32_t>(ValueType::FLOAT64))
        throw Error("gguf: unknown value type " + std::to_string(t));
    return static_cast<ValueType>(t);
}

int64_t Reader::read_int(ValueType t) {
    switch (t) {
    case ValueType::UINT8:
        return read<uint8_t>();
    case ValueType::INT8:
        return read<int8_t>();
    case ValueType::UINT16:
        return read<uint16_t>();
    case ValueType::INT16:
        return read<int16_t>();
    case ValueType::UINT32:
        return read<uint32_t>();
    case ValueType::INT32:
        return read<int32_t>();
    case ValueType::INT64:
        return read<int64_t>();
    case ValueType::BOOL:
        return read<uint8_t>() != 0;
    case ValueType::UINT64: {
        const uint64_t u = read<uint64_t>();
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
            throw Error("gguf: u64 value too large");
        return static_cast<int64_t>(u);
    }
    default:
        throw Error("gguf: not an integer type");
    }
}

double Reader::read_float(ValueType t) {
    return t == ValueType::FLOAT32 ? read<float>() : read<double>();
}

Value Reader::read_value(ValueType type) {
    Value v;
    v.type = type;

    if (is_integer(type)) {
        v.i = read_int(type);
    } else if (is_float(type)) {
        v.f = read_float(type);
    } else if (type == ValueType::STRING) {
        v.s = read_string();
    } else { // ARRAY
        v.array_type     = read_type();
        const uint64_t n = read<uint64_t>();
        if (n > remaining())
            throw Error("gguf: array runs past the end of the file"); // each element is >= 1 byte

        for (uint64_t k = 0; k < n; ++k) {
            if (is_integer(v.array_type)) {
                v.ints.push_back(read_int(v.array_type));
            } else if (is_float(v.array_type)) {
                v.floats.push_back(read_float(v.array_type));
            } else if (v.array_type == ValueType::STRING) {
                v.strings.push_back(read_string());
            } else {
                throw Error("gguf: nested arrays are not supported");
            }
        }
    }
    return v;
}

} // namespace vanta::gguf
