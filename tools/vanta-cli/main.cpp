// vanta-cli: inspect a GGUF model (header, metadata, tensors).

#include "model/gguf.h"
#include "version.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>

namespace {

void print_usage(const char *argv0) {
    std::printf("usage: %s <model.gguf> [options]\n"
                "  --no-kv        don't print metadata\n"
                "  --no-tensors   don't print the tensor table\n"
                "  --items N      array items to show per metadata value (default 8)\n",
                argv0);
}

double gib(uint64_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

std::string shape_str(const vanta::gguf::TensorInfo &t) {
    std::string s = "[";
    for (size_t i = 0; i < t.shape.size(); ++i)
        s += (i ? ", " : "") + std::to_string(t.shape[i]);
    return s + "]";
}

std::string value_type_str(const vanta::gguf::Value &v) {
    using vanta::gguf::ValueType;
    if (v.type == ValueType::ARRAY) return std::string("arr[") + vanta::gguf::type_name(v.array_type) + "]";
    return vanta::gguf::type_name(v.type);
}

// Quoted, with newlines/tabs escaped and long strings cut off.
std::string quote(const std::string &s, size_t max_chars) {
    std::string out = "\"";
    for (size_t i = 0; i < s.size() && i < max_chars; ++i) {
        if (s[i] == '\n')
            out += "\\n";
        else if (s[i] == '\t')
            out += "\\t";
        else if (s[i] == '"')
            out += "\\\"";
        else
            out += s[i];
    }
    return out + (s.size() > max_chars ? "...\"" : "\"");
}

std::string number(double f) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%g", f);
    return buf;
}

std::string format_value(const vanta::gguf::Value &v, size_t max_items) {
    using vanta::gguf::ValueType;
    if (v.type == ValueType::STRING) return quote(v.s, 80);
    if (v.type == ValueType::BOOL) return v.i ? "true" : "false";
    if (vanta::gguf::is_float(v.type)) return number(v.f);
    if (v.type != ValueType::ARRAY) return std::to_string(v.i);

    const size_t n  = v.ints.size() + v.floats.size() + v.strings.size();
    std::string out = "[";
    for (size_t i = 0; i < n && i < max_items; ++i) {
        if (i) out += ", ";
        if (!v.strings.empty())
            out += quote(v.strings[i], 32);
        else if (!v.floats.empty())
            out += number(v.floats[i]);
        else
            out += std::to_string(v.ints[i]);
    }
    if (n > max_items)
        out += ", ...] (" + std::to_string(n) + " items)";
    else
        out += "]";
    return out;
}

} // namespace

int main(int argc, char **argv) {
    std::string path;
    bool show_kv      = true;
    bool show_tensors = true;
    size_t max_items  = 8;

    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (!std::strcmp(arg, "--no-kv")) {
            show_kv = false;
        } else if (!std::strcmp(arg, "--no-tensors")) {
            show_tensors = false;
        } else if (!std::strcmp(arg, "--items") && i + 1 < argc) {
            max_items = static_cast<size_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (!std::strcmp(arg, "-h") || !std::strcmp(arg, "--help")) {
            print_usage(argv[0]);
            return 0;
        } else if (arg[0] != '-' && path.empty()) {
            path = arg;
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }
    if (path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    try {
        const auto t0 = std::chrono::steady_clock::now();
        const vanta::gguf::File file(path);
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        std::printf("vanta %s\n\n", VANTA_VERSION_STRING);
        std::printf("file:        %s (%.2f GiB)\n", path.c_str(), gib(file.file_size()));
        std::printf("format:      GGUF v%u, alignment %u, tensor data at offset %llu\n", file.version(),
                    file.alignment(), static_cast<unsigned long long>(file.data_offset()));
        std::printf("name:        %s\n", file.get<std::string>("general.name").value_or("-").c_str());
        std::printf("arch:        %s\n", file.get<std::string>("general.architecture").value_or("-").c_str());
        std::printf("parsed in:   %.1f ms\n", ms);

        if (show_kv) {
            std::printf("\nmetadata (%zu keys)\n", file.metadata().size());
            for (const auto &kv : file.metadata()) {
                std::printf("  %-44s %-9s %s\n", kv.key.c_str(), value_type_str(kv.value).c_str(),
                            format_value(kv.value, max_items).c_str());
            }
        }

        if (show_tensors) {
            std::printf("\ntensors (%zu)\n", file.tensors().size());
            std::printf("  %-40s %-6s %-22s %12s %12s\n", "name", "type", "shape", "offset", "bytes");
            for (const auto &t : file.tensors()) {
                std::printf("  %-40s %-6s %-22s %12llu %12llu\n", t.name.c_str(), ggml_type_name(t.type),
                            shape_str(t).c_str(), static_cast<unsigned long long>(t.offset),
                            static_cast<unsigned long long>(t.n_bytes));
            }
        }

        // Totals by tensor type.
        struct Totals {
            size_t count     = 0;
            int64_t elements = 0;
            uint64_t bytes   = 0;
        };
        std::map<std::string, Totals> by_type;
        Totals all;
        for (const auto &t : file.tensors()) {
            auto &bt = by_type[ggml_type_name(t.type)];
            bt.count++, bt.elements += t.n_elements(), bt.bytes += t.n_bytes;
            all.count++, all.elements += t.n_elements(), all.bytes += t.n_bytes;
        }
        std::printf("\nsummary\n");
        for (const auto &[type, bt] : by_type) {
            std::printf("  %-6s %5zu tensors %10.3f B params %8.3f GiB\n", type.c_str(), bt.count,
                        static_cast<double>(bt.elements) / 1e9, gib(bt.bytes));
        }
        std::printf("  %-6s %5zu tensors %10.3f B params %8.3f GiB\n", "total", all.count,
                    static_cast<double>(all.elements) / 1e9, gib(all.bytes));
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
