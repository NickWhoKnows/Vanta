# Vanta

An LLM inference engine in C++20, built on [ggml](https://github.com/ggml-org/ggml), with Metal for GPU execution on Apple silicon.

## Build

```sh
git clone --recursive git@github.com:NickWhoKnows/Vanta.git
cd Vanta
# if you cloned without --recursive:
git submodule update --init --recursive

cmake --preset release        # or: debug, cpu
cmake --build --preset release -j
ctest --preset release
```

You need CMake 3.21 or newer, Xcode command line tools (the Metal compiler comes from `xcrun metal`), and macOS on Apple silicon for the Metal path.

| Preset    | Build type | Metal |
|-----------|------------|-------|
| `debug`   | Debug      | on    |
| `release` | Release    | on    |
| `cpu`     | Release    | off   |

Binaries are written to `build/<preset>/bin/`.

## Usage

Put GGUF weights in `model/`. Git ignores everything in that folder except its README.

```sh
./build/release/bin/vanta-cli model/Qwen3.5-0.8B-BF16.gguf               # header, metadata, tensors, summary
./build/release/bin/vanta-cli model/Qwen3.5-0.8B-BF16.gguf --no-tensors  # metadata only
./build/release/bin/vanta-cli model/Qwen3.5-0.8B-BF16.gguf --items 20    # show more array entries
```

## Layout

```
cmake/                     CMake helper modules
  VantaGGML.cmake          ggml submodule configuration (Metal, embedded shaders)
  VantaWarnings.cmake      vanta_warnings target (project warning flags)
include/
  ggml/                    ggml git submodule (pinned)
model/                     GGUF weights (gitignored)
src/                       libvanta: headers live next to their .cpp files
  version.h.in             template; configure generates version.h beside it (gitignored)
  model/gguf.h             gguf::File, Value, TensorInfo
  model/gguf_file.cpp      gguf::File: maps the file, parses header/metadata/tensor infos
  model/gguf_reader.h/.cpp gguf::Reader: bounds-checked little-endian reads
tools/vanta-cli/           model inspector
tests/                     one executable per test; mirrors src/
  model/test_gguf.cpp      -> ctest name "model.test_gguf", label "model"
```

Vanta is a monorepo with no external consumers, so there is no separate public `include/` tree. Each header sits next to its `.cpp` in `src/<x>/`, and all code (library, tools, tests) includes from the `src/` root: `#include "model/gguf.h"`.

Each subsystem gets a folder in `src/` and a matching one in `tests/`. Planned subsystems follow the same pattern: `tokenizer/`, `kv_cache/`, `sampling/`, and architecture graphs under `model/`. To add one, create `src/<x>/`, list its files in `src/CMakeLists.txt`, and add a `vanta_add_test(<x>/test_foo.cpp)` line to `tests/CMakeLists.txt`.

Run the tests for one subsystem with `ctest --preset release -L model`.

## Editor setup

Every configure refreshes `compile_commands.json`, a symlink at the repo root. It points at the build that was configured last, so the editor uses the same flags as the compiler.

- **VS Code with C/C++ and CMake Tools** (recommended in `.vscode/extensions.json`): open the folder and pick a preset (`release` or `debug`) when prompted. IntelliSense then gets its flags from CMake Tools.
- **clangd** (VS Code, Cursor, Neovim, and others): it reads `.clangd`, which points at the root `compile_commands.json`. If you use clangd in VS Code, disable the Microsoft C/C++ IntelliSense engine so you don't get duplicate diagnostics.

If IntelliSense can't find `version.h`, run `cmake --preset release` once.

## Design notes

- **GGUF reader.** `vanta::gguf::File` is vanta's own parser. It does not use ggml's `gguf.h`. It memory-maps the file and bounds-checks every read. It rejects impossible lengths before allocating anything, and it checks that each tensor's bytes are aligned and inside the file. Tensor data is never copied: `tensor_data()` returns a pointer into the mapping. The tensor type ids are ggml's `ggml_type` values, so the reader uses ggml for block sizes and type names.
- **Testing the reader.** `model.test_gguf` writes a file with ggml's GGUF writer and checks that vanta reads exactly what ggml's reader sees. It also feeds the reader malformed files and every truncation of a valid file, and each one must raise `gguf::Error`. Every `model/*.gguf` present when CMake configures also gets a `model.read.<name>` smoke test.
- **Metal shaders.** `GGML_METAL_EMBED_LIBRARY` is on, so the `.metal` source is compiled into the binary and nothing has to ship alongside it.

## Roadmap

- [x] GGUF reader (metadata, tensor infos, mmap'd weights)
- [ ] Hyperparameters for each architecture read from GGUF (start with `qwen35`)
- [ ] Load weights into Metal buffers
- [ ] Tokenizer (byte-level BPE from `tokenizer.ggml.tokens` / `merges`)
- [ ] Forward graph for Qwen3.5: Gated DeltaNet layers plus full attention every 4th layer, SwiGLU FFN
- [ ] KV cache and recurrent state, held on the device
- [ ] Sampling: greedy, temperature, top-k/p
- [ ] Batched prefill and decode, with performance benchmarks

## Updating ggml

```sh
cd include/ggml && git fetch && git checkout <commit> && cd ../..
git add include/ggml && git commit -m "Bump ggml"
```
