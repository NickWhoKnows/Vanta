add_library(vanta
    model/gguf.h             # gguf::File, Value, TensorInfo
    model/gguf_file.cpp      # gguf::File: maps the file, parses it, lookups
    model/gguf_reader.h      # gguf::Reader: bounds-checked reads used by gguf_file.cpp
    model/gguf_reader.cpp
)
add_library(vanta::vanta ALIAS vanta)

# version.h only depends on project(VERSION), so it is identical for every preset. It is generated
# next to the sources (gitignored) so IntelliSense finds it without build-tree paths.
configure_file(version.h.in ${CMAKE_CURRENT_SOURCE_DIR}/version.h @ONLY)

# Everything includes from the src/ root: #include "model/gguf.h", #include "version.h".
# PUBLIC so tools/ and tests/ that link vanta use the same paths.
target_include_directories(vanta PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(vanta
    PUBLIC  ggml
    PRIVATE vanta_warnings)

target_compile_definitions(vanta PUBLIC $<$<BOOL:${VANTA_METAL}>:VANTA_USE_METAL>)
