# Configures and adds the vendored ggml submodule (include/ggml).
# Exposes the `ggml` target, which pulls in ggml-base, ggml-cpu and, when enabled, ggml-metal.

set(VANTA_GGML_DIR ${PROJECT_SOURCE_DIR}/include/ggml)

if (NOT EXISTS ${VANTA_GGML_DIR}/CMakeLists.txt)
    message(FATAL_ERROR
        "ggml submodule is missing. Run:\n  git submodule update --init --recursive")
endif()

set(BUILD_SHARED_LIBS        OFF            CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS         OFF            CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES      OFF            CACHE BOOL "" FORCE)
set(GGML_METAL               ${VANTA_METAL} CACHE BOOL "" FORCE)
# Bake the .metal shader library into the binary so nothing has to be shipped alongside it.
set(GGML_METAL_EMBED_LIBRARY ${VANTA_METAL} CACHE BOOL "" FORCE)

add_subdirectory(${VANTA_GGML_DIR} ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
