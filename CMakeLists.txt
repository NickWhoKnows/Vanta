cmake_minimum_required(VERSION 3.21)

project(vanta
    VERSION 0.1.0
    DESCRIPTION "LLM inference engine built on ggml"
    LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(VANTA_METAL         "Enable the Metal backend"       ${APPLE})
option(VANTA_BUILD_TOOLS   "Build command-line tools"       ON)
option(VANTA_BUILD_TESTS   "Build tests"                    ${PROJECT_IS_TOP_LEVEL})
option(VANTA_WARNINGS_AS_ERRORS "Treat warnings as errors"  OFF)

# ---------------------------------------------------------------------------
# Dependencies + shared build settings (cmake/)
# ---------------------------------------------------------------------------
list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)
include(VantaWarnings)
include(VantaGGML)

# ---------------------------------------------------------------------------
# Vanta
# ---------------------------------------------------------------------------
add_subdirectory(src)

if (VANTA_BUILD_TOOLS)
    add_subdirectory(tools)
endif()

if (VANTA_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# Keep compile_commands.json at the repo root pointing at the last-configured build, so
# IntelliSense / clangd see the same flags as the compiler regardless of preset.
if (PROJECT_IS_TOP_LEVEL AND CMAKE_EXPORT_COMPILE_COMMANDS)
    file(CREATE_LINK ${CMAKE_BINARY_DIR}/compile_commands.json
                     ${PROJECT_SOURCE_DIR}/compile_commands.json SYMBOLIC)
endif()

message(STATUS "vanta ${PROJECT_VERSION}: Metal=${VANTA_METAL} tools=${VANTA_BUILD_TOOLS} tests=${VANTA_BUILD_TESTS}")
