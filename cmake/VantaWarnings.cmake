# vanta_warnings: INTERFACE target carrying the project's warning flags.
# Link it PRIVATE so the flags never leak onto consumers or third-party code.

add_library(vanta_warnings INTERFACE)

if (MSVC)
    target_compile_options(vanta_warnings INTERFACE /W4 $<$<BOOL:${VANTA_WARNINGS_AS_ERRORS}>:/WX>)
else()
    target_compile_options(vanta_warnings INTERFACE
        -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion
        $<$<BOOL:${VANTA_WARNINGS_AS_ERRORS}>:-Werror>)
endif()
