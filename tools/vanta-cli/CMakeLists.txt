add_executable(vanta-cli main.cpp)
target_link_libraries(vanta-cli PRIVATE vanta::vanta vanta_warnings)
