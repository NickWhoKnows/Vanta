# vanta_add_test(<path/to/test_name.cpp>)
# Builds one executable per test file and registers it with ctest under <subsystem>.<name>,
# e.g. model/test_gguf.cpp -> "model.test_gguf".
function(vanta_add_test src)
    get_filename_component(name ${src} NAME_WE)
    get_filename_component(dir  ${src} DIRECTORY)
    set(target ${dir}_${name})

    add_executable(${target} ${src})
    set_target_properties(${target} PROPERTIES OUTPUT_NAME ${name}
                          RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin/tests/${dir})
    target_link_libraries(${target} PRIVATE vanta::vanta vanta_warnings)
    add_test(NAME ${dir}.${name} COMMAND ${target})
    set_tests_properties(${dir}.${name} PROPERTIES LABELS ${dir})
endfunction()

vanta_add_test(model/test_gguf.cpp)

# One smoke test per real model in model/*.gguf: vanta-cli must parse it.
# Re-run cmake after dropping a new model in to pick it up.
if (TARGET vanta-cli)
    file(GLOB VANTA_LOCAL_MODELS CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/model/*.gguf)
    foreach (model ${VANTA_LOCAL_MODELS})
        get_filename_component(model_name ${model} NAME_WLE)
        add_test(NAME model.read.${model_name} COMMAND vanta-cli ${model} --no-kv --no-tensors)
        set_tests_properties(model.read.${model_name} PROPERTIES LABELS "model;local-model")
    endforeach()
endif()
