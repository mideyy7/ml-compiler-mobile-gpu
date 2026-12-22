# Each unit test file becomes its own program.
function(add_unit_test name)
  add_executable(${name} ${name}.cpp main.cpp)
  target_link_libraries(${name} PRIVATE mlc_compiler)
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME ${name} COMMAND ${name})
endfunction()

add_unit_test(shape_test)
add_unit_test(graph_test)
add_unit_test(printer_test)
add_unit_test(shape_inference_test)
add_unit_test(verifier_test)
add_unit_test(json_test)
add_unit_test(compare_test)
add_unit_test(importer_test)
add_unit_test(digit_mlp_test)
target_compile_definitions(digit_mlp_test PRIVATE MLC_MODELS_DIR="${PROJECT_SOURCE_DIR}/models")

# Compiles a model and loads the result, so writer and loader cannot drift apart.
add_unit_test(bundle_test)
target_link_libraries(bundle_test PRIVATE mlc_runtime)
target_compile_definitions(bundle_test PRIVATE MLC_MODELS_DIR="${PROJECT_SOURCE_DIR}/models"
  MLC_TEMPORARY_DIR="${CMAKE_CURRENT_BINARY_DIR}")

# Skipped (pytest's "no tests ran" code) on machines without PyTorch.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_test(NAME export_test COMMAND ${Python3_EXECUTABLE} -m pytest -q
    ${CMAKE_CURRENT_SOURCE_DIR}/python/test_export.py)
  set_tests_properties(export_test PROPERTIES SKIP_RETURN_CODE 5)
endif()
add_unit_test(index_test)
add_unit_test(spirv_test)
add_unit_test(kernel_test)
add_unit_test(memory_plan_test)
