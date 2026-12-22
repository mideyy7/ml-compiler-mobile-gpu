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
add_unit_test(stats_test)
add_unit_test(importer_test)
add_unit_test(index_test)
add_unit_test(spirv_test)
add_unit_test(kernel_test)
add_unit_test(memory_plan_test)
add_unit_test(fusion_test)
add_unit_test(digit_mlp_test)
foreach(test fusion_test digit_mlp_test)
  target_compile_definitions(${test} PRIVATE MLC_MODELS_DIR="${PROJECT_SOURCE_DIR}/models")
endforeach()

# Compiles a model and loads the result, so writer and loader cannot drift apart.
add_unit_test(bundle_test)
target_link_libraries(bundle_test PRIVATE mlc_runtime)
target_compile_definitions(bundle_test PRIVATE MLC_MODELS_DIR="${PROJECT_SOURCE_DIR}/models"
  MLC_TEMPORARY_DIR="${CMAKE_CURRENT_BINARY_DIR}")

# A test file that is not listed above would silently never run.
file(GLOB test_files RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} CONFIGURE_DEPENDS *_test.cpp)
foreach(file ${test_files})
  string(REPLACE ".cpp" "" name ${file})
  if(NOT TARGET ${name})
    message(FATAL_ERROR "tests/${file} is not registered in tests/CMakeLists.txt")
  endif()
endforeach()

# Homebrew's validation layer needs help finding its library, as in runtime/.
get_filename_component(vulkan_lib_dir ${Vulkan_LIBRARY} DIRECTORY)
set(gpu_environment "DYLD_FALLBACK_LIBRARY_PATH=${vulkan_lib_dir}")

# The milestone 2 check: the trained MLP gives PyTorch's answers.
set(digit_mlp ${PROJECT_SOURCE_DIR}/models/digit_mlp)
foreach(config none fusion memory both)
  set(bundle ${CMAKE_CURRENT_BINARY_DIR}/digit_mlp_${config})
  set(passes_none "")
  set(passes_fusion --fusion)
  set(passes_memory --memory)
  set(passes_both --fusion --memory)
  add_test(NAME digit_mlp_compile_${config}
    COMMAND mlc compile ${digit_mlp} ${bundle} ${passes_${config}})
  add_test(NAME digit_mlp_matches_pytorch_${config} COMMAND mlc_run ${bundle}
    ${digit_mlp}/inputs.bin ${digit_mlp}/expected.bin --validate)
  set_tests_properties(digit_mlp_compile_${config} PROPERTIES FIXTURES_SETUP digit_mlp_${config})
  set_tests_properties(digit_mlp_matches_pytorch_${config} PROPERTIES
    FIXTURES_REQUIRED digit_mlp_${config} ENVIRONMENT "${gpu_environment}")
endforeach()

# Only checks that the benchmark works. Two runs say nothing about speed.
add_test(NAME benchmark_runs COMMAND mlc_bench
  ${CMAKE_CURRENT_BINARY_DIR}/digit_mlp_none --config none --warmup 0 --runs 2
  --csv ${CMAKE_CURRENT_BINARY_DIR}/bench_runs.csv --ops-csv ${CMAKE_CURRENT_BINARY_DIR}/bench_ops.csv)
set_tests_properties(benchmark_runs PROPERTIES FIXTURES_REQUIRED digit_mlp_none)

# Skipped (pytest's "no tests ran" code) on machines without PyTorch.
find_package(Python3 COMPONENTS Interpreter)
function(add_python_test name file)
  add_test(NAME ${name} COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider
    ${CMAKE_CURRENT_SOURCE_DIR}/python/${file}.py ${ARGN})
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 5 ENVIRONMENT
    "VULKAN_LIB_DIR=${vulkan_lib_dir};MLC=$<TARGET_FILE:mlc>;MLC_RUN=$<TARGET_FILE:mlc_run>")
endfunction()
if(Python3_FOUND)
  add_python_test(export_test test_export)
  add_python_test(operations_test test_operations)
  add_python_test(random_graphs_test test_random_graphs)
endif()
