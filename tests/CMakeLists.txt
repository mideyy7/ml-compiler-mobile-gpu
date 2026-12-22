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

# The trained models give PyTorch's answers with every combination of passes.
set(passes_none "")
set(passes_fusion --fusion)
set(passes_memory --memory)
set(passes_both --fusion --memory)
foreach(model digit_mlp digit_vit)
  set(source ${PROJECT_SOURCE_DIR}/models/${model})
  foreach(config none fusion memory both)
    set(case ${model}_${config})
    set(bundle ${CMAKE_CURRENT_BINARY_DIR}/${case})
    add_test(NAME ${case}_compile COMMAND mlc compile ${source} ${bundle} ${passes_${config}})
    add_test(NAME ${case}_matches_pytorch COMMAND mlc_run ${bundle}
      ${source}/inputs.bin ${source}/expected.bin --validate)
    set_tests_properties(${case}_compile PROPERTIES FIXTURES_SETUP ${case})
    set_tests_properties(${case}_matches_pytorch PROPERTIES
      FIXTURES_REQUIRED ${case} ENVIRONMENT "${gpu_environment}")
  endforeach()
endforeach()

# Only checks that the benchmark works. Two runs say nothing about speed.
add_test(NAME benchmark_runs COMMAND mlc_bench
  ${CMAKE_CURRENT_BINARY_DIR}/digit_mlp_none --config none --warmup 0 --runs 2
  --csv ${CMAKE_CURRENT_BINARY_DIR}/bench_runs.csv --ops-csv ${CMAKE_CURRENT_BINARY_DIR}/bench_ops.csv)
set_tests_properties(benchmark_runs PROPERTIES FIXTURES_REQUIRED digit_mlp_none)

# The tools that compare MatMul tilings, on a small matrix.
add_test(NAME matmul_sweep_writes COMMAND matmul_sweep ${CMAKE_CURRENT_BINARY_DIR}/sweep
  2x24x32x20 bf16 1x4@8x8 4x8@4x4 8x4@16x8)
add_test(NAME matmul_sweep_runs COMMAND matmul_tune ${CMAKE_CURRENT_BINARY_DIR}/sweep
  --csv ${CMAKE_CURRENT_BINARY_DIR}/sweep.csv --runs 1)
set_tests_properties(matmul_sweep_writes PROPERTIES FIXTURES_SETUP sweep)
set_tests_properties(matmul_sweep_runs PROPERTIES FIXTURES_REQUIRED sweep)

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
  add_python_test(gemma_test test_gemma)
endif()
