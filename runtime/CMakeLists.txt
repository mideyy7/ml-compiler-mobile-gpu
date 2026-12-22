find_package(Vulkan REQUIRED)

add_library(mlc_vulkan STATIC
  vulkan/buffer.cpp
  vulkan/commands.cpp
  vulkan/context.cpp
  vulkan/pipeline.cpp
)
target_include_directories(mlc_vulkan PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(mlc_vulkan PUBLIC Vulkan::Vulkan)

add_library(mlc_runtime STATIC
  model/bundle.cpp
  model/model.cpp
)
target_link_libraries(mlc_runtime PUBLIC mlc_vulkan mlc_support)

add_executable(device_check tools/device_check.cpp)
target_link_libraries(device_check PRIVATE mlc_vulkan)
embed_shader(device_check ${PROJECT_SOURCE_DIR}/shaders/device_check.comp)

add_executable(mlc_run tools/mlc_run.cpp)
target_link_libraries(mlc_run PRIVATE mlc_runtime)

add_executable(mlc_bench tools/mlc_bench.cpp)
target_link_libraries(mlc_bench PRIVATE mlc_runtime)

add_executable(gemma_generate tools/gemma_generate.cpp)
target_link_libraries(gemma_generate PRIVATE mlc_runtime)

add_executable(matmul_tune tools/matmul_tune.cpp)
target_link_libraries(matmul_tune PRIVATE mlc_runtime)

if(NOT ANDROID)
  add_test(NAME device_check COMMAND device_check --validate)
  if(APPLE)
    # Homebrew's validation layer manifest names its library without a path, so
    # point the dynamic linker at the folder the Vulkan loader came from.
    get_filename_component(vulkan_lib_dir ${Vulkan_LIBRARY} DIRECTORY)
    set_tests_properties(device_check PROPERTIES
      ENVIRONMENT "DYLD_FALLBACK_LIBRARY_PATH=${vulkan_lib_dir}")
  endif()
endif()
