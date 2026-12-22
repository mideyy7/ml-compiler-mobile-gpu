find_path(SHADERC_INCLUDE_DIR shaderc/shaderc.hpp REQUIRED)
find_library(SHADERC_LIBRARY shaderc_shared REQUIRED)

add_library(mlc_compiler STATIC
  bundle/writer.cpp
  codegen/index.cpp
  codegen/kernel.cpp
  codegen/spirv.cpp
  import/importer.cpp
  ir/graph.cpp
  ir/printer.cpp
  ir/shape.cpp
  ir/shape_inference.cpp
  ir/verifier.cpp
  passes/fusion.cpp
  passes/memory_plan.cpp
)
target_include_directories(mlc_compiler PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(mlc_compiler SYSTEM PRIVATE ${SHADERC_INCLUDE_DIR})
target_link_libraries(mlc_compiler PUBLIC mlc_support PRIVATE ${SHADERC_LIBRARY})
foreach(template elementwise matmul matmul_tiled rmsnorm rope softmax)
  embed_template(mlc_compiler ${PROJECT_SOURCE_DIR}/shaders/${template}.glsl)
endforeach()

add_executable(mlc tools/mlc.cpp)
target_link_libraries(mlc PRIVATE mlc_compiler)

add_executable(matmul_sweep tools/matmul_sweep.cpp)
target_link_libraries(matmul_sweep PRIVATE mlc_compiler)
