add_library(mlc_compiler STATIC
  codegen/index.cpp
  import/importer.cpp
  ir/graph.cpp
  ir/printer.cpp
  ir/shape.cpp
  ir/shape_inference.cpp
  ir/verifier.cpp
)
target_include_directories(mlc_compiler PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(mlc_compiler PUBLIC mlc_support)

add_executable(mlc tools/mlc.cpp)
target_link_libraries(mlc PRIVATE mlc_compiler)
