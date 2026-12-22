# Code that both the compiler and the runtime use.
add_library(mlc_support STATIC
  compare.cpp
  json.cpp
  stats.cpp
)
target_include_directories(mlc_support PUBLIC ${PROJECT_SOURCE_DIR})
