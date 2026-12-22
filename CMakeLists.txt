cmake_minimum_required(VERSION 3.22)
project(mlc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra -Wpedantic)
enable_testing()
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
include(EmbedShader)
include(EmbedTemplate)

add_subdirectory(support)
add_subdirectory(runtime)

# The compiler runs on the laptop only. Phones just get the runtime.
if(NOT ANDROID)
  add_subdirectory(compiler)
  add_subdirectory(tests)
endif()
