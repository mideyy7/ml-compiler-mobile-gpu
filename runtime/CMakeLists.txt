find_package(Vulkan REQUIRED)

add_library(mlc_vulkan STATIC
  vulkan/context.cpp
)
target_include_directories(mlc_vulkan PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(mlc_vulkan PUBLIC Vulkan::Vulkan)
