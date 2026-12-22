find_program(GLSLC glslc REQUIRED)

# Compiles a GLSL shader to SPIR-V and embeds it in `target` as a list of words,
# available as #include "<name>.spv.inc".
function(embed_shader target source)
  get_filename_component(name ${source} NAME_WE)
  set(out_dir ${CMAKE_CURRENT_BINARY_DIR}/shaders)
  set(out ${out_dir}/${name}.spv.inc)
  file(MAKE_DIRECTORY ${out_dir})
  add_custom_command(
    OUTPUT ${out}
    COMMAND ${GLSLC} --target-env=vulkan1.0 -O -mfmt=num ${source} -o ${out}
    DEPENDS ${source}
    VERBATIM)
  target_sources(${target} PRIVATE ${out})
  target_include_directories(${target} PRIVATE ${out_dir})
endfunction()
