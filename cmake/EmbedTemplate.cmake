# Embeds a GLSL template in `target` as a string literal, available as
# #include "<name>.glsl.inc". Editing the template triggers a rebuild.
function(embed_template target source)
  get_filename_component(name ${source} NAME_WE)
  set(out_dir ${CMAKE_CURRENT_BINARY_DIR}/templates)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${source})
  file(READ ${source} text)
  file(CONFIGURE OUTPUT ${out_dir}/${name}.glsl.inc CONTENT "R\"GLSL(${text})GLSL\"\n" @ONLY)
  target_include_directories(${target} PRIVATE ${out_dir})
endfunction()
