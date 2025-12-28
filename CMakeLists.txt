cmake_minimum_required(VERSION 3.16)
cmake_policy(SET CMP0104 NEW)
set(CMAKE_CUDA_ARCHITECTURES 61 75)

set(CMAKE_TOOLCHAIN_FILE "${CMAKE_SOURCE_DIR}/vcpkg/scripts/buildsystems/vcpkg.cmake" CACHE STRING "Vcpkg toolchain file")

project(3DViewer LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 20)



find_package(OpenGL REQUIRED)

find_package(glfw3 CONFIG REQUIRED)

find_package(CUDAToolkit REQUIRED)

file(GLOB_RECURSE sources
        ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu
)
file(GLOB_RECURSE headers
        ${CMAKE_CURRENT_SOURCE_DIR}/include/*.cuh
        ${CMAKE_CURRENT_SOURCE_DIR}/include/*.h
)

add_subdirectory(external/entt)

add_library(imgui
        external/imgui/imgui.cpp
        external/imgui/imgui_draw.cpp
        external/imgui/imgui_tables.cpp
        external/imgui/imgui_widgets.cpp
        external/imgui/backends/imgui_impl_glfw.cpp
        external/imgui/backends/imgui_impl_opengl3.cpp
)


target_include_directories(imgui PUBLIC
        external/imgui
        external/imgui/backends
        ${CMAKE_SOURCE_DIR}/external/glfw/include
)

add_library(my_cuda_lib STATIC
        ${sources}
        ${headers}
)

target_include_directories(my_cuda_lib PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CUDAToolkit_INCLUDE_DIRS}  # <- NVCC підхопить cuda_runtime.h
)

set_target_properties(my_cuda_lib PROPERTIES
        CUDA_ARCHITECTURES "75"
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

add_executable(3DViewer
        src/main.cpp
        src/Ray.cu)
set_source_files_properties(src/Ray.cu PROPERTIES LANGUAGE CUDA)

find_package(glad CONFIG REQUIRED)

add_subdirectory(external/glm)

target_link_libraries(3DViewer
        glfw
        imgui
        OpenGL::GL
        EnTT
        glad::glad
        glm::glm

        CUDA::cudart
)

add_custom_command(TARGET 3DViewer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_SOURCE_DIR}/assets/shaders/blackhole.frag
        ${CMAKE_SOURCE_DIR}/assets/shaders/screen.frag

        ${CMAKE_BINARY_DIR}
)
add_custom_command(TARGET 3DViewer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_SOURCE_DIR}/assets/shaders/blackhole.vert
        ${CMAKE_SOURCE_DIR}/assets/shaders/screen.vert

        ${CMAKE_BINARY_DIR}
)
add_custom_command(
        OUTPUT ${CMAKE_BINARY_DIR}/screen.frag ${CMAKE_BINARY_DIR}/screen.vert
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_SOURCE_DIR}/assets/shaders/screen.frag
        ${CMAKE_SOURCE_DIR}/assets/shaders/screen.vert
        ${CMAKE_BINARY_DIR}
        DEPENDS
        ${CMAKE_SOURCE_DIR}/assets/shaders/screen.frag
        ${CMAKE_SOURCE_DIR}/assets/shaders/screen.vert
)
add_custom_target(copy_shaders ALL DEPENDS
        ${CMAKE_BINARY_DIR}/screen.frag
        ${CMAKE_BINARY_DIR}/screen.vert
)
add_dependencies(3DViewer copy_shaders)

message(STATUS "CUDA include dirs: ${CUDAToolkit_INCLUDE_DIRS}")
