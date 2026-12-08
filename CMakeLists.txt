cmake_minimum_required(VERSION 3.16)
cmake_policy(SET CMP0104 NEW)
set(CMAKE_CUDA_ARCHITECTURES 75)

set(CMAKE_TOOLCHAIN_FILE "${CMAKE_SOURCE_DIR}/vcpkg/scripts/buildsystems/vcpkg.cmake" CACHE STRING "Vcpkg toolchain file")
project(3DViewer LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 20)



find_package(OpenGL REQUIRED)

find_package(glfw3 CONFIG REQUIRED)

find_package(CUDAToolkit REQUIRED)
find_package(Stb REQUIRED)

# Explicitly list source files (excluding standalone test files)
set(sources
        ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/App.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/Renderer.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/Shader.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/Geometry.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/ImguiRenderer.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/CameraController.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/stb_image_impl.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/AssetPath.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/src/Ray.cu
)
file(GLOB_RECURSE headers
        ${CMAKE_CURRENT_SOURCE_DIR}/include/*.cuh
        ${CMAKE_CURRENT_SOURCE_DIR}/include/*.h
        ${CMAKE_CURRENT_SOURCE_DIR}/src/*.h
)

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
add_executable(3DViewer
        ${sources}
        ${headers}
)
target_include_directories(3DViewer PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

set_target_properties(3DViewer PROPERTIES
        CUDA_ARCHITECTURES "75"
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

find_package(glad CONFIG REQUIRED)

add_subdirectory(external/glm)

target_include_directories(3DViewer PRIVATE ${Stb_INCLUDE_DIR})

target_link_libraries(3DViewer
        glfw
        imgui
        OpenGL::GL
        glad::glad
        glm::glm

        CUDA::cudart
)

# Copy shaders and textures next to the executable. Runs on every build, so shader edits are picked up.
# Visual Studio puts the exe into build/<Config>, single-config generators into build/.
get_property(multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(multi_config)
    set(asset_dir ${CMAKE_BINARY_DIR}/$<CONFIG>)
else()
    set(asset_dir ${CMAKE_BINARY_DIR})
endif()
add_custom_target(copy_assets
        COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/assets/shaders ${asset_dir}
        COMMAND ${CMAKE_COMMAND} -E copy_directory ${CMAKE_SOURCE_DIR}/assets/textures ${asset_dir}
)
add_dependencies(3DViewer copy_assets)

message(STATUS "CUDA include dirs: ${CUDAToolkit_INCLUDE_DIRS}")

# Unit tests for the CPU-side math (src/KerrMath.h)
option(BUILD_TESTS "Build unit tests" ON)
if(BUILD_TESTS)
    enable_testing()
    find_package(GTest CONFIG REQUIRED)
    add_executable(unit_tests tests/test_kerr_math.cpp)
    target_include_directories(unit_tests PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(unit_tests PRIVATE GTest::gtest GTest::gtest_main)
    include(GoogleTest)
    gtest_discover_tests(unit_tests)
endif()
