cmake_minimum_required(VERSION 3.16)
project(3DViewer)
set(CMAKE_CXX_STANDARD 20)

set(CMAKE_TOOLCHAIN_FILE "${CMAKE_SOURCE_DIR}/vcpkg/scripts/buildsystems/vcpkg.cmake" CACHE STRING "Vcpkg toolchain file")

find_package(OpenGL REQUIRED)

add_subdirectory(external/glfw)
find_package(glfw3 CONFIG REQUIRED)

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

add_executable(3DViewer src/main.cpp)

find_package(glad CONFIG REQUIRED)

add_subdirectory(external/glm)

file(COPY ${CMAKE_SOURCE_DIR}/assets/shaders/blackhole.frag DESTINATION ${CMAKE_BINARY_DIR})
file(COPY ${CMAKE_SOURCE_DIR}/assets/shaders/blackhole.vert DESTINATION ${CMAKE_BINARY_DIR})

target_link_libraries(3DViewer
        glfw
        imgui
        OpenGL::GL
        EnTT
        glad::glad
        glm::glm
)
