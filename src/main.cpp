#include <iostream>
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include <entt/entt.hpp>

#include "App.h"

// Ask Optimus/PowerXpress for the discrete GPU. Otherwise the GL context lands on the
// integrated GPU and CUDA-GL interop fails (cudaGLGetDevices -> cudaErrorOperatingSystem).
#ifdef _WIN32
extern "C" {
    __declspec(dllexport) unsigned long NvOptimusEnablement = 0x00000001;
    __declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}
#endif

// GLFW Callbacks - forward to ImGui first, then to App
void mouseCallback(GLFWwindow* window, double xpos, double ypos) {
    ImGui_ImplGlfw_CursorPosCallback(window, xpos, ypos);

    // camera input only over the viewport
    if (g_app) {
        if (g_app->isViewportHovered() || !ImGui::GetIO().WantCaptureMouse) {
            g_app->onMouseMove(xpos, ypos);
        }
    }
}

void mouseButtonCallback(GLFWwindow* window, int button, int action, int mods) {
    ImGui_ImplGlfw_MouseButtonCallback(window, button, action, mods);

    if (g_app) {
        if (g_app->isViewportHovered() || !ImGui::GetIO().WantCaptureMouse) {
            g_app->onMouseButton(button, action);
        }
    }
}

void scrollCallback(GLFWwindow* window, double xoffset, double yoffset) {
    ImGui_ImplGlfw_ScrollCallback(window, xoffset, yoffset);

    if (g_app) {
        if (g_app->isViewportHovered() || !ImGui::GetIO().WantCaptureMouse) {
            g_app->onScroll(yoffset);
        }
    }
}

void keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods) {
    ImGui_ImplGlfw_KeyCallback(window, key, scancode, action, mods);

    ImGuiIO& io = ImGui::GetIO();
    if (io.WantCaptureKeyboard) return;

    if (g_app) g_app->onKey(key, action);
}

void framebufferSizeCallback(GLFWwindow* window, int width, int height) {
    if (g_app && width > 0 && height > 0) {
        g_app->onResize(width, height);
    }
}

int main() {
    if (!glfwInit()) {
        std::cout << "GLFW init failed" << std::endl;
        return -1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(1280, 720, "3D Viewer", nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create window" << std::endl;
        glfwTerminate();
        return -1;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(1); // VSync

    // Initialize GLAD
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
        std::cerr << "Failed to initialize GLAD" << std::endl;
        return -1;
    }

    std::cout << "OpenGL " << glGetString(GL_VERSION) << std::endl;
    std::cout << "Vendor: " << glGetString(GL_VENDOR)
              << " | Renderer: " << glGetString(GL_RENDERER) << std::endl;

    App app;
    app.init(window);

    // Register GLFW callbacks AFTER App init (so ImGui is ready)
    glfwSetCursorPosCallback(window, mouseCallback);
    glfwSetMouseButtonCallback(window, mouseButtonCallback);
    glfwSetScrollCallback(window, scrollCallback);
    glfwSetKeyCallback(window, keyCallback);
    glfwSetFramebufferSizeCallback(window, framebufferSizeCallback);

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        app.update();
        app.render();

        glfwSwapBuffers(window);
    }
    app.cleanup();
    glfwTerminate();
    return 0;
}
