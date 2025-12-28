#include "App.h"
#include "ImguiRenderer.cpp"
#include "Renderer.cpp"

App::App() {}

App::~App() {}

void App::init(GLFWwindow* window) {
    m_window = window;

    m_renderer = std::make_unique<Renderer>();
    m_renderer->init();

    // Resize to actual window size
    int width, height;
    glfwGetFramebufferSize(window, &width, &height);
    m_renderer->resize(width, height);

    m_imgui = std::make_unique<ImguiRenderer>(window, m_renderer.get());
}

void App::update() {
    // Тут буде логіка оновлення сцени
}

void App::render() {
    m_renderer->renderCUDAFrame();

    m_imgui->newFrame();
    m_imgui->render();
}
void App::shutdown(){
    m_imgui->shutdown();
}
void App::cleanup(){
    m_renderer->cleanup();
}
