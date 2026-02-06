#include "App.h"
#include "ImguiRenderer.h"
#include "Renderer.h"

// Global app pointer for GLFW callbacks
App* g_app = nullptr;

App::App() {}

App::~App() {}

void App::init(GLFWwindow* window) {
    m_window = window;
    g_app = this;

    m_renderer = std::make_unique<Renderer>();
    m_renderer->init();

    // Resize to actual window size
    int width, height;
    glfwGetFramebufferSize(window, &width, &height);
    m_renderer->resize(width, height);

    m_imgui = std::make_unique<ImguiRenderer>(window, m_renderer.get(), &m_cameraController);

    // Set initial camera position
    m_renderer->setCameraPosition(m_cameraController.getPosition());
    m_renderer->updateCamera();
}

void App::update() {
    // Process keyboard input for camera
    float dt = 1.0f / 60.0f;  // approximate delta time

    // W/S - zoom in/out
    if (m_keyW) m_cameraController.zoom(m_keyboardSpeed * dt * 0.1f);
    if (m_keyS) m_cameraController.zoom(-m_keyboardSpeed * dt * 0.1f);

    // A/D - rotate around target
    if (m_keyA) m_cameraController.rotate(-m_keyboardSpeed * dt, 0.0f);
    if (m_keyD) m_cameraController.rotate(m_keyboardSpeed * dt, 0.0f);

    // Update camera from controller
    m_renderer->setCameraPosition(m_cameraController.getPosition());
    m_renderer->setCameraTarget(m_cameraController.getTarget());
    m_renderer->updateCamera();
}

void App::render() {
    m_renderer->renderCUDAFrame();

    m_imgui->newFrame();
    m_imgui->render();
}

void App::shutdown() {
    m_imgui->shutdown();
}

void App::cleanup() {
    m_renderer->cleanup();
}

// ============================================
// Input handlers
// ============================================

void App::onMouseMove(double xpos, double ypos) {
    if (m_firstMouse) {
        m_lastMouseX = xpos;
        m_lastMouseY = ypos;
        m_firstMouse = false;
        return;
    }

    float deltaX = static_cast<float>(xpos - m_lastMouseX);
    float deltaY = static_cast<float>(ypos - m_lastMouseY);

    m_lastMouseX = xpos;
    m_lastMouseY = ypos;

    // Left mouse button: orbit rotation
    if (m_mouseLeftPressed) {
        m_cameraController.rotate(deltaX * m_mouseSensitivity,
                                   deltaY * m_mouseSensitivity);
    }
}

void App::onMouseButton(int button, int action) {
    if (button == GLFW_MOUSE_BUTTON_LEFT) {
        m_mouseLeftPressed = (action == GLFW_PRESS);
    }
    if (button == GLFW_MOUSE_BUTTON_RIGHT) {
        m_mouseRightPressed = (action == GLFW_PRESS);
    }
}

void App::onScroll(double yoffset) {
    m_cameraController.zoom(static_cast<float>(yoffset) * m_scrollSensitivity);
}

void App::onKey(int key, int action) {
    bool pressed = (action == GLFW_PRESS || action == GLFW_REPEAT);
    bool released = (action == GLFW_RELEASE);

    if (key == GLFW_KEY_W) m_keyW = pressed ? true : (released ? false : m_keyW);
    if (key == GLFW_KEY_S) m_keyS = pressed ? true : (released ? false : m_keyS);
    if (key == GLFW_KEY_A) m_keyA = pressed ? true : (released ? false : m_keyA);
    if (key == GLFW_KEY_D) m_keyD = pressed ? true : (released ? false : m_keyD);
}

void App::onResize(int width, int height) {
    m_renderer->resize(width, height);
}

bool App::isViewportHovered() const {
    return m_imgui && m_imgui->isViewportHovered();
}
