#pragma once
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <memory>
#include "CameraController.h"

class Renderer;
class ImguiRenderer;

class App {
  public:
    App();
    ~App();

    void init(GLFWwindow* window);
    void update();
    void render();
    void cleanup();
    void shutdown();

    // Input handlers (called from GLFW callbacks)
    void onMouseMove(double xpos, double ypos);
    void onMouseButton(int button, int action);
    void onScroll(double yoffset);
    void onKey(int key, int action);
    void onResize(int width, int height);

    bool isViewportHovered() const;

  private:
    GLFWwindow* m_window = nullptr;
    std::unique_ptr<Renderer> m_renderer;
    std::unique_ptr<ImguiRenderer> m_imgui;

    // Camera
    CameraController m_cameraController;

    // Input state
    bool m_mouseLeftPressed = false;
    bool m_mouseRightPressed = false;
    double m_lastMouseX = 0;
    double m_lastMouseY = 0;
    bool m_firstMouse = true;
    float m_mouseSensitivity = 0.3f;
    float m_scrollSensitivity = 1.0f;

    // Keyboard state
    bool m_keyW = false;
    bool m_keyS = false;
    bool m_keyA = false;
    bool m_keyD = false;
    float m_keyboardSpeed = 50.0f;  // degrees or units per second
};

// Global app pointer for GLFW callbacks
extern App* g_app;
