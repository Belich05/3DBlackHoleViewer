#pragma once
#include <glad/glad.h>
#include <GLFW/glfw3.h>

class Renderer;
class CameraController;

class ImguiRenderer {
  public:
    ImguiRenderer(GLFWwindow* window, Renderer* renderer, CameraController* cameraController);
    ~ImguiRenderer();

    void newFrame();
    void render();
    void shutdown();

    bool isViewportHovered() const { return m_viewportHovered; }

  private:
    GLFWwindow* m_window;
    Renderer* m_renderer;
    CameraController* m_cameraController;
    bool m_viewportHovered = false;
};