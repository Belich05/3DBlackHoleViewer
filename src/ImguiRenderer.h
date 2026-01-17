#pragma once
#include <glad/glad.h>
#include <GLFW/glfw3.h>

class Renderer;

class ImguiRenderer {
  public:
    ImguiRenderer(GLFWwindow* window, Renderer* renderer);
    ~ImguiRenderer();

    void newFrame();
    void render();
    void shutdown();

    bool isViewportHovered() const { return m_viewportHovered; }

  private:
    GLFWwindow* m_window;
    Renderer* m_renderer;
    bool m_viewportHovered = false;
};