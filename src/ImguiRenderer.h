#pragma once
#include <GLFW/glfw3.h>

class Renderer;

class ImguiRenderer {
  public:
    ImguiRenderer(GLFWwindow* window, Renderer* renderer);
    ~ImguiRenderer();

    void newFrame();
    void render();
    void shutdown();

  private:
    GLFWwindow* m_window;
    Renderer* m_renderer;
};