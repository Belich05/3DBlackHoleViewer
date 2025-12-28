#pragma once
#include "GLFW/glfw3.h"
#include <memory>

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

  private:
    GLFWwindow* m_window = nullptr;
    std::unique_ptr<Renderer> m_renderer;
    std::unique_ptr<ImguiRenderer> m_imgui;
};