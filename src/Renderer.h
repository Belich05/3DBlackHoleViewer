#pragma once
#include <glad/glad.h>
#include "Geometry.cpp"
#include "Shader.cpp"

class Renderer {
  public:
    Renderer();
    ~Renderer();

    void init();
    void renderFrame();
    void resize(int width, int height);
    void cleanup();

    GLuint getFramebuffer() const { return m_framebuffer; }
    GLuint getColorTexture() const { return m_colorTexture; }

  private:
    void createFramebuffer();

    int m_width, m_height;
    GLuint m_framebuffer = 0;
    GLuint m_colorTexture = 0;
    GLuint m_depthTexture = 0;

    std::unique_ptr<Shader> m_blackholeShader;
    Mesh m_eventHorizon;    // чорна сфера
    Mesh m_accretionDisk;   // світний диск
    void createBlackHole();
};