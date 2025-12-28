#pragma once
#include "Geometry.cpp"
#include "Shader.cpp"
#include <glad/glad.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

class Renderer {
  public:
    Renderer();
    ~Renderer();

    void init();
    void renderFrame();
    void resize(int width, int height);
    void cleanup();
    void initCudaInterop();
    void renderCUDAFrame();
    void setupScreenQuad();

    void destroyCudaInterop();
    GLuint getFramebuffer() const { return m_framebuffer; }
    GLuint getColorTexture() const { return m_colorTexture; }
    GLuint getCudaTexture() const { return m_cudaTexture; }

  private:
    void createFramebuffer();

    int m_width, m_height;
    GLuint m_framebuffer = 0;
    GLuint m_colorTexture = 0;
    GLuint m_depthTexture = 0;
    GLuint m_cudaTexture = 0;

    std::unique_ptr<Shader> m_screenShader;
    Mesh m_eventHorizon;    // чорна сфера
    Mesh m_accretionDisk;   // світний диск
    void createBlackHole();

    cudaGraphicsResource* m_cudaTextureResource = nullptr;
    GLuint quadVAO = 0, quadVBO = 0;
};