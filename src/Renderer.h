#pragma once
#include "Geometry.h"
#include "Shader.h"
#include "Camera.h"
#include <glad/glad.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <glm/glm.hpp>
#include <memory>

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

    // Camera control
    void setCameraPosition(const glm::vec3& pos);
    void setCameraTarget(const glm::vec3& target);
    void updateCamera();
    Camera& getCamera() { return m_camera; }

    // Render control
    bool isRenderEnabled() const { return m_renderEnabled; }
    void setRenderEnabled(bool enabled) { m_renderEnabled = enabled; }

  private:
    void createFramebuffer();

    int m_width, m_height;
    GLuint m_framebuffer = 0;
    GLuint m_colorTexture = 0;
    GLuint m_depthTexture = 0;
    GLuint m_cudaTexture = 0;

    std::unique_ptr<Shader> m_screenShader;
    Mesh m_eventHorizon;
    Mesh m_accretionDisk;
    void createBlackHole();

    cudaGraphicsResource* m_cudaTextureResource = nullptr;
    GLuint quadVAO = 0, quadVBO = 0;

    // Camera
    Camera m_camera;
    glm::vec3 m_cameraPos = glm::vec3(8.0f, 4.0f, 8.0f);
    glm::vec3 m_cameraTarget = glm::vec3(0.0f, 0.0f, 0.0f);

    // Render control
    bool m_renderEnabled = true;
};
