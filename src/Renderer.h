#pragma once
#include "Geometry.h"
#include "Shader.h"
#include "Camera.h"
#include <glad/glad.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <glm/glm.hpp>
#include <memory>
#include "TextureSlots.h"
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

    // Disk texture mode
    bool isUsingDiskTexture() const { return m_useDiskTexture; }
    void setUseDiskTexture(bool use);
    void LoadTexture(const char* path, TextureSlot slot);

    // Background texture mode
    bool isUsingBackgroundTexture() const { return m_useBackgroundTexture; }
    void setUseBackgroundTexture(bool use);

    // TAA
    bool isTAAEnabled() const { return m_enableTAA; }
    void setEnableTAA(bool enable);

    // Disk temperature
    float getDiskTempMax() const { return m_diskTempMax; }
    void setDiskTempMax(float temp);

    // Exposure
    float getExposure() const { return m_exposure; }
    void setExposure(float exposure);

    // Black hole spin
    float getBlackholeSpin() const { return m_blackholeSpin; }
    void setBlackholeSpin(float spin);

    // Disk H/R
    float getDiskH0() const { return m_diskH0; }
    void setDiskH0(float h0);

    // Optically thick disk: density x100 + ACES tonemap (off = old translucent look)
    bool isOpticallyThick() const { return m_opticallyThick; }
    void setOpticallyThick(bool thick);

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
    bool m_useDiskTexture = true;
    bool m_useBackgroundTexture = true;
    bool m_diskTextureLoaded = false;
    bool m_enableTAA = false;
    float m_diskTempMax = 3840.0f;
    float m_exposure = 16.0f;  // x^4 flux profile: outer disk is dimmer, compensated by exposure
    float m_blackholeSpin = 0.9f;
    float m_diskH0 = 0.013f;
    bool m_opticallyThick = false;

    bool m_textureLoaded[tex_count] = {};

};
