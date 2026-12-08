#include "Renderer.h"
#include <glm/gtc/matrix_transform.hpp>
#include <iostream>
#include <cuda_gl_interop.h>
#include <stb_image.h>
#include "AssetPath.h"
// Declarations from Ray.cu
extern "C" void launchCudaRender(
    cudaSurfaceObject_t surface,
    int width,
    int height,
    const Camera& camera
);
extern "C" void initDiskTexture(const unsigned char* data, int width, int height);
extern "C" void setUseDiskTexture(int useTexture);
extern "C" void setUseBackgroundTexture(int useTexture);
extern "C" void setEnableTAA(int enable);
extern "C" void setDiskTempMax(float temp);
extern "C" void setExposure(float exposure);
extern "C" void setBlackholeSpin(float spin);
extern "C" void setDiskH0(float h0);
extern "C" void setDensityScale(float s);
extern "C" void setTonemap(int enable);
extern "C" void setDiskOuter(float r);
extern "C" void setFixedAccretionRate(int enable);
extern "C" cudaTextureObject_t initTexture(const unsigned char* data, int width, int height, TextureSlot texSlot);
Renderer::Renderer()
    : m_width(800)
    , m_height(600)
{
}


Renderer::~Renderer()
{
    if (m_framebuffer)
        glDeleteFramebuffers(1, &m_framebuffer);
    if (m_colorTexture)
        glDeleteTextures(1, &m_colorTexture);
    if (m_depthTexture)
        glDeleteTextures(1, &m_depthTexture);
}
void Renderer::setupScreenQuad()
{
    // quad VAO/VBO
    float quadVertices[] = {
        // positions   // uv
        -1.0f,  1.0f,  0.0f, 1.0f,
        -1.0f, -1.0f,  0.0f, 0.0f,
        1.0f, -1.0f,  1.0f, 0.0f,

        -1.0f,  1.0f,  0.0f, 1.0f,
        1.0f, -1.0f,  1.0f, 0.0f,
        1.0f,  1.0f,  1.0f, 1.0f
    };

    glGenVertexArrays(1, &quadVAO);
    glGenBuffers(1, &quadVBO);

    glBindVertexArray(quadVAO);
    glBindBuffer(GL_ARRAY_BUFFER, quadVBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(quadVertices), quadVertices, GL_STATIC_DRAW);

    glEnableVertexAttribArray(0); // aPos
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);

    glEnableVertexAttribArray(1); // aTexCoords
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));

    glBindVertexArray(0);

    m_screenShader = std::make_unique<Shader>(assetPath("screen.vert"), assetPath("screen.frag"));
}

void Renderer::init() {
    // OpenGL context check
    std::cout << "OpenGL version in renderer: " << glGetString(GL_VERSION) << std::endl;

    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
    glClearColor(0.05f, 0.05f, 0.1f, 1.0f);


    createFramebuffer();
    createBlackHole();

    // check after creating geometry
    std::cout << "Event horizon VAO: " << m_eventHorizon.VAO << std::endl;
    std::cout << "Accretion disk VAO: " << m_accretionDisk.VAO << std::endl;


    setupScreenQuad();

    m_screenShader->use();
    m_screenShader->setInt("screenTexture", 0);

    // check the shader program
    std::cout << "Shader program ID: " << m_screenShader->m_program << std::endl;
    initCudaInterop();

    // Load disk texture (optional, won't fail if file missing)

    LoadTexture(assetPath("accretion_disk.png").c_str(), tex_disk);
    LoadTexture(assetPath("space_texture.jpg").c_str(), tex_background);

    // Sync initial settings to CUDA
    ::setUseDiskTexture(m_useDiskTexture ? 1 : 0);
    ::setUseBackgroundTexture(m_useBackgroundTexture ? 1 : 0);
    ::setEnableTAA(m_enableTAA ? 1 : 0);
    ::setDiskTempMax(m_diskTempMax);
    ::setExposure(m_exposure);
    ::setBlackholeSpin(m_blackholeSpin);
    ::setDiskH0(m_diskH0);
    ::setDensityScale(m_opticallyThick ? 100.0f : 1.0f);
    ::setTonemap(m_opticallyThick ? 1 : 0);
    ::setDiskOuter(m_opticallyThick ? 100.0f : 25.0f);
    ::setFixedAccretionRate(m_opticallyThick ? 1 : 0);

    // Initialize camera
    updateCamera();

    std::cout << "Renderer initialized" << std::endl;
}

void Renderer::initCudaInterop()
{
    unsigned int cudaDeviceCount = 0;
    int cudaDevices[1];
    cudaError_t device_count_err = cudaGLGetDevices(&cudaDeviceCount, cudaDevices, 1,
                                       cudaGLDeviceListAll);
    if (device_count_err != cudaSuccess || cudaDeviceCount == 0) {
        std::cerr << "cudaGLGetDevices failed: " << cudaGetErrorString(device_count_err) << std::endl;
        return;
    }
    cudaSetDevice(cudaDevices[0]);

    // Create texture (RGBA8) for CUDA surface writes
    glGenTextures(1, &m_cudaTexture);
    glBindTexture(GL_TEXTURE_2D, m_cudaTexture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, m_width, m_height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glBindTexture(GL_TEXTURE_2D, 0);

    // Register texture with CUDA for surface write access
    cudaError_t err = cudaGraphicsGLRegisterImage(
        &m_cudaTextureResource,
        m_cudaTexture,
        GL_TEXTURE_2D,
        cudaGraphicsRegisterFlagsSurfaceLoadStore
    );
    if (err != cudaSuccess) {
        std::cerr << "cudaGraphicsGLRegisterImage failed: " << cudaGetErrorString(err) << std::endl;
        m_cudaTextureResource = nullptr;
    }
}

void Renderer::createBlackHole()
{
    // event horizon: black sphere of radius 1
    m_eventHorizon = GeometryGenerator::createSphere(1.0f, 32, 16);

    // accretion disk: ring around the black hole
}

// Camera methods

void Renderer::setCameraPosition(const glm::vec3& pos) {
    m_cameraPos = pos;
    updateCamera();
}

void Renderer::setCameraTarget(const glm::vec3& target) {
    m_cameraTarget = target;
    updateCamera();
}

void Renderer::updateCamera() {
    glm::vec3 forward = glm::normalize(m_cameraTarget - m_cameraPos);
    glm::vec3 worldUp = glm::vec3(0.0f, 1.0f, 0.0f);
    glm::vec3 right = glm::normalize(glm::cross(forward, worldUp));
    glm::vec3 up = glm::normalize(glm::cross(right, forward));

    m_camera.position = make_float3(m_cameraPos.x, m_cameraPos.y, m_cameraPos.z);
    m_camera.forward = make_float3(forward.x, forward.y, forward.z);
    m_camera.right = make_float3(right.x, right.y, right.z);
    m_camera.up = make_float3(up.x, up.y, up.z);
    m_camera.fov = glm::radians(60.0f);
    m_camera.aspectRatio = (float)m_width / (float)m_height;
}

// CUDA rendering

void Renderer::renderCUDAFrame()
{
    if (!m_renderEnabled) return;

    if (m_cudaTextureResource) {
        // 1) Map the texture resource
        cudaError_t cerr = cudaGraphicsMapResources(1, &m_cudaTextureResource, 0);
        if (cerr != cudaSuccess) {
            std::cerr << "cudaGraphicsMapResources failed: " << cudaGetErrorString(cerr) << std::endl;
            return;
        }

        // 2) Get the mapped array from the texture
        cudaArray_t cudaArray = nullptr;
        cerr = cudaGraphicsSubResourceGetMappedArray(&cudaArray, m_cudaTextureResource, 0, 0);
        if (cerr != cudaSuccess || cudaArray == nullptr) {
            std::cerr << "cudaGraphicsSubResourceGetMappedArray failed: " << cudaGetErrorString(cerr) << std::endl;
            cudaGraphicsUnmapResources(1, &m_cudaTextureResource, 0);
            return;
        }

        // 3) Create a surface object from the array
        cudaResourceDesc resDesc = {};
        resDesc.resType = cudaResourceTypeArray;
        resDesc.res.array.array = cudaArray;

        cudaSurfaceObject_t surfaceObj = 0;
        cerr = cudaCreateSurfaceObject(&surfaceObj, &resDesc);
        if (cerr != cudaSuccess) {
            std::cerr << "cudaCreateSurfaceObject failed: " << cudaGetErrorString(cerr) << std::endl;
            cudaGraphicsUnmapResources(1, &m_cudaTextureResource, 0);
            return;
        }

        // 4) Launch the CUDA kernel writing to the surface
        launchCudaRender(surfaceObj, m_width, m_height, m_camera);

        // 5) Synchronize
        cerr = cudaDeviceSynchronize();
        if (cerr != cudaSuccess) {
            std::cerr << "cudaDeviceSynchronize failed: " << cudaGetErrorString(cerr) << std::endl;
        }

        // 6) Destroy the surface object
        cudaDestroySurfaceObject(surfaceObj);

        // 7) Unmap the resource - texture is now updated
        cerr = cudaGraphicsUnmapResources(1, &m_cudaTextureResource, 0);
        if (cerr != cudaSuccess) {
            std::cerr << "cudaGraphicsUnmapResources failed: " << cudaGetErrorString(cerr) << std::endl;
        }

        // 8) Draw fullscreen quad with the updated texture (no PBO copy needed!)
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, m_width, m_height);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        m_screenShader->use();

        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, m_cudaTexture);
        m_screenShader->setInt("screenTexture", 0);

        glBindVertexArray(quadVAO);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        glBindVertexArray(0);
        glEnable(GL_DEPTH_TEST);
    }
}
void Renderer::renderFrame()
{
    glBindFramebuffer(GL_FRAMEBUFFER, m_framebuffer);
    glViewport(0, 0, m_width, m_height);
    glClearColor(0.05f, 0.05f, 0.1f, 1.0f);

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    m_screenShader->use();

    // matrices for the 3D view
    glm::mat4 model      = glm::mat4(1.0f);
    glm::mat4 view       = glm::lookAt(glm::vec3(8, 4, 8), // camera position
                                 glm::vec3(0, 0, 0), // look at the center
                                 glm::vec3(0, 1, 0)  // up vector
    );
    glm::mat4 projection = glm::perspective(glm::radians(45.0f),
                                            (float)m_width / m_height, 0.1f, 100.0f);
    glm::mat4 mvp        = projection * view * model;

    // event horizon (black sphere)
    m_screenShader->setMat4("mvp", mvp);
    m_screenShader->setMat4("model", model);

    m_screenShader->setVec3("objectColor", glm::vec3(1.0f, 1.0f, 1.0f));
    m_screenShader->setBool("isEventHorizon", true);

    glBindVertexArray(m_eventHorizon.VAO);
    glDrawElements(GL_TRIANGLES, m_eventHorizon.indexCount, GL_UNSIGNED_INT, 0);

    // accretion disk
    m_screenShader->setBool("isEventHorizon", false);
    m_screenShader->setVec3("objectColor", glm::vec3(1.0f, 0.8f, 0.4f));

    glBindVertexArray(m_accretionDisk.VAO);
    glDrawElements(GL_TRIANGLES, m_accretionDisk.indexCount, GL_UNSIGNED_INT, 0);

    glBindVertexArray(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void Renderer::createFramebuffer()
{
    glGenFramebuffers(1, &m_framebuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, m_framebuffer);

    // color texture
    glGenTextures(1, &m_colorTexture);
    glBindTexture(GL_TEXTURE_2D, m_colorTexture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, m_width, m_height, 0, GL_RGB, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_colorTexture, 0);

    // depth texture
    glGenTextures(1, &m_depthTexture);
    glBindTexture(GL_TEXTURE_2D, m_depthTexture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, m_width, m_height, 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, m_depthTexture, 0);

    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
    {
        std::cerr << "Framebuffer not complete!" << std::endl;
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

void Renderer::resize(int width, int height)
{
    m_width  = width;
    m_height = height;

    if (m_framebuffer)
    {
        glDeleteFramebuffers(1, &m_framebuffer);
        glDeleteTextures(1, &m_colorTexture);
        glDeleteTextures(1, &m_depthTexture);
        m_framebuffer  = 0;
        m_colorTexture = 0;
        m_depthTexture = 0;
    }
    createFramebuffer();
    destroyCudaInterop();
    initCudaInterop();

    // Update camera aspect ratio
    updateCamera();
}

void Renderer::destroyCudaInterop()
{
    if (m_cudaTextureResource) {
        cudaGraphicsUnregisterResource(m_cudaTextureResource);
        m_cudaTextureResource = nullptr;
    }
    if (m_cudaTexture) {
        glDeleteTextures(1, &m_cudaTexture);
        m_cudaTexture = 0;
    }
}

void Renderer::LoadTexture(const char* path, TextureSlot slot) {
    if (m_textureLoaded[slot]) return;

    int w, h, channels;
    unsigned char* data = stbi_load(path, &w, &h, &channels, 4); // Force RGBA
    if (!data) {
        std::cerr << "Failed to load disk texture: " << path << std::endl;
        return;
    }

    std::cout << "Loaded disk texture: " << w << "x" << h << " from " << path << std::endl;
    initTexture(data, w, h, slot);
    stbi_image_free(data);
    m_textureLoaded[slot] = true;
}

void Renderer::setUseDiskTexture(bool use) {
    m_useDiskTexture = use;
    ::setUseDiskTexture(use ? 1 : 0);
}

void Renderer::setUseBackgroundTexture(bool use) {
    m_useBackgroundTexture = use;
    ::setUseBackgroundTexture(use ? 1 : 0);
}

void Renderer::setEnableTAA(bool enable) {
    m_enableTAA = enable;
    ::setEnableTAA(enable ? 1 : 0);
}

void Renderer::setDiskTempMax(float temp) {
    m_diskTempMax = temp;
    ::setDiskTempMax(temp);
}

void Renderer::setExposure(float exposure) {
    m_exposure = exposure;
    ::setExposure(exposure);
}

void Renderer::setBlackholeSpin(float spin) {
    m_blackholeSpin = spin;
    ::setBlackholeSpin(spin);
}

void Renderer::setDiskH0(float h0) {
    m_diskH0 = h0;
    ::setDiskH0(h0);
}

void Renderer::setOpticallyThick(bool thick) {
    m_opticallyThick = thick;
    ::setDensityScale(thick ? 100.0f : 1.0f);
    ::setTonemap(thick ? 1 : 0);
    // the thick (realistic) disk continues past the texture and cools down naturally;
    // the art disk stays finite
    ::setDiskOuter(thick ? 100.0f : 25.0f);
    ::setFixedAccretionRate(thick ? 1 : 0);
    // at an exposure that shows the disk, starlight is far too faint to register
    setUseBackgroundTexture(!thick);
    // the thick disk is brighter (I -> S instead of S*tau), so it needs a different exposure
    setExposure(thick ? 4.0f : 40.0f);
}

void Renderer::cleanup(){
    destroyCudaInterop();
    m_eventHorizon.cleanup();
    m_accretionDisk.cleanup();
    if (m_framebuffer)
        glDeleteFramebuffers(1, &m_framebuffer);
    if (m_colorTexture)
        glDeleteTextures(1, &m_colorTexture);
    if (m_depthTexture)
        glDeleteTextures(1, &m_depthTexture);

}
