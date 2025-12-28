#include "Renderer.h"
#include <glm/gtc/matrix_transform.hpp>
#include <iostream>
#include <cuda_gl_interop.h>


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

    // screen shader - load from source folder for hot-reload
    m_screenShader = std::make_unique<Shader>("../assets/shaders/screen.vert", "../assets/shaders/screen.frag");
}

void Renderer::init() {
    // Перевірка OpenGL контексту
    std::cout << "OpenGL version in renderer: " << glGetString(GL_VERSION) << std::endl;

    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
    glClearColor(0.05f, 0.05f, 0.1f, 1.0f);


    createFramebuffer();
    createBlackHole();

    // Перевірка після створення геометрії
    std::cout << "Event horizon VAO: " << m_eventHorizon.VAO << std::endl;
    std::cout << "Accretion disk VAO: " << m_accretionDisk.VAO << std::endl;


    setupScreenQuad();

    m_screenShader->use();
    m_screenShader->setInt("screenTexture", 0);

    // Перевірка шейдерної програми
    std::cout << "Shader program ID: " << m_screenShader->m_program << std::endl;
    initCudaInterop();

    std::cout << "Renderer initialized" << std::endl;
}

void Renderer::initCudaInterop()
{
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
    // Event horizon - чорна сфера радіусом 1
    m_eventHorizon = GeometryGenerator::createSphere(1.0f, 32, 16);

    // Акреційний диск - кільце навколо чорної діри
    m_accretionDisk = GeometryGenerator::createRing(2.0f, 5.0f, 64);
}
extern "C" void launchCudaRender(uchar4* devPtr, int width, int height);

void Renderer::renderCUDAFrame()
{
    if (m_cudaPBOResource) {
        // 1) Map PBO -> отримати device pointer
        uchar4* d_output = nullptr;
        size_t num_bytes = 0;
        cudaError_t cerr = cudaGraphicsMapResources(1, &m_cudaPBOResource, 0);
        if (cerr != cudaSuccess) {
            std::cerr << "cudaGraphicsMapResources failed: " << cudaGetErrorString(cerr) << std::endl;
            return;
        }

        cerr = cudaGraphicsResourceGetMappedPointer((void**)&d_output, &num_bytes, m_cudaPBOResource);
        if (cerr != cudaSuccess || d_output == nullptr) {
            std::cerr << "cudaGraphicsResourceGetMappedPointer failed: " << cudaGetErrorString(cerr) << std::endl;
            cudaGraphicsUnmapResources(1, &m_cudaPBOResource, 0);
            return;
        }

        // 2) Викликаємо wrapper, який запускає CUDA kernel (пише в d_output)
        launchCudaRender(d_output, m_width, m_height);

        // (опціонально) синхронізуємо для відлагодження / безпечного наступного use
        cerr = cudaDeviceSynchronize();
        if (cerr != cudaSuccess) {
            std::cerr << "cudaDeviceSynchronize failed: " << cudaGetErrorString(cerr) << std::endl;
        }

        // 3) Unmap PBO
        cerr = cudaGraphicsUnmapResources(1, &m_cudaPBOResource, 0);
        if (cerr != cudaSuccess) {
            std::cerr << "cudaGraphicsUnmapResources failed: " << cudaGetErrorString(cerr) << std::endl;
            // Ми все одно спробуємо оновити текстуру, але результат може бути некоректний
        }

        // 4) Оновлюємо OpenGL текстуру з PBO (без копії GPU->CPU)
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, m_pbo);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1); // важливо для вирівнювання
        glBindTexture(GL_TEXTURE_2D, m_cudaTexture);
        // PBO прив'язаний — останній аргумент = 0
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, m_width, m_height, GL_RGBA, GL_UNSIGNED_BYTE, 0);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

        // 5) Малюємо fullscreen quad з texture (текстура наповнена CUDA)
        glBindFramebuffer(GL_FRAMEBUFFER, 0);  // Ensure default framebuffer
        glViewport(0, 0, m_width, m_height);   // Set viewport
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        m_screenShader->use();

        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);  // Ensure no face culling

        // Check for GL errors
        GLenum err = glGetError();
        if (err != GL_NO_ERROR) {
            std::cout << "GL error before draw: " << err << std::endl;
        }

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, m_cudaTexture);
        m_screenShader->setInt("screenTexture", 0);

        glBindVertexArray(quadVAO);

        std::cout << "Drawing quad, VAO=" << quadVAO << ", shader=" << m_screenShader->m_program << std::endl;

        glDrawArrays(GL_TRIANGLES, 0, 6);

        err = glGetError();
        if (err != GL_NO_ERROR) {
            std::cout << "GL error after draw: " << err << std::endl;
        }

        glBindVertexArray(0);
        glEnable(GL_DEPTH_TEST);
        return;
    }
}
void Renderer::renderFrame()
{
    glBindFramebuffer(GL_FRAMEBUFFER, m_framebuffer);
    glViewport(0, 0, m_width, m_height);
    glClearColor(0.05f, 0.05f, 0.1f, 1.0f);

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    m_screenShader->use();

    // Матриці для 3D виду
    glm::mat4 model      = glm::mat4(1.0f);
    glm::mat4 view       = glm::lookAt(glm::vec3(8, 4, 8), // позиція камери
                                 glm::vec3(0, 0, 0), // дивимося на центр
                                 glm::vec3(0, 1, 0)  // вектор вгору
    );
    glm::mat4 projection = glm::perspective(glm::radians(45.0f),
                                            (float)m_width / m_height, 0.1f, 100.0f);
    glm::mat4 mvp        = projection * view * model;

    // Рендер event horizon (чорна сфера)
    m_screenShader->setMat4("mvp", mvp);
    m_screenShader->setMat4("model", model);

    m_screenShader->setVec3("objectColor", glm::vec3(1.0f, 1.0f, 1.0f));
    m_screenShader->setBool("isEventHorizon", true);

    glBindVertexArray(m_eventHorizon.VAO);
    glDrawElements(GL_TRIANGLES, m_eventHorizon.indexCount, GL_UNSIGNED_INT, 0);

    // Рендер акреційного диску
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

    // Колірна текстура
    glGenTextures(1, &m_colorTexture);
    glBindTexture(GL_TEXTURE_2D, m_colorTexture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, m_width, m_height, 0, GL_RGB, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_colorTexture, 0);

    // Depth текстура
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

}

void Renderer::destroyCudaInterop()
{
    if (m_cudaPBOResource) {
        cudaGraphicsUnregisterResource(m_cudaPBOResource);
        m_cudaPBOResource = nullptr;
    }
    if (m_pbo) {
        glDeleteBuffers(1, &m_pbo);
        m_pbo = 0;
    }
    if (m_cudaTexture) {
        glDeleteTextures(1, &m_cudaTexture);
        m_cudaTexture = 0;
    }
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
