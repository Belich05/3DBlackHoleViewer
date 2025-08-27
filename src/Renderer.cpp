#include "Renderer.h"
#include <glm/gtc/matrix_transform.hpp>
#include <iostream>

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

    m_blackholeShader = std::make_unique<Shader>("blackhole.vert", "blackhole.frag");

    // Перевірка шейдерної програми
    std::cout << "Shader program ID: " << m_blackholeShader->m_program << std::endl;

    std::cout << "Renderer initialized" << std::endl;
}
void Renderer::createBlackHole()
{
    // Event horizon - чорна сфера радіусом 1
    m_eventHorizon = GeometryGenerator::createSphere(1.0f, 32, 16);

    // Акреційний диск - кільце навколо чорної діри
    m_accretionDisk = GeometryGenerator::createRing(2.0f, 5.0f, 64);
}

void Renderer::renderFrame()
{
    glBindFramebuffer(GL_FRAMEBUFFER, m_framebuffer);
    glViewport(0, 0, m_width, m_height);
    glClearColor(0.05f, 0.05f, 0.1f, 1.0f);

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    m_blackholeShader->use();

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
    m_blackholeShader->setMat4("mvp", mvp);
    m_blackholeShader->setMat4("model", model);

    m_blackholeShader->setVec3("objectColor", glm::vec3(1.0f, 1.0f, 1.0f));
    m_blackholeShader->setBool("isEventHorizon", true);

    glBindVertexArray(m_eventHorizon.VAO);
    glDrawElements(GL_TRIANGLES, m_eventHorizon.indexCount, GL_UNSIGNED_INT, 0);

    // Рендер акреційного диску
    m_blackholeShader->setBool("isEventHorizon", false);
    m_blackholeShader->setVec3("objectColor", glm::vec3(1.0f, 0.8f, 0.4f));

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
}
void Renderer::cleanup(){
    m_eventHorizon.cleanup();
    m_accretionDisk.cleanup();
    if (m_framebuffer)
        glDeleteFramebuffers(1, &m_framebuffer);
    if (m_colorTexture)
        glDeleteTextures(1, &m_colorTexture);
    if (m_depthTexture)
        glDeleteTextures(1, &m_depthTexture);

}