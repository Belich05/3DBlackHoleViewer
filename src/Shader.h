#pragma once

#include <glad/glad.h>
#include <glm/glm.hpp>
#include <string>

class Shader {
  public:
    Shader(const std::string& vertexPath, const std::string& fragmentPath);
    ~Shader();

    void use();
    void setMat4(const std::string& name, const glm::mat4& mat);

    GLuint getID() const { return m_program; }

    void setVec3(const std::string& name, const glm::vec3& vec);

    void setBool(const std::string& name, bool value);

    GLuint m_program;

  private:
    std::string loadFile(const std::string& path);
    GLuint compileShader(const std::string& source, GLenum type);
};