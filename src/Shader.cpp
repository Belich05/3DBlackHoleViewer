
#include "Shader.h"
#include <fstream>
#include <glm/gtc/type_ptr.hpp>
#include <iostream>
#include <sstream>

Shader::Shader(const std::string& vertexPath, const std::string& fragmentPath)
{
    const std::string vertexCode   = loadFile(vertexPath);
    const std::string fragmentCode = loadFile(fragmentPath);

    GLuint vertex   = compileShader(vertexCode, GL_VERTEX_SHADER);
    GLuint fragment = compileShader(fragmentCode, GL_FRAGMENT_SHADER);

    m_program = glCreateProgram();
    glAttachShader(m_program, vertex);
    glAttachShader(m_program, fragment);
    glLinkProgram(m_program);

    int success;
    glGetProgramiv(m_program, GL_LINK_STATUS, &success);
    if (!success)
    {
        char infoLog[512];
        glGetProgramInfoLog(m_program, 512, NULL, infoLog);
        std::cout << "Shader program linking failed: " << infoLog << std::endl;
    }
    glDeleteShader(vertex);
    glDeleteShader(fragment);
}

Shader::~Shader()
{
    glDeleteProgram(m_program);
}

std::string Shader::loadFile(const std::string& path) {
    std::cout << "Trying to load shader: " << path << std::endl;

    std::ifstream file(path);
    if (!file.is_open()) {
        std::cout << "ERROR: Failed to open file: " << path << std::endl;
        std::cout << "Current working directory check required!" << std::endl;
        return "";
    }

    std::stringstream stream;
    stream << file.rdbuf();
    file.close();

    std::string content = stream.str();
    std::cout << "Loaded " << content.length() << " characters from " << path << std::endl;

    return content;
}
GLuint Shader::compileShader(const std::string& source, GLenum type)
{
    if (source.empty()) {
        std::cout << "ERROR: Empty shader source!" << std::endl;
        return 0;
    }

    std::cout << "Compiling shader, source length: " << source.length() << std::endl;
    std::cout << "First 100 chars: " << source.substr(0, 100) << std::endl;

    GLuint shader = glCreateShader(type);
    const char* src = source.c_str();
    glShaderSource(shader, 1, &src, NULL);
    glCompileShader(shader);

    GLint success;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success) {
        char infoLog[512];
        glGetShaderInfoLog(shader, 512, NULL, infoLog);
        std::cout << "Shader compilation failed: " << infoLog << std::endl;
    }

    return shader;
}
void Shader::use()
{
    glUseProgram(m_program);
}

void Shader::setMat4(const std::string& name, const glm::mat4& mat) {

    GLint vertexColorLocation = glGetUniformLocation(m_program, name.c_str());
    glUniformMatrix4fv(vertexColorLocation, 1, GL_FALSE, glm::value_ptr(mat));

};
void Shader::setVec3(const std::string& name, const glm::vec3& vec) {
    GLint location = glGetUniformLocation(m_program, name.c_str());
    glUniform3fv(location, 1, &vec[0]);
}

void Shader::setBool(const std::string& name, bool value) {
    GLint location = glGetUniformLocation(m_program, name.c_str());
    glUniform1i(location, (int)value);
}
void Shader::setInt(const std::string &name, int value)
{
    glUniform1i(glGetUniformLocation(m_program, name.c_str()), value);
}
