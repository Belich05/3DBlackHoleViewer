#pragma once

#include "glm/glm.hpp"
#include <glad/glad.h>
#include <vector>

struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec2 texCoord;
};

struct Mesh {
    GLuint VAO, VBO, EBO;
    uint32_t indexCount;

    void cleanup();
};

class GeometryGenerator {
  public:
    static Mesh createSphere(float radius, int segments, int rings);
    static Mesh createRing(float innerRadius, float outerRadius, int segments);
    static Mesh createTorus(float majorRadius, float minorRadius, int majorSegments, int minorSegments);

  private:
    static Mesh createMesh(const std::vector<Vertex>& vertices, const std::vector<uint32_t>& indices);
};