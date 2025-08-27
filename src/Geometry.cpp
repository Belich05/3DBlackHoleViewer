#include "Geometry.h"
#include <cmath>

const float PI = 3.14159265359f;

Mesh GeometryGenerator::createSphere(float radius, int segments, int rings) {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    
    // Створення вершин
    for (int ring = 0; ring <= rings; ++ring) {
        float phi = PI * ring / rings;
        float y = cos(phi);
        float ringRadius = sin(phi);
        
        for (int segment = 0; segment <= segments; ++segment) {
            float theta = 2.0f * PI * segment / segments;
            float x = ringRadius * cos(theta);
            float z = ringRadius * sin(theta);
            
            Vertex vertex;
            vertex.position = glm::vec3(x * radius, y * radius, z * radius);
            vertex.normal = glm::vec3(x, y, z);
            vertex.texCoord = glm::vec2((float)segment / segments, (float)ring / rings);
            
            vertices.push_back(vertex);
        }
    }
    
    // Створення індексів
    for (int ring = 0; ring < rings; ++ring) {
        for (int segment = 0; segment < segments; ++segment) {
            int current = ring * (segments + 1) + segment;
            int next = current + segments + 1;
            
            // Два трикутники на кожен квад
            indices.push_back(current);
            indices.push_back(next);
            indices.push_back(current + 1);
            
            indices.push_back(current + 1);
            indices.push_back(next);
            indices.push_back(next + 1);
        }
    }
    
    return createMesh(vertices, indices);
}

Mesh GeometryGenerator::createRing(float innerRadius, float outerRadius, int segments) {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    
    // Створення вершин кільця
    for (int i = 0; i <= segments; ++i) {
        float angle = 2.0f * PI * i / segments;
        float cosA = cos(angle);
        float sinA = sin(angle);
        
        // Внутрішня вершина
        Vertex innerVertex;
        innerVertex.position = glm::vec3(innerRadius * cosA, 0.0f, innerRadius * sinA);
        innerVertex.normal = glm::vec3(0.0f, 1.0f, 0.0f);
        innerVertex.texCoord = glm::vec2(0.0f, (float)i / segments);
        vertices.push_back(innerVertex);
        
        // Зовнішня вершина
        Vertex outerVertex;
        outerVertex.position = glm::vec3(outerRadius * cosA, 0.0f, outerRadius * sinA);
        outerVertex.normal = glm::vec3(0.0f, 1.0f, 0.0f);
        outerVertex.texCoord = glm::vec2(1.0f, (float)i / segments);
        vertices.push_back(outerVertex);
    }
    
    // Створення індексів
    for (int i = 0; i < segments; ++i) {
        int base = i * 2;
        
        // Трикутник 1
        indices.push_back(base);
        indices.push_back(base + 2);
        indices.push_back(base + 1);
        
        // Трикутник 2
        indices.push_back(base + 1);
        indices.push_back(base + 2);
        indices.push_back(base + 3);
    }
    
    return createMesh(vertices, indices);
}

Mesh GeometryGenerator::createMesh(const std::vector<Vertex>& vertices, const std::vector<uint32_t>& indices) {
    Mesh mesh;
    mesh.indexCount = indices.size();
    
    glGenVertexArrays(1, &mesh.VAO);
    glGenBuffers(1, &mesh.VBO);
    glGenBuffers(1, &mesh.EBO);
    
    glBindVertexArray(mesh.VAO);
    
    // Vertex buffer
    glBindBuffer(GL_ARRAY_BUFFER, mesh.VBO);
    glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(Vertex), vertices.data(), GL_STATIC_DRAW);
    
    // Index buffer
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, mesh.EBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(uint32_t), indices.data(), GL_STATIC_DRAW);
    
    // Vertex attributes
    // Position
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)0);
    glEnableVertexAttribArray(0);
    
    // Normal  
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, normal));
    glEnableVertexAttribArray(1);
    
    // TexCoord
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, texCoord));
    glEnableVertexAttribArray(2);
    
    glBindVertexArray(0);
    
    return mesh;
}

void Mesh::cleanup() {
    if (VAO) {
        glDeleteVertexArrays(1, &VAO);
        glDeleteBuffers(1, &VBO);
        glDeleteBuffers(1, &EBO);
        VAO = VBO = EBO = 0;
    }
}