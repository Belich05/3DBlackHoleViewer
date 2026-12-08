#pragma once
#include <glm/glm.hpp>

class CameraController {
public:
    CameraController();

    void rotate(float deltaYaw, float deltaPitch);
    void zoom(float delta);
    void pan(const glm::vec3& delta);

    glm::vec3 getPosition() const;
    glm::vec3 getTarget() const { return m_target; }
    float getDistance() const { return m_rho; }
    float getYaw() const { return m_theta; }
    float getPitch() const { return m_phi; }

    void setTarget(const glm::vec3& target) { m_target = target; }
    void setDistance(float dist) {
        m_rho = dist; }

private:
    glm::vec3 m_target = glm::vec3(0.0f);
    float m_theta      = -45.0f;  // horizontal angle, degrees
    float m_phi        = -20.0f;  // vertical angle, degrees
    float m_rho        = 25.0f;   // distance

    float m_minPitch = -89.9f;
    float m_maxPitch = 89.9f;
    float m_minDistance = 1.0f;
    float m_maxDistance = 100.0f;
};
