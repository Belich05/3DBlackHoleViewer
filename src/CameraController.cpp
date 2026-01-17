#include "CameraController.h"
#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <cmath>

CameraController::CameraController() {}

void CameraController::rotate(float deltaYaw, float deltaPitch) {
    m_theta += deltaYaw;
    m_phi -= deltaPitch;  // invert for natural feel

    // Clamp pitch to avoid gimbal lock
    m_phi = std::clamp(m_phi, m_minPitch, m_maxPitch);

    // Wrap yaw to [0, 360)
    while (m_theta < 0.0f)
        m_theta += 360.0f;
    while (m_theta >= 360.0f)
        m_theta -= 360.0f;
}

void CameraController::zoom(float delta) {
    m_rho -= delta;
    m_rho = std::clamp(m_rho, m_minDistance, m_maxDistance);
}

void CameraController::pan(const glm::vec3& delta) {
    m_target += delta;
}

glm::vec3 CameraController::getPosition() const {
    // Convert spherical coordinates to Cartesian
    float pitchRad = glm::radians(m_phi);
    float yawRad = glm::radians(m_theta);

    float x = m_rho * cos(pitchRad) * cos(yawRad);
    float y = m_rho * sin(pitchRad);
    float z = m_rho * cos(pitchRad) * sin(yawRad);

    return m_target + glm::vec3(x, y, z);
}
