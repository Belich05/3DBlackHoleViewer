#pragma once

struct RayData {
    RayData() {
        double pos[4];
        double momentum[4];
        float color[3];
        bool alive;
    }
};
