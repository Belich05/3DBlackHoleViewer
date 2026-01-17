#pragma once

#include "Camera.h"
#include <cuda_runtime.h>

// Launch the CUDA ray marching kernel
extern "C" void launchCudaRender(
    cudaSurfaceObject_t surface,
    int width,
    int height,
    const Camera& camera
);

// Update camera in CUDA constant memory
extern "C" void updateCudaCamera(const Camera& camera);
