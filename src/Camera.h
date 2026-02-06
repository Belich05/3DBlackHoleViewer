#pragma once

#ifdef __CUDACC__
// CUDA compilation - use CUDA types directly
#include <cuda_runtime.h>
#else
// CPU compilation - use vector_types.h for float3/float4
#include <cuda_runtime_api.h>
#include <vector_types.h>
#endif

struct Camera {
    float3 position;     // Camera position in world space
    float3 forward;      // Look direction (normalized)
    float3 right;        // Right vector (normalized)
    float3 up;           // Up vector (normalized)
    float fov;           // Field of view in radians
    float aspectRatio;   // width / height
};

struct RayData {
    float4 pos;          // Current position (x, y, z, t)
    float4 momentum;     // Direction/momentum (dx, dy, dz, dt)
    float3 color;        // Accumulated color
    float intensity;     // > 0 = alive, <= 0 = dead
};
