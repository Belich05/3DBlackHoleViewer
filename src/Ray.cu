#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <glm/glm.hpp>
#include "Shader.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>


//__global__ void renderKernel(uchar4* output, int width, int height,float time) {
//    int x = blockIdx.x * blockDim.x + threadIdx.x;
//    int y = blockIdx.y * blockDim.y + threadIdx.y;
//    if (x >= width || y >= height) return;
//
//    int idx = y * width + x;
//
//    float u = (float)x / (float)width;
//    float v = (float)y / (float)height;
//
//    // простий тестовий патерн
//    unsigned char r = (unsigned char)(u * 255.0f);
//    unsigned char g = (unsigned char)(v * 255.0f);
//    unsigned char b = (unsigned char)(fabsf(sinf(time)) * 255.0f);
//
//    output[idx] = make_uchar4(r, g, b, 255);
//
//}

extern "C" void launchCudaRender(uchar4* devPtr, int width, int height)
{
    dim3 block(16,16);
    dim3 grid((width + block.x - 1)/block.x, (height + block.y - 1)/block.y);
    float time = (float)glfwGetTime();

    renderKernel<<<grid, block>>>(devPtr, width, height, time);
    cudaDeviceSynchronize();
    printf("CUDA kernel launched: %d x %d\n", width, height);

}

__global__ void renderKernel(
    int width,
    int height,
    float time
) {
    surface<void, cudaSurfaceType2D> outputSurface;

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    float u = (float)x / (float)width;
    float v = (float)y / (float)height;

    uchar4 color;
    color.x = (unsigned char)(u * 255.0f);
    color.y = (unsigned char)(v * 255.0f);
    color.z = (unsigned char)(fabsf(cosf(time)) * 255.0f);
    color.w = 255;

    surf2Dwrite(color, outputSurface, x * sizeof(uchar4), y);

}
