#include "Camera.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <surface_functions.h>
#include <cmath>
#include <algorithm>

// Ray marching параметри
#define MAX_STEPS 256
#define MAX_DIST 50.0f
#define EPSILON 0.001f

// Чорна діра
#define EVENT_HORIZON 0.3f
#define PHOTON_SPHERE 0.45f
#define BEND_STRENGTH 0.5f

// Акреційний диск
#define DISK_INNER 1.f
#define DISK_OUTER 16.0f
#define DISK_THICKNESS 0.8f

    // Camera in constant memory
__constant__ Camera d_camera;

// ============================================
// Vector math helpers
// ============================================

__device__ inline float3 operator+(const float3& a, const float3& b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__device__ inline float3 operator+(const float3& a, const float b)
{
    return make_float3(a.x + b, a.y + b, a.z + b);
}

__device__ inline float3 operator-(const float3& a, const float3& b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ inline float3 operator*(const float3& a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}
__device__ inline float3 operator*(const float3& a, const float3& b) {
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}

__device__ inline float dot(const float3& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ inline float3 operator/(const float3& a, const float& b) {
    return make_float3(a.x / b, a.y / b, a.z / b);
}
__device__ inline float length(const float3& v) {
    return sqrtf(dot(v, v));
}
__device__ inline float length(const float2& v) {
    return sqrtf(v.x * v.x + v.y * v.y);
}
__device__ float clamp(float x, float lo, float hi) {
    return fmaxf(lo, fminf(hi, x));
}

__device__ inline float3 normalize(const float3& v) {
    float len = length(v);
    return make_float3(v.x / len, v.y / len, v.z / len);
}

__device__ float sdAccretionDisk(const float3& p) {
    float r = length(make_float2(p.x, p.z));
    float ringDist = fmaxf(DISK_INNER - r, r - DISK_OUTER);
    float heightDist = fabsf(p.y) - DISK_THICKNESS;
    return fmaxf(ringDist, heightDist);
}

__device__ float sdSphere(const float3& p){
    float sphereRadius = 3;
    return length(p) - sphereRadius;
}
__device__ float3 calculateNormal(const float3& p){
    return normalize(make_float3(sdSphere(make_float3(p.x+EPSILON, p.y, p.z)) - sdSphere(make_float3(p.x - EPSILON, p.y,p.z)),
                                 sdSphere(make_float3(p.x, p.y+EPSILON, p.z)) - sdSphere(make_float3(p.x, p.y - EPSILON,p.z)),
                                 sdSphere(make_float3(p.x, p.y, p.z+EPSILON)) - sdSphere(make_float3(p.x, p.y,p.z - EPSILON))));
}

__device__ float3 shadingBlinnPhong(const float3& hitPoint, const float3&normal, const float3& cameraDir)
{
    float3 objectColor = make_float3(1.0f, 0.3f, 0.3f);
    float3 lightPos = make_float3(5.0f, 5.0f, 5.0f);
    float ambientStrength = 0.1f;
    float shininess = 32.f;
    float3 lightDir = normalize(lightPos-hitPoint);

    float diff = fmaxf(dot(normal,lightDir), 0);

    float3 halfDir = normalize(lightDir+cameraDir);

    float spec =powf(fmaxf(dot(normal, halfDir), 0.0f),shininess);
    float3 lightColor = make_float3(1.0f, 1.0f, 1.0f);
    float3 color = objectColor * (ambientStrength + diff) + lightColor * spec;

    return color;
}
__device__ float3 blackbody(float temp) {
    // Апроксимація чорного тіла (Кельвіни -> RGB)
    float3 color;
    color.x = 255.0f;
    color.y = clamp(99.47f * logf(temp / 1000.0f) - 161.11f, 0.0f, 255.0f);
    color.z = clamp(138.51f * logf(temp / 1000.0f) - 305.04f, 0.0f, 255.0f);
    return color / 255.0f;
}

// ============================================
// 3D Noise для турбулентності диска
// ============================================

__device__ float fract(float x) {
    return x - floorf(x);
}

__device__ float hash(float3 p) {
    p = make_float3(
        dot(p, make_float3(127.1f, 311.7f, 74.7f)),
        dot(p, make_float3(269.5f, 183.3f, 246.1f)),
        dot(p, make_float3(113.5f, 271.9f, 124.6f))
    );
    return fract(sinf(p.x) * 43758.5453f);
}

__device__ float sample_3d_noise(float3 p) {
    float3 i = make_float3(floorf(p.x), floorf(p.y), floorf(p.z));
    float3 f = make_float3(fract(p.x), fract(p.y), fract(p.z));

    // Smooth interpolation
    f = f * f * (make_float3(3.0f, 3.0f, 3.0f) - f * 2.0f);

    float n = i.x + i.y * 157.0f + i.z * 113.0f;

    float a = hash(make_float3(n, 0, 0));
    float b = hash(make_float3(n + 1.0f, 0, 0));
    float c = hash(make_float3(n + 157.0f, 0, 0));
    float d = hash(make_float3(n + 158.0f, 0, 0));
    float e = hash(make_float3(n + 113.0f, 0, 0));
    float g = hash(make_float3(n + 114.0f, 0, 0));
    float h = hash(make_float3(n + 270.0f, 0, 0));
    float k = hash(make_float3(n + 271.0f, 0, 0));

    float x1 = a + (b - a) * f.x;
    float x2 = c + (d - c) * f.x;
    float x3 = e + (g - e) * f.x;
    float x4 = h + (k - h) * f.x;

    float y1 = x1 + (x2 - x1) * f.y;
    float y2 = x3 + (x4 - x3) * f.y;

    return y1 + (y2 - y1) * f.z;
}
__device__ void integrate_volumetric_step(
    float3 pos, float3 rayDir, float dt,
    float4& accumulatedColor // in/out (RGB + Transmittance)
) {
    // 1. Геометрія диска (щільність)
    float r = length(make_float2(pos.x, pos.z));  // відстань в площині XZ
    if (r < DISK_INNER || r > DISK_OUTER) return;
    if (fabsf(pos.y) > DISK_THICKNESS) return; // Тонкий диск

    // Базова щільність (з шумом)
    float noise = sample_3d_noise(pos);
    float density = (0.5f + 0.5f * noise) * (20.0f / (r * r));
    if (density <= 0.001f) return;

    // 2. Вектор швидкості газу (Кеплерова швидкість, спрощено)
    // Газ крутиться проти годинникової стрілки в XZ
    float3 velDir = normalize(make_float3(-pos.z, 0.0f, pos.x));
    float beta = 0.5f; // v/c (наприклад 0.5 швидкості світла)

    // 3. Доплерівський фактор (D)
    // cosTheta = dot(rayDir, velDir)
    // Спрощена релятивістська формула
    float dopplerFactor = sqrtf(1.0f - beta*beta) / (1.0f - beta * dot(rayDir, velDir));

    // 4. Зсув кольору (Temperature Shift)
    float baseTemp = 4000.0f * (6.0f / r); // Гарячіше в центрі
    float observedTemp = baseTemp * dopplerFactor;
    float3 emissionColor = blackbody(observedTemp);

    // 5. Relativistic Beaming (Підсилення яскравості)
    float beaming = powf(dopplerFactor, 2.0f) * 5.f;  // зменшена яскравість

    // 6. Рівняння переносу (Absorption + Emission)
    // Beer-Lambert Law
    float absorptionCoeff = density * 1.0f; // Наскільки газ темний
    float emissionCoeff = density * beaming; // Наскільки газ світиться

    // Скільки світла поглинулося на кроці dt
    float opticalDepth = absorptionCoeff * dt;
    float stepTransmittance = expf(-opticalDepth);

    // Emission: (Світло газу) * (Коефіцієнт Beaming) * (Інтеграл по кроку)
    // Це фізично коректне накопичення світла вздовж відрізка
    float3 stepEmission = emissionColor * emissionCoeff * (1.0f - stepTransmittance);

    // 7. Накопичення (Front-to-back blending)
    // accumulatedColor.w тут зберігає загальну пропускну здатність (transmittance)
    // Спочатку w = 1.0. З кожним кроком воно зменшується.

    accumulatedColor.x += stepEmission.x * accumulatedColor.w;
    accumulatedColor.y += stepEmission.y * accumulatedColor.w;
    accumulatedColor.z += stepEmission.z * accumulatedColor.w;

    // Оновлюємо прозорість променя
    accumulatedColor.w *= stepTransmittance;
}


__device__ float3 bendRay(const float3& rd, const float3& p, float distToHole) {
    // Напрямок до центру чорної діри
    float3 toCenter = normalize(p * (-1.0f));

    // Сила гравітації ~ 1/r²
    float bendAmount = BEND_STRENGTH / (distToHole * distToHole);
    bendAmount = fminf(bendAmount, 0.5f);  // обмеження

    // Додаємо викривлення
    return normalize(rd + toCenter * bendAmount);
}

__device__ float3 rayMarchLoop(const float3& rayorigin, const float3& raydir) {
    float3 p = rayorigin;
    float3 rd = raydir;

    // Накопичення кольору (RGB + transmittance)
    float4 accumulatedColor = make_float4(0.0f, 0.0f, 0.0f, 1.0f);

    for (int i = 0; i < MAX_STEPS; i++) {
        float distToHole = length(p);

        // 1. Впали в горизонт подій?
        if (distToHole < EVENT_HORIZON) {
            return make_float3(accumulatedColor.x, accumulatedColor.y, accumulatedColor.z);
        }

        // 2. Volumetric integration для диска
        float stepSize = distToHole * 0.05f;
        stepSize = fmaxf(stepSize, 0.02f);
        stepSize = fminf(stepSize, 0.5f);

        integrate_volumetric_step(p, rd, stepSize, accumulatedColor);

        // Якщо накопичили достатньо — виходимо
        if (accumulatedColor.w < 0.01f) break;

        // 3. Згинаємо промінь
        rd = bendRay(rd, p, distToHole);

        // 4. Крок вперед
        p = p + rd * stepSize;

        // 5. Занадто далеко?
        if (length(p) > MAX_DIST) break;
    }

    // Фон (темне небо)
    float3 background = make_float3(0.01f, 0.01f, 0.02f);
    return make_float3(
        accumulatedColor.x + background.x * accumulatedColor.w,
        accumulatedColor.y + background.y * accumulatedColor.w,
        accumulatedColor.z + background.z * accumulatedColor.w
    );
}
// ============================================
// КРОК 1: Генерація напрямку променя з камери
// ============================================

__device__ float3 generateRayDirection(int x, int y, int width, int height) {
    // Нормалізовані координати екрану [-1, 1]
    float u = 2.0f * (x + 0.5f) / width - 1.0f;
    float v = (1.0f - 2.0f * (y + 0.5f) / height) / d_camera.aspectRatio;  // Flip Y

    // Масштабування за FOV
    float scale = tanf(d_camera.fov * 0.5f);
    u *= scale;
    v *= scale;

    // Напрямок у world space
    float3 dir = normalize(
        d_camera.forward +
        d_camera.right * u +
        d_camera.up * v
    );

    return dir;
}

// ============================================
// Main render kernel
// ============================================

__global__ void renderKernel(
    cudaSurfaceObject_t outputSurface,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    // Ray origin та direction
    float3 ro = d_camera.position;
    float3 rd = generateRayDirection(x, y, width, height);

    // ДЕБАГ: Візуалізуємо напрямок променя як колір
    // Мапимо [-1, 1] -> [0, 1]
    float3 color = rayMarchLoop(ro, rd);
    float r = (rd.x + 1.0f) * 0.5f;
    float g = (rd.y + 1.0f) * 0.5f;
    float b = (rd.z + 1.0f) * 0.5f;

    // Конвертуємо в RGBA8
    unsigned char cr = (unsigned char)(fminf(fmaxf(color.x, 0.0f), 1.0f) * 255.0f);
    unsigned char cg = (unsigned char)(fminf(fmaxf(color.y, 0.0f), 1.0f) * 255.0f);
    unsigned char cb = (unsigned char)(fminf(fmaxf(color.z, 0.0f), 1.0f) * 255.0f);
    unsigned char ca = 255;

    unsigned int packed = (ca << 24) | (cb << 16) | (cg << 8) | cr;
    surf2Dwrite(packed, outputSurface, x * sizeof(unsigned int), y);
}

// ============================================
// External C interface
// ============================================

extern "C" void updateCudaCamera(const Camera& camera) {
    cudaMemcpyToSymbol(d_camera, &camera, sizeof(Camera));
}

extern "C" void launchCudaRender(
    cudaSurfaceObject_t surface,
    int width,
    int height,
    const Camera& camera
) {
    updateCudaCamera(camera);

    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

    renderKernel<<<grid, block>>>(surface, width, height);
}
