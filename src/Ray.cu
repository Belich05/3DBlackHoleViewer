#include "Camera.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cmath>
#include <algorithm>
#include <vector>
#include "TextureSlots.h"
// Ray marching параметри
#define MAX_STEPS 1024
#define MAX_DIST 50.0f

// Чорна діра
#define BLACKHOLE_MASS 1.0f // M

// Акреційний диск
#define DISK_OUTER 25.0f
    // Camera in constant memory
__constant__ Camera d_camera;
__constant__ unsigned int d_frameCount;  // Для jittering

// Blackbody 1D LUT texture
__device__ cudaTextureObject_t BlackbodySampler;

// Disk texture (2D top-down view)
__device__ cudaTextureObject_t DiskTextureSampler;
__constant__ int d_useDiskTexture;  // 0 = procedural noise, 1 = texture
__constant__ int d_useBackgroundTexture;  // 0 = solid color, 1 = texture
__constant__ int d_enableTAA;      // 0 = off, 1 = on
__constant__ float d_diskTempMax;  // Пікова температура (K), runtime
__constant__ float d_exposure;    // Експозиція камери (множник яскравості)
__constant__ float d_blackholeSpin; // Спін ЧД (0 = Schwarzschild, 0.998 = max Kerr)
__constant__ float d_diskH0;
__constant__ float d_densityScale;  // Нормування щільності: 1 = напівпрозорий диск (τ ~ 0.04), 100 = оптично товстий (τ ≫ 1, як вимагає NT)
__constant__ int d_tonemap;         // 0 = лінійний clamp, 1 = ACES       // H/R aspect ratio на ISCO


__device__ cudaTextureObject_t g_textures[tex_count];
static bool s_texInitialized[tex_count];
static float s_blackholeSpin = 0.9f;  // CPU copy для initNovikovThorne

// Novikov-Thorne / Page-Thorne (1974) precomputed constants
struct NTConstants {
    float x0;           // sqrt(r_isco)
    float x1, x2, x3;  // roots of x³ - 3x + 2a = 0
    float c1, c2, c3;   // 3(xi-a)² / (xi * product(xi-xj))
    float flux_max;     // peak flux for normalization
};
__constant__ NTConstants d_nt;

// TAA буфер акумуляції
static float4* d_accumBuffer = nullptr;
static int d_accumWidth = 0;
static int d_accumHeight = 0;
static unsigned int d_accumSamples = 0;
static Camera d_prevCamera;  // Для детекції руху камери

// Hash для pseudo-random
__device__ float hash(unsigned int seed) {
    seed = (seed ^ 61) ^ (seed >> 16);
    seed *= 9;
    seed = seed ^ (seed >> 4);
    seed *= 0x27d4eb2d;
    seed = seed ^ (seed >> 15);
    return (seed & 0xFFFFFF) / (float)0xFFFFFF;
}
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

struct vec4{
    float t,x,y,z;
    __device__ __host__ inline float operator[](int i) const {
        return (&t)[i];
    }
};

__device__ inline vec4 operator+(const vec4& a, const float b)
{
    return {a.t+b, a.x + b, a.y + b, a.z + b};
}
__device__ inline vec4 operator+(const vec4& a, const vec4& b) {
    return {a.t+b.t, a.x + b.x, a.y + b.y, a.z + b.z};
}
__device__ inline vec4 operator-(const vec4& a, const vec4& b) {
    return vec4(a.t - b.t, a.x - b.x, a.y - b.y, a.z - b.z);
}
__device__ inline vec4 operator*(const vec4& a, float s) {
    return {a.t * s, a.x * s, a.y * s, a.z * s};
}

__device__ inline float dot(const vec4& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ inline float dot(const vec4& a, const vec4& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ inline float dot(const float3& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ inline float3 operator/(const float3& a, const float& b) {
    return make_float3(a.x / b, a.y / b, a.z / b);
}
__device__ inline float eta_contract(const vec4& l, const vec4& p) {
    return -l.t * p.t + l.x * p.x + l.y * p.y + l.z * p.z;
}

__device__ inline float length(const vec4& v) {
    return sqrtf(dot(v, v));
}
__device__ inline float length(const float3& v) {
    return sqrtf(dot(v, v));
}
__device__ inline float length(const float2& v) {
    return sqrtf(v.x * v.x + v.y * v.y);
}

__device__ inline float pow2(const float& a){
    return a*a;
}

__device__ float clamp(float x, float lo, float hi) {
    return fmaxf(lo, fminf(hi, x));
}

__device__ float smoothstep(float edge0, float edge1, float x) {
    float t = clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ inline float3 normalize(const float3& v) {
    float len = length(v);
    return make_float3(v.x / len, v.y / len, v.z / len);
}

// Event horizon: r+ = M + sqrt(M² - a²)
__device__ inline float event_horizon() {
    return BLACKHOLE_MASS + sqrtf(BLACKHOLE_MASS * BLACKHOLE_MASS - d_blackholeSpin * d_blackholeSpin);
}

// ISCO - мінімальний радіус стабільної орбіти (внутрішній край диска)
__device__ float calculate_isco(float a) {
    float sign = (a >= 0) ? 1.0f : -1.0f;
    float abs_a = fabsf(a);
    float z1 = 1.0f + powf(1.0f - abs_a*abs_a, 1.0f/3.0f) * (powf(1.0f + abs_a, 1.0f/3.0f) + powf(1.0f - abs_a, 1.0f/3.0f));
    float z2 = sqrtf(3.0f * abs_a*abs_a + z1*z1);
    return 3.0f + z2 - sign * sqrtf((3.0f - z1) * (3.0f + z1 + 2.0f * z2));
}

// Радіус фотонної орбіти на екваторі (Kerr)
// r_ph = 2M * (1 + cos(2/3 * arccos(∓a/M)))
// prograde = true: співнапрямлена зі спіном (менший радіус)
// prograde = false: ретроградна (більший радіус)
__device__ float calculate_photon_sphere(float a, float M, bool prograde) {
    // Для prograde: arccos(-a/M), для retrograde: arccos(+a/M)
    float arg = prograde ? (-a / M) : (a / M);
    // Clamp для уникнення NaN при |a| > M
    arg = fmaxf(-1.0f, fminf(1.0f, arg));
    float angle = acosf(arg);
    return 2.0f * M * (1.0f + cosf(2.0f / 3.0f * angle));
}

// Shakura-Sunyaev thin disk: H(r) = H_0 * (r/r_isco)^(9/8)
// H_0 = d_diskH0 * r_isco (aspect ratio на ISCO)
__device__ float disk_scale_height(float r, float isco) {
    float H0 = d_diskH0 * isco;  // абсолютна товщина на ISCO
    return H0 * powf(r / isco, 9.0f / 8.0f);
}

// Кеплерова орбітальна швидкість у метриці Керра
// Ω = √M / (r^(3/2) + a√M) для prograde орбіт
// β = v/c = Ω·r / √(g_tt + 2Ω·g_tφ + Ω²·g_φφ)
// Повертає β (v/c) для газу на екваторіальній площині


__device__ float sdAccretionDisk(const float3& p) {
    float r = length(make_float2(p.x, p.z));
    float isco = calculate_isco(d_blackholeSpin);
    float ringDist = fmaxf(isco - r, r - DISK_OUTER);
    float H = disk_scale_height(fmaxf(r, isco), isco);
    float heightDist = fabsf(p.y) - H;
    return fmaxf(ringDist, heightDist);
}

__device__ float sdSphere(const float3& p){
    float sphereRadius = 3;
    return length(p) - sphereRadius;
}
//__device__ float3 calculateNormal(const float3& p){
//    return normalize(make_float3(sdSphere(make_float3(p.x+EPSILON, p.y, p.z)) - sdSphere(make_float3(p.x - EPSILON, p.y,p.z)),
//                                 sdSphere(make_float3(p.x, p.y+EPSILON, p.z)) - sdSphere(make_float3(p.x, p.y - EPSILON,p.z)),
//                                 sdSphere(make_float3(p.x, p.y, p.z+EPSILON)) - sdSphere(make_float3(p.x, p.y,p.z - EPSILON))));
//}

//__device__ float3 shadingBlinnPhong(const float3& hitPoint, const float3&normal, const float3& cameraDir)
//{
//    float3 objectColor = make_float3(1.0f, 0.3f, 0.3f);
//    float3 lightPos = make_float3(5.0f, 5.0f, 5.0f);
//    float ambientStrength = 0.1f;
//    float shininess = 32.f;
//    float3 lightDir = normalize(lightPos-hitPoint);
//
//    float diff = fmaxf(dot(normal,lightDir), 0);
//
//    float3 halfDir = normalize(lightDir+cameraDir);
//
//    float spec =powf(fmaxf(dot(normal, halfDir), 0.0f),shininess);
//    float3 lightColor = make_float3(1.0f, 1.0f, 1.0f);
//    float3 color = objectColor * (ambientStrength + diff) + lightColor * spec;
//
//    return color;
//}
__device__ float3 blackbody(float temp) {
    float t_norm = (clamp(temp, 1000.0f, 40000.0f) - 1000.0f) / 39000.0f;
    float4 c = tex1D<float4>(BlackbodySampler, t_norm);
    return make_float3(c.x, c.y, c.z);
}

// ACES Filmic Tonemapping (Narkowicz 2015 fit)
// Зберігає колір у хайлайтах замість вигорання до білого
__device__ float3 aces_tonemap(float3 x) {
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    float3 num = x * (x * a + b);
    float3 den = x * (x * c + d) + e;
    return make_float3(
        fminf(num.x / den.x, 1.0f),
        fminf(num.y / den.y, 1.0f),
        fminf(num.z / den.z, 1.0f)
    );
}

// Квадратна сітка на диску з anti-aliasing
// Повертає 0-1: 0 = лінія сітки, 1 = між лініями
__device__ float disk_grid(float3 pos, float gridSpacing, float lineWidth) {
    // Полярні координати
    float r = sqrtf(pos.x * pos.x + pos.z * pos.z);
    float phi = atan2f(pos.z, pos.x);

    // Радіальні лінії (кожні gridSpacing одиниць)
    float radialDist = fmodf(r, gridSpacing);
    radialDist = fminf(radialDist, gridSpacing - radialDist);

    // Кутові лінії (кожні 15 градусів = π/12)
    float angularSpacing = 3.14159265f / 12.0f;
    float angularDist = fmodf(fabsf(phi), angularSpacing);
    angularDist = fminf(angularDist, angularSpacing - angularDist);
    angularDist *= r;  // Переводимо в лінійну відстань

    // Anti-aliased лінії (smoothstep)
    float radialLine = smoothstep(0.0f, lineWidth, radialDist);
    float angularLine = smoothstep(0.0f, lineWidth, angularDist);

    return radialLine * angularLine;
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

__device__ float sample_3d_noise(vec4 p) {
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

// Sample disk texture using world XZ position (top-down mapping)
__device__ float sample_disk_texture(vec4 pos) {
    // Map world XZ [-DISK_OUTER, DISK_OUTER] -> UV [0, 1]
    float u = 0.5f + pos.x / (2.0f * DISK_OUTER);
    float v = 0.5f + pos.z / (2.0f * DISK_OUTER);
    float4 texColor = tex2D<float4>(g_textures[tex_disk], u, v);
    // Return luminance as density modulation [0, 1]
    return 0.299f * texColor.x + 0.587f * texColor.y + 0.114f * texColor.z;
}
__device__ float3 sample_bg_texture(vec4 pos, float lod = 0.0f) {
    float len = length(make_float3(pos.x, pos.y, pos.z));
    // NaN guard: якщо напрямок вироджений — повернути чорне
    if (len < 1e-8f || !isfinite(len)) return make_float3(0.0f, 0.0f, 0.0f);

    float3 dir = make_float3(pos.x, pos.y, pos.z) * (1.0f / len);

    float u = 0.5f + atan2f(dir.z, dir.x) / (2.0f * 3.14159265f);
    float v = 0.5f - asinf(fmaxf(-1.0f, fminf(1.0f, dir.y))) / 3.14159265f;
    float4 texColor = tex2DLod<float4>(g_textures[tex_background], u, v, lod);
    return make_float3(texColor.x, texColor.y, texColor.z);
}

__device__ float get_kerr_r(const vec4& p) {
    float rho2 = dot(p, p);
    float a2 = pow2(d_blackholeSpin);
    float y2   = pow2(p.y);

    float common = rho2 - a2;
    float r2 = 0.5f * (common + sqrtf(pow2(common) + 4.0f * a2 * y2));
    return sqrtf(r2);
}

// Σ = r² + a²cos²θ, де cos²θ = z²/r² (Керр z = наш y)
__device__ float get_kerr_sigma(const vec4& p, float r){
    return pow2(r) + pow2(d_blackholeSpin) * pow2(p.y) / pow2(r);
}

__device__ float get_kerr_bend_f(const vec4& p, float r){
    float sigma = get_kerr_sigma(p, r);
    return 2.f * BLACKHOLE_MASS * r / sigma;
}

// Null vector l^μ для Керр-Шилд метрики
// Наша система: y - вісь обертання ЧД, диск в площині XZ
// Керр-Шилд: z - вісь обертання, екватор при z=0
// Відповідність: Керр(x,y,z) → Наш(x,z,y)
__device__ vec4 get_kerr_l_mu(const vec4& p, float r, float sign) {
    float a = d_blackholeSpin;
    float r2 = r * r;
    float a2 = a * a;
    float inv_denom = 1.0f / (r2 + a2);

    vec4 l_mu;
    l_mu.t = -sign;  // Коваріантний: l_t = -1, контраваріантний: l^t = +1

    // Керр (x,y) в площині екватора → Наш (x,z)
    l_mu.x = (r * p.x + a * p.z) * inv_denom;
    l_mu.z = (r * p.z - a * p.x) * inv_denom;

    // Керр z (вісь обертання) → Наш y
    l_mu.y = p.y / r;

    return l_mu;
}
// ============================================
// Velocity: v^μ = g^{μν} p_ν
// Kerr-Schild: g^{μν} = η^{μν} - f·l^μ·l^ν
// l^t = 1, l^i = l_i (spatial = covariant)
// ============================================
__device__ vec4 compute_velocity(const vec4& p, float f, const vec4& l, float kappa) {
    float fk = f * kappa;
    return {-p.t - fk, p.x - fk * l.x, p.y - fk * l.y, p.z - fk * l.z};
}

__device__ vec4 compute_velocity(const vec4& x, const vec4& p) {
    float r = get_kerr_r(x);
    float sigma = get_kerr_sigma(x, r);
    float f = 2.0f * BLACKHOLE_MASS * r / sigma;
    vec4 l = get_kerr_l_mu(x, r, 1);
    float kappa = eta_contract(l, p);
    return compute_velocity(p, f, l, kappa);
}

// ============================================
// dp_σ/dλ = -∂H/∂x^σ (аналітичні похідні)
//
// H = ½ g^{μν} p_μ p_ν, g^{μν} = η^{μν} - f·l^μ·l^ν
// dp_σ = ½(∂_σ f)κ² + f·κ·(∂_σ l^μ)p_μ
// де κ = l^μ p_μ = eta_contract(l, p)
//
// dp_t = 0 (метрика стаціонарна, p_t — інтеграл руху)
//
// Аналітичні похідні r (неявна функція):
//   ∂r/∂x = xr/Σ,  ∂r/∂y = y(r²+a²)/(rΣ),  ∂r/∂z = zr/Σ
// ============================================
__device__ vec4 compute_dp(const vec4& x, const vec4& p,
                           float r, float sigma, float f, const vec4& l, float kappa) {
    const float a = d_blackholeSpin;
    const float a2 = a * a;
    const float r2 = r * r;
    const float r3 = r2 * r;
    const float D = r2 + a2;                               // r² + a²
    const float inv_D2 = 1.0f / (D * D);
    const float inv_r2 = 1.0f / r2;
    const float inv_sigma2 = 1.0f / (sigma * sigma);
    const float Q = 2.0f * r - 2.0f * a2 * x.y * x.y / r3; // 2r - 2a²y²/r³
    const float N_x = r * x.x + a * x.z;                   // чисельник l_x
    const float N_z = r * x.z - a * x.x;                   // чисельник l_z
    const float M2 = 2.0f * BLACKHOLE_MASS;
    const float two_r = 2.0f * r;
    const float kappa2 = kappa * kappa;
    const float fk = f * kappa;

    // ∂r/∂x^i
    const float r_over_sigma = r / sigma;
    const float dr_x = x.x * r_over_sigma;
    const float dr_y = x.y * D / (r * sigma);
    const float dr_z = x.z * r_over_sigma;

    vec4 dp;
    dp.t = 0.0f;

    // === σ = x ===
    {
        float dSigma = dr_x * Q;
        float df = M2 * (dr_x * sigma - r * dSigma) * inv_sigma2;
        float dD = two_r * dr_x;

        float dNx = dr_x * x.x + r;
        float dlx = (dNx * D - N_x * dD) * inv_D2;

        float dly = -x.y * dr_x * inv_r2;

        float dNz = dr_x * x.z - a;
        float dlz = (dNz * D - N_z * dD) * inv_D2;

        float dl_p = dlx * p.x + dly * p.y + dlz * p.z;
        dp.x = 0.5f * df * kappa2 + fk * dl_p;
    }

    // === σ = y ===
    {
        float dSigma = dr_y * Q + 2.0f * a2 * x.y * inv_r2;
        float df = M2 * (dr_y * sigma - r * dSigma) * inv_sigma2;
        float dD = two_r * dr_y;

        float dNx = dr_y * x.x;
        float dlx = (dNx * D - N_x * dD) * inv_D2;

        float dly = (r - x.y * dr_y) * inv_r2;

        float dNz = dr_y * x.z;
        float dlz = (dNz * D - N_z * dD) * inv_D2;

        float dl_p = dlx * p.x + dly * p.y + dlz * p.z;
        dp.y = 0.5f * df * kappa2 + fk * dl_p;
    }

    // === σ = z ===
    {
        float dSigma = dr_z * Q;
        float df = M2 * (dr_z * sigma - r * dSigma) * inv_sigma2;
        float dD = two_r * dr_z;

        float dNx = dr_z * x.x + a;
        float dlx = (dNx * D - N_x * dD) * inv_D2;

        float dly = -x.y * dr_z * inv_r2;

        float dNz = dr_z * x.z + r;
        float dlz = (dNz * D - N_z * dD) * inv_D2;

        float dl_p = dlx * p.x + dly * p.y + dlz * p.z;
        dp.z = 0.5f * df * kappa2 + fk * dl_p;
    }

    return dp;
}

__device__ vec4 compute_dp(const vec4& x, const vec4& p) {
    float r = get_kerr_r(x);
    float sigma = get_kerr_sigma(x, r);
    float f = 2.0f * BLACKHOLE_MASS * r / sigma;
    vec4 l = get_kerr_l_mu(x, r, 1);
    float kappa = eta_contract(l, p);
    return compute_dp(x, p, r, sigma, f, l, kappa);
}

// ============================================
// RK4 інтегратор для геодезичних
// Метричні дані (r, σ, f, l, κ) обчислюються один раз
// на стадію і передаються в velocity та dp
// ============================================
__device__ void hamiltonian_step(vec4& x, vec4& p, vec4& v_out, float dlambda) {
    float h2 = dlambda * 0.5f;
    float h6 = dlambda / 6.0f;

    // Акумулятори — замість зберігання v1..v4, dp1..dp4 окремо
    vec4 dx_sum = {0,0,0,0};
    vec4 dp_sum = {0,0,0,0};

    // Тимчасові для метрики (реюзаються між стадіями)
    float r, s, f, kappa;
    vec4 l, v, dpv;

    // --- k1: metric at (x, p) ---
    r = get_kerr_r(x);
    s = get_kerr_sigma(x, r);
    f = 2.0f * BLACKHOLE_MASS * r / s;
    l = get_kerr_l_mu(x, r, 1);
    kappa = eta_contract(l, p);
    v   = compute_velocity(p, f, l, kappa);
    dpv = compute_dp(x, p, r, s, f, l, kappa);
    v_out = v;
    dx_sum = v;                         // вага 1
    dp_sum = dpv;

    // --- k2: metric at (x + v·h/2, p + dp·h/2) ---
    vec4 xt = x + v * h2;
    vec4 pt = p + dpv * h2;
    // r, s, f, l, kappa, v, dpv від k1 — мертві після цього

    r = get_kerr_r(xt);
    s = get_kerr_sigma(xt, r);
    f = 2.0f * BLACKHOLE_MASS * r / s;
    l = get_kerr_l_mu(xt, r, 1);
    kappa = eta_contract(l, pt);
    v   = compute_velocity(pt, f, l, kappa);
    dpv = compute_dp(xt, pt, r, s, f, l, kappa);
    dx_sum = dx_sum + v * 2.0f;        // вага 2
    dp_sum = dp_sum + dpv * 2.0f;

    // --- k3: metric at (x + v·h/2, p + dp·h/2) ---
    xt = x + v * h2;
    pt = p + dpv * h2;

    r = get_kerr_r(xt);
    s = get_kerr_sigma(xt, r);
    f = 2.0f * BLACKHOLE_MASS * r / s;
    l = get_kerr_l_mu(xt, r, 1);
    kappa = eta_contract(l, pt);
    v   = compute_velocity(pt, f, l, kappa);
    dpv = compute_dp(xt, pt, r, s, f, l, kappa);
    dx_sum = dx_sum + v * 2.0f;        // вага 2
    dp_sum = dp_sum + dpv * 2.0f;

    // --- k4: metric at (x + v·h, p + dp·h) ---
    xt = x + v * dlambda;
    pt = p + dpv * dlambda;

    r = get_kerr_r(xt);
    s = get_kerr_sigma(xt, r);
    f = 2.0f * BLACKHOLE_MASS * r / s;
    l = get_kerr_l_mu(xt, r, 1);
    kappa = eta_contract(l, pt);
    v   = compute_velocity(pt, f, l, kappa);
    dpv = compute_dp(xt, pt, r, s, f, l, kappa);
    dx_sum = dx_sum + v;               // вага 1
    dp_sum = dp_sum + dpv;

    // Фінал — потрібні тільки акумулятори
    x = x + dx_sum * h6;
    p = p + dp_sum * h6;
}

__device__ float compute_doppler_factor(vec4 U_gas, vec4 k_photon, vec4& pos) {
    float r = get_kerr_r(pos);
    float f = get_kerr_bend_f(pos, r);
    vec4 l = get_kerr_l_mu(pos, r, 1);  // l_t = -1 (коваріантний)

    // η(U, k) — метрика Мінковського
    float eta_Uk = -U_gas.t * k_photon.t
                 + U_gas.x * k_photon.x
                 + U_gas.y * k_photon.y
                 + U_gas.z * k_photon.z;

    // l_μ U^μ (l.t вже = -1)
    float l_dot_U = l.t * U_gas.t + l.x * U_gas.x + l.y * U_gas.y + l.z * U_gas.z;
    float l_dot_k = l.t * k_photon.t + l.x * k_photon.x + l.y * k_photon.y + l.z * k_photon.z;

    // g(U, k) = η(U,k) + f·(l·U)(l·k)
    float g_Uk = eta_Uk + f * l_dot_U * l_dot_k;

    // g_Uk має бути < 0 для фізичної ситуації
    // При edge-on промінь ко-рухається з газом → g_Uk → 0 (не баг, а фізика)
    if (g_Uk >= 0.0f) {
        return -1.0f;  // Дійсно нефізична зона (просторовоподібний k)
    }

    // D = E_obs / E_emit = 1 / (-g_Uk)
    // Clamp: g_Uk → 0 дає D → ∞, обмежуємо до D_max = 10
    float D = -1.0f / fminf(g_Uk, -0.1f);
    return D;
}
__device__ vec4 calculate_disk_4velocity_ks(const vec4& pos, float r, float a, float M) {
    float sqrtM = sqrtf(M);
    float omega = sqrtM / (r * sqrtf(r) + a * sqrtM);

    // Для газу на диску завжди використовуємо проекцію на екватор
    // Швидкість газу визначена на y = 0
    vec4 V = {1.0f, -pos.z * omega, 0.0f, pos.x * omega};

    // ВИПРАВЛЕННЯ: Повна формула для f
    float f = get_kerr_bend_f(pos, r);

    // ВИПРАВЛЕННЯ: Повна формула для l·V (без екваторіального спрощення)
    vec4 l = get_kerr_l_mu(pos, r, 1);
    float k_dot_V = l.t * V.t + l.x * V.x + l.y * V.y + l.z * V.z;

    // ВИПРАВЛЕННЯ: Правильна формула для η(V,V)
    float eta_VV = -V.t * V.t + V.x * V.x + V.y * V.y + V.z * V.z;
    // = -1 + (pos.z² + pos.x²) * ω²

    float g_VV = eta_VV + f * k_dot_V * k_dot_V;

    // g_VV має бути < 0 для часоподібного вектора
    // Якщо g_VV >= 0 — V просторовоподібний (нефізична зона, наприклад ергосфера без обертання)
    if (g_VV >= 0.0f) {
        return {0.0f, 0.0f, 0.0f, 0.0f};
    }
    // Clamp: при g_VV → 0⁻ норма вибухає — обмежуємо
    g_VV = fminf(g_VV, -0.01f);

    float norm = 1.0f / sqrtf(-g_VV);
    return {V.t * norm, V.x * norm, V.y * norm, V.z * norm};
}

// ============================================
// Page-Thorne (1974) analytic flux for Novikov-Thorne thin disk
// F(r) ∝ 1/(x²·D) · [x - x₀ - (3a/2)·ln(x/x₀) - Σ cᵢ·ln((x-xᵢ)/(x₀-xᵢ))]
// where x=√r, D=x³-3x+2a, xᵢ = roots of x³-3x+2a=0
// Coefficients cᵢ and roots precomputed in d_nt (constant memory)
// ============================================
__device__ float page_thorne_flux(float r) {
    float x = sqrtf(r);
    // F = Ṁ·f/(4πr), f ∝ 1/(x²·(x³-3x+2a)) → F ∝ 1/(x⁴·(...)); асимптотика F ∝ r⁻³
    float D = x * x * x * x * (x * x * x - 3.0f * x + 2.0f * d_blackholeSpin);
    if (D < 1e-10f) return 0.0f;

    float bracket = x - d_nt.x0
                  - 1.5f * d_blackholeSpin * logf(x / d_nt.x0)
                  - d_nt.c1 * logf(fabsf((x - d_nt.x1) / (d_nt.x0 - d_nt.x1)))
                  - d_nt.c2 * logf(fabsf((x - d_nt.x2) / (d_nt.x0 - d_nt.x2)))
                  - d_nt.c3 * logf(fabsf((x - d_nt.x3) / (d_nt.x0 - d_nt.x3)));

    return fmaxf(bracket / D, 0.0f);
}

// Щільність (коефіцієнт поглинання в системі газу, без 1/D) у точці pos.
// noiseOut — значення текстури/шуму, потрібне ще й для модуляції температури.
__device__ float disk_density(const vec4& pos, float isco, float& noiseOut) {
    noiseOut = 0.0f;
    float r = get_kerr_r(pos);

    // Плавні краї диска (smoothstep замість різкого відсікання)
    // Внутрішній край: строго від ISCO (не раніше!)
    float innerFade = smoothstep(isco, isco + 0.3f, r);
    // Зовнішній край: плавний перехід
    float outerFade = 1.0f - smoothstep(DISK_OUTER - 1.0f, DISK_OUTER, r);
    float edgeFade = innerFade * outerFade;
    if (edgeFade < 0.001f) return 0.0f;

    // Shakura-Sunyaev: товщина росте з радіусом H(r) ∝ r^(9/8)
    float H = disk_scale_height(fmaxf(r, isco), isco);

    // Гауссівський профіль по висоті (плавний, без смуг)
    float heightFalloff = expf(-0.5f * pow2(pos.y / H));
    if (heightFalloff < 0.01f) return 0.0f;

    // Об'ємна щільність: Shakura-Sunyaev (region b, gas pressure + e⁻ scattering)
    // Σ ∝ r^(-3/5) · f^(3/5),  H ∝ r^(9/8)
    // ρ₀ = Σ/(√2π·H) ∝ r^(-3/5 - 9/8) · f^(3/5) = r^(-69/40) · f^(3/5)
    // f(r) = 1 - √(r_isco/r) — zero-torque inner boundary condition
    float f_isco = fmaxf(1.0f - sqrtf(isco / r), 0.0f);
    float noise = d_useDiskTexture ? sample_disk_texture(pos) : sample_3d_noise(pos);
    noiseOut = noise;
    float noiseModulation = d_useDiskTexture ? (0.3f + 0.7f * noise) : (0.8f + 0.2f * noise);
    // Нормування 3.0 (раніше 2.0) відкаліброване так, щоб після виправлення інтеграції
    // прозорий диск мав ту саму середню яскравість, що й раніше (стара схема давала більше τ)
    float density = d_densityScale * noiseModulation * 3.0f
                  * powf(isco / fmaxf(r, isco), 69.0f / 40.0f)
                  * powf(f_isco, 3.0f / 5.0f)
                  * heightFalloff * edgeFade;
    return density > 0.001f ? density : 0.0f;
}

// Доплерівський фактор D і спостережувана базова температура T_obs = D·T_NT у точці pos
// (без модуляції текстурою). Дорого (Керр, Доплер, потік Page-Thorne) — раз на відрізок.
// Повертає false у нефізичній зоні (тоді внесок не рахуємо).
__device__ bool disk_source_params(const vec4& pos, const vec4& rayDir,
                                   float& dopplerFactor, float& baseObservedTemp) {
    float r = get_kerr_r(pos);
    if (r < event_horizon()) return false;

    // 4-швидкість газу (Кеплерова орбіта в Керрі)
    // Газ фізично на екваторі → метрику для U та Допплера рахуємо при y=0
    // (при y≠0 метрика Керра дає g_VV≈0, що вбиває нормалізацію при edge-on)
    vec4 gas_pos = pos;
    gas_pos.y = 0.0f;
    vec4 U_gas = calculate_disk_4velocity_ks(gas_pos, r, d_blackholeSpin, BLACKHOLE_MASS);

    // Перевірка валідності 4-швидкості (нефізична зона — не рендеримо)
    if (!isfinite(U_gas.t) || !isfinite(U_gas.x) || !isfinite(U_gas.z) || U_gas.t <= 0.0f) {
        return false;
    }

    // Доплерівський фактор (D)
    dopplerFactor = compute_doppler_factor(U_gas, rayDir, gas_pos);
    if (dopplerFactor < 0.0f) return false;  // Нефізична зона
    dopplerFactor = fminf(dopplerFactor, 5.0f);  // Clamp: D>5 нефізичний для диска

    // Температурний профіль Novikov-Thorne (Page & Thorne 1974)
    float flux_nt = page_thorne_flux(r);
    float baseTemp = d_diskTempMax * powf(fmaxf(flux_nt / d_nt.flux_max, 0.001f), 0.25f);
    baseObservedTemp = baseTemp * dopplerFactor;
    return true;
}


//__device__ vec4 bendRay(const vec4& rd, const vec4& p, float distToHole) {
//    // Напрямок до центру чорної діри
//    float3 toCenter = normalize(p * (-1.0f));
//
//    // Сила гравітації ~ 1/r²
//    float bendAmount = BEND_STRENGTH / (distToHole * distToHole);
//    bendAmount = fminf(bendAmount, 0.5f);  // обмеження
//    // Додаємо викривлення
//    return normalize(make_float3(rd.x,rd.y,rd.z) + (toCenter * bendAmount));
//}

// Ініціалізація нульового 4-вектора для метрики Керра-Шилда
// g_μν k^μ k^ν = 0
__device__ vec4 init_null_vector(const vec4& x, const float3& raydir) {
    float r = get_kerr_r(x);
    float f = get_kerr_bend_f(x, r);
    vec4 l = get_kerr_l_mu(x, r, 1);  // коваріантний l_μ для метрики

    // α = l_space · raydir
    float alpha = l.x * raydir.x + l.y * raydir.y + l.z * raydir.z;

    // Квадратне рівняння: (f-1)(k^t)² - 2f·α·k^t + (1 + f·α²) = 0
    // Розв'язок для фотона що рухається вперед у часі:
    // k^t = (√(1 - f(1-α²)) - f·α) / (1 - f)
    float discriminant = 1.0f - f * (1.0f - alpha * alpha);
    float k_t;

    if (fabsf(1.0f - f) < 1e-6f) {
        // Граничний випадок f ≈ 1 (біля горизонту)
        k_t = (1.0f + f * alpha * alpha) / (2.0f * f * alpha);
    } else {
        k_t = (sqrtf(fmaxf(discriminant, 0.0f)) - f * alpha) / (1.0f - f);
    }

    return {k_t, raydir.x, raydir.y, raydir.z};
}

// Об'ємна інтеграція диска вздовж відрізка, який промінь реально пройшов за крок a → b.
// Рівняння переносу dI/ds = -α·I + α·S, на кожному підкроці ΔI = S_k·(1 - e^{-τ_k}).
// D і температура NT змінюються з r повільно — рахуються раз у середині відрізка (дорого:
// Керр, Доплер, потік Page-Thorne). Щільність, модуляція текстурою і S = B(T_obs)
// рахуються на кожному підкроці (дешево). Підкроки роздільно покривають зміну по висоті
// (~H/2) і вздовж площини (~0.2M, масштаб деталей текстури).
// Сума Δλ_k дорівнює кроку — шлях не губиться і не рахується двічі.
__device__ void integrate_disk_segment(const vec4& a, const vec4& b, const vec4& dir,
                                       float dlambda, float isco, float4& acc) {
    vec4 mid = (a + b) * 0.5f;
    float r_mid = get_kerr_r(mid);
    if (r_mid < isco * 0.9f || r_mid > DISK_OUTER * 1.1f) return;

    // Швидке відсікання: обидва кінці по один бік шару і за межею гауссіани (~3H)
    float H = disk_scale_height(fmaxf(r_mid, isco), isco);
    float slab = 3.1f * H;
    if ((a.y > slab && b.y > slab) || (a.y < -slab && b.y < -slab)) return;

    float dy = fabsf(b.y - a.y);
    float dxz = length(make_float2(b.x - a.x, b.z - a.z));
    int n = 1 + (int)ceilf(dy / (0.5f * H)) + (int)ceilf(dxz / 0.2f);
    n = min(n, 48);
    float dt = dlambda / (float)n;

    float D, T_base;
    bool paramsReady = false;
    for (int k = 0; k < n; k++) {
        vec4 pos = a + (b - a) * (((float)k + 0.5f) / (float)n);
        float noise;
        float rho = disk_density(pos, isco, noise);
        if (rho <= 0.0f) continue;

        // Дорогі параметри — ліниво, лише якщо на відрізку є речовина
        if (!paramsReady) {
            if (!disk_source_params(mid, dir, D, T_base)) return;
            paramsReady = true;
        }

        // Texture modulates local temperature (turbulence → T fluctuations)
        float tempModulation = d_useDiskTexture ? (0.7f + 0.3f * noise) : 1.0f;
        float T_obs = T_base * tempModulation;

        // Source function: S = B(T_obs) — закон Кірхгофа
        // B_bol ∝ T_obs⁴ (Stefan-Boltzmann); T_obs = D·T_emit — включає beaming (D⁴)
        float x = T_obs / d_diskTempMax;
        float3 S = blackbody(T_obs) * (x * x * x * x) * d_exposure;

        // τ = α_comoving · ds_comoving, ds_comoving = dλ / (D · k^t); 1/k^t ≈ const
        float Tr = expf(-rho * dt / D);
        float3 emission = S * (1.0f - Tr);

        // Front-to-back: w — накопичена пропускна здатність
        acc.x += emission.x * acc.w;
        acc.y += emission.y * acc.w;
        acc.z += emission.z * acc.w;
        acc.w *= Tr;
        if (acc.w < 0.01f) return;
    }
}

__device__ float3 rayMarchLoop(const float3& rayorigin, const float3& raydir) {
    vec4 x = {0.0f, rayorigin.x, rayorigin.y, rayorigin.z};
    vec4 k_up = init_null_vector(x, raydir);  // Правильна ініціалізація для Керра

    // Ініціалізація імпульсу p_μ = g_μν k^ν
    // Kerr-Schild: g_μν = η_μν + f·l_μ·l_ν
    // p_μ = η_μν k^ν + f·l_μ·(l_ν k^ν)
    float r_init = get_kerr_r(x);
    float sigma_init = get_kerr_sigma(x, r_init);
    float f_init = 2.0f * BLACKHOLE_MASS * r_init / sigma_init;
    vec4 l_init = get_kerr_l_mu(x, r_init, 1);
    float l_dot_k = l_init.t * k_up.t + l_init.x * k_up.x + l_init.y * k_up.y + l_init.z * k_up.z;
    float fl = f_init * l_dot_k;
    vec4 p = {-k_up.t + fl * l_init.t,
               k_up.x + fl * l_init.x,
               k_up.y + fl * l_init.y,
               k_up.z + fl * l_init.z};

    // ISCO - мінімальний радіус диска (фізично коректний)
    float ISCO = calculate_isco(d_blackholeSpin);
    float r_h = event_horizon();
    float r_ph = calculate_photon_sphere(d_blackholeSpin, BLACKHOLE_MASS, true);

    // Накопичення кольору (RGB + Transmittance)
    float4 accumulatedColor = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
    vec4 v = compute_velocity(x, p);
    bool escaped = false;

    // Adaptive step: H-controller state
    float stepSize = fminf(get_kerr_r(x) * 0.03f, 0.3f);
    float prev_r = get_kerr_r(x);
    float H_prev = 0.0f;   // Hamiltonian at init (exactly 0 for null geodesic)
    int stall_count = 0;
    float min_r = prev_r;  // Мінімальний r вздовж траєкторії — для LOD mipmapping

    for (int i = 0; i < MAX_STEPS; i++) {
        float r = get_kerr_r(x);

        // Capture: промінь перетнув горизонт
        if (r < r_h) break;
        if (r < min_r) min_r = r;

        // Trapping: промінь застряг на фотонній орбіті (|Δr| ≈ 0)
        float dr_abs = fabsf(r - prev_r);
        if (i > 10 && dr_abs < 1e-4f * stepSize) {
            if (++stall_count > 20) break;
        } else {
            stall_count = 0;
        }
        prev_r = r;

        v = compute_velocity(x, p);

        // H-controller: ΔH per step (не абсолютний H — той акумулює drift)
        // H = ½ p_μ v^μ ≡ 0 для фотона; |ΔH| → помилка останнього кроку
        if (i > 0) {
            float H_cur = 0.5f * (p.t * v.t + p.x * v.x + p.y * v.y + p.z * v.z);
            float dH = fabsf(H_cur - H_prev);
            H_prev = H_cur;
            const float dH_target = 1e-4f;
            float step_factor = sqrtf(dH_target / (dH + 1e-10f));
            step_factor = fminf(fmaxf(step_factor, 0.3f), 2.0f);
            stepSize *= step_factor;
            stepSize = fmaxf(stepSize, r * 0.001f);  // мінімум пропорційний r
        }

        // Step upper bound: пропорційно до r
        stepSize = fminf(stepSize, r * 0.06f);

        // Photon sphere / horizon proximity: малі кроки в зоні сепаратриси
        // Біля фотонної сфери траєкторії експоненціально чутливі до помилок —
        // крок пропорційний відстані до горизонту, градієнт по глибині
        float r_margin = r - r_h;
        if (r < r_ph * 1.5f) {
            float depth = (r_ph * 1.5f - r) / (r_ph * 1.5f - r_h);
            float coeff = 0.04f * (1.0f - depth) + 0.005f * depth;
            stepSize = fminf(stepSize, r_margin * coeff);
        }

        // SDF constraint: не перескочити диск (velocity-corrected)
        float sdf_disk = fabsf(sdAccretionDisk(make_float3(x.x, x.y, x.z)));
        float H = disk_scale_height(fmaxf(r, ISCO), ISCO);
        float v_mag = length(make_float3(v.x, v.y, v.z));
        float safe_sdf_step = sdf_disk / fmaxf(v_mag, 1.0f);
        if (safe_sdf_step < stepSize) {
            stepSize = fmaxf(safe_sdf_step * 0.5f, H * 0.5f / fmaxf(v_mag, 1.0f));
        }

        // Крок фізики (оновлює x та p)
        vec4 x_old = x;
        vec4 v_old = v;
        hamiltonian_step(x, p, v, stepSize);

        // Інтеграція диска вздовж щойно пройденого відрізка
        integrate_disk_segment(x_old, x, v_old, stepSize, ISCO, accumulatedColor);

        // Перевірка прозорості (оптимізація)
        if (accumulatedColor.w < 0.01f) break;

        // Post-step capture: зловити тунелювання через горизонт
        float r_after = get_kerr_r(x);
        if (r_after < r_h) break;

        // Перевірка виходу за межі
        if (r_after > MAX_DIST) {
            escaped = true;
            break;
        }
    }

    // Фінальний композитинг
    float3 background;
    if (escaped) {
        vec4 v_escape = compute_velocity(x, p);
        if (d_useBackgroundTexture) {
            // LOD 1: близькість до фотонної сфери (екстремальне лінзування)
            float lensing = 1.0f - smoothstep(r_ph * 1.01f, r_ph * 4.0f, min_r);
            float proximity_lod = 6.0f * lensing;

            // LOD 2: кут відхилення променя (гравітаційне спотворення текстури)
            // Великий кут → сусідні пікселі семплять далекі ділянки текстури → аліасинг
            float3 v_esc_dir = normalize(make_float3(v_escape.x, v_escape.y, v_escape.z));
            float cos_defl = dot(normalize(raydir), v_esc_dir);
            float deflection = acosf(fmaxf(-1.0f, fminf(1.0f, cos_defl)));
            float defl_lod = deflection * (4.0f / 3.14159265f);  // 0° → 0, 180° → 4

            float lod = fmaxf(proximity_lod, defl_lod);
            background = sample_bg_texture(v_escape, lod);
        } else {
            background = make_float3(0.01f, 0.01f, 0.02f);
        }
    } else {
        background = make_float3(0.0f, 0.0f, 0.0f);     // Чорна діра
    }

    return make_float3(
        accumulatedColor.x + background.x * accumulatedColor.w,
        accumulatedColor.y + background.y * accumulatedColor.w,
        accumulatedColor.z + background.z * accumulatedColor.w
    );
}
// ============================================
// КРОК 1: Генерація напрямку променя з камери
// ============================================

__device__ float3 generateRayDirection(float x, float y, int width, int height) {
    // Нормалізовані координати екрану [-1, 1]
    float u = 2.0f * x / width - 1.0f;
    float v = (1.0f - 2.0f * y / height) / d_camera.aspectRatio;  // Flip Y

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
    float4* accumBuffer,
    int width,
    int height,
    unsigned int sampleCount
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int idx = y * width + x;

    // TAA jitter - субпіксельне зміщення (Halton-like sequence)
    float jitterX = 0.0f, jitterY = 0.0f;
    if (d_enableTAA) {
        unsigned int seed = x + y * width + d_frameCount * 15485863;
        jitterX = hash(seed) - 0.5f;
        jitterY = hash(seed + 1) - 0.5f;
    }

    float3 ro = d_camera.position;
    float3 rd = generateRayDirection(x + 0.5f + jitterX, y + 0.5f + jitterY, width, height);
    float3 color = rayMarchLoop(ro, rd);

    // Накопичення (інкрементальне усереднення)
    if (sampleCount == 1) {
        accumBuffer[idx] = make_float4(color.x, color.y, color.z, 1.0f);
    } else {
        float4 prev = accumBuffer[idx];
        float weight = 1.0f / (float)sampleCount;
        accumBuffer[idx] = make_float4(
            prev.x + (color.x - prev.x) * weight,
            prev.y + (color.y - prev.y) * weight,
            prev.z + (color.z - prev.z) * weight,
            1.0f
        );
    }

    float4 accum = accumBuffer[idx];

    // Тонмапінг після акумуляції (TAA усереднює лінійні значення)
    if (d_tonemap) {
        float3 t = aces_tonemap(make_float3(accum.x, accum.y, accum.z));
        accum = make_float4(t.x, t.y, t.z, 1.0f);
    }

    // Конвертуємо в RGBA8
    unsigned char cr = (unsigned char)(fminf(fmaxf(accum.x, 0.0f), 1.0f) * 255.0f);
    unsigned char cg = (unsigned char)(fminf(fmaxf(accum.y, 0.0f), 1.0f) * 255.0f);
    unsigned char cb = (unsigned char)(fminf(fmaxf(accum.z, 0.0f), 1.0f) * 255.0f);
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

static unsigned int s_frameCount = 0;

// Перевірка чи камера змінилась
static bool cameraChanged(const Camera& a, const Camera& b) {
    const float eps = 1e-5f;
    return fabsf(a.position.x - b.position.x) > eps ||
           fabsf(a.position.y - b.position.y) > eps ||
           fabsf(a.position.z - b.position.z) > eps ||
           fabsf(a.forward.x - b.forward.x) > eps ||
           fabsf(a.forward.y - b.forward.y) > eps ||
           fabsf(a.forward.z - b.forward.z) > eps;
}

static bool s_blackbodyInitialized = false;
static bool s_ntInitialized = false;

// ISCO (CPU version for precomputation)
static float calculate_isco_cpu(float a) {
    float sign = (a >= 0.0f) ? 1.0f : -1.0f;
    float abs_a = fabsf(a);
    float z1 = 1.0f + powf(1.0f - abs_a * abs_a, 1.0f / 3.0f)
              * (powf(1.0f + abs_a, 1.0f / 3.0f) + powf(1.0f - abs_a, 1.0f / 3.0f));
    float z2 = sqrtf(3.0f * abs_a * abs_a + z1 * z1);
    return 3.0f + z2 - sign * sqrtf((3.0f - z1) * (3.0f + z1 + 2.0f * z2));
}

// Precompute Novikov-Thorne constants (roots, coefficients, peak flux)
static void initNovikovThorne() {
    const float a = s_blackholeSpin;
    const float r_isco = calculate_isco_cpu(a);

    NTConstants nt;
    nt.x0 = sqrtf(r_isco);

    // Three roots of x³ - 3x + 2a = 0 (trigonometric solution for depressed cubic)
    float acos_a = acosf(fminf(fmaxf(a, -1.0f), 1.0f));
    nt.x1 = 2.0f * cosf((acos_a - 3.14159265358979f) / 3.0f);
    nt.x2 = 2.0f * cosf((acos_a + 3.14159265358979f) / 3.0f);
    nt.x3 = -2.0f * cosf(acos_a / 3.0f);

    // Coefficients: cᵢ = 3(xᵢ - a)² / (xᵢ · ∏ⱼ≠ᵢ(xᵢ - xⱼ))
    float roots[3] = {nt.x1, nt.x2, nt.x3};
    float coeffs[3];
    for (int i = 0; i < 3; i++) {
        float xi = roots[i];
        float num = 3.0f * (xi - a) * (xi - a);
        float den = xi;
        for (int j = 0; j < 3; j++) {
            if (j != i) den *= (xi - roots[j]);
        }
        coeffs[i] = (fabsf(den) > 1e-8f) ? num / den : 0.0f;
    }
    nt.c1 = coeffs[0];
    nt.c2 = coeffs[1];
    nt.c3 = coeffs[2];

    // Find peak flux by sampling (for normalization: T = T_max * (F/F_max)^0.25)
    nt.flux_max = 0.0f;
    for (int i = 1; i < 10000; i++) {
        float r = r_isco + 0.01f + ((float)DISK_OUTER - r_isco - 0.01f) * i / 9999.0f;
        float x = sqrtf(r);
        float D = x * x * x * x * (x * x * x - 3.0f * x + 2.0f * a);
        if (D < 1e-10f) continue;

        float bracket = x - nt.x0 - 1.5f * a * logf(x / nt.x0)
                       - nt.c1 * logf(fabsf((x - nt.x1) / (nt.x0 - nt.x1)))
                       - nt.c2 * logf(fabsf((x - nt.x2) / (nt.x0 - nt.x2)))
                       - nt.c3 * logf(fabsf((x - nt.x3) / (nt.x0 - nt.x3)));

        float flux = bracket / D;
        if (flux > nt.flux_max) nt.flux_max = flux;
    }
    if (nt.flux_max < 1e-10f) nt.flux_max = 1.0f; // fallback

    cudaMemcpyToSymbol(d_nt, &nt, sizeof(NTConstants));
    s_ntInitialized = true;
}

static void initBlackbodyTexture() {
    // 1. Генеруємо LUT на CPU
    const int N = 512;
    float4 lut[N];
    for (int i = 0; i < N; i++) {
        float temp = 1000.0f + 39000.0f * i / (N - 1);
        float t = temp / 100.0f;
        float r, g, b;

        if (temp < 6600.0f) r = 1.0f;
        else r = fminf(329.698727446f * powf(t - 55.0f, -0.1332047592f) / 255.0f, 1.0f);

        if (temp < 6600.0f) g = fmaxf((99.4708025861f * logf(t) - 161.1195681661f) / 255.0f, 0.0f);
        else g = fminf(288.1221695283f * powf(t - 50.0f, -0.0755148492f) / 255.0f, 1.0f);

        if (temp >= 6600.0f) b = 1.0f;
        else if (temp <= 1900.0f) b = 0.0f;
        else b = fmaxf((138.5177312231f * logf(t - 10.0f) - 305.0447927307f) / 255.0f, 0.0f);

        lut[i] = make_float4(r, g, b, 1.0f);
    }

    // 2. cudaArray
    cudaChannelFormatDesc desc = cudaCreateChannelDesc<float4>();
    cudaArray_t arr;
    cudaMallocArray(&arr, &desc, N);
    cudaMemcpy2DToArray(arr, 0, 0, lut, N * sizeof(float4), N * sizeof(float4), 1, cudaMemcpyHostToDevice);

    // 3. Texture object
    cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = arr;

    cudaTextureDesc texDesc = {};
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.filterMode = cudaFilterModeLinear;
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = 1;

    cudaTextureObject_t texObj = 0;
    cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr);

    // 4. Копіюємо handle на GPU
    cudaMemcpyToSymbol(BlackbodySampler, &texObj, sizeof(cudaTextureObject_t));
    s_blackbodyInitialized = true;
}

cudaTextureObject_t createCudaTexture(const unsigned char* data, int width, int height){
    cudaChannelFormatDesc desc = cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned);
    cudaArray_t arr;
    cudaMallocArray(&arr, &desc, width, height);
    cudaMemcpy2DToArray(arr, 0, 0, data,
                        width * 4 * sizeof(unsigned char),
                        width * 4 * sizeof(unsigned char),
                        height, cudaMemcpyHostToDevice);

    // Texture object
    cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = arr;

    cudaTextureDesc texDesc = {};
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.filterMode = cudaFilterModeLinear;
    texDesc.readMode = cudaReadModeNormalizedFloat;  // uchar [0,255] -> float [0,1]
    texDesc.normalizedCoords = 1;

    cudaTextureObject_t texObj = 0;
    cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr);
    return texObj;
}

// Mipmapped texture: CPU-side mip generation + cudaMipmappedArray + trilinear filtering
cudaTextureObject_t createCudaMipmappedTexture(const unsigned char* data, int width, int height) {
    // Кількість mip-рівнів
    int maxDim = (width > height) ? width : height;
    int numLevels = 1;
    while ((1 << numLevels) < maxDim) numLevels++;
    numLevels++; // Include level 0

    // Генерація mip-chain на CPU
    // Level 0 = original data
    std::vector<std::vector<unsigned char>> mipData(numLevels);
    std::vector<int> mipW(numLevels), mipH(numLevels);
    mipW[0] = width;
    mipH[0] = height;
    mipData[0].assign(data, data + width * height * 4);

    for (int lvl = 1; lvl < numLevels; lvl++) {
        int pw = mipW[lvl - 1], ph = mipH[lvl - 1];
        int w = (pw > 1) ? pw / 2 : 1;
        int h = (ph > 1) ? ph / 2 : 1;
        mipW[lvl] = w;
        mipH[lvl] = h;
        mipData[lvl].resize(w * h * 4);
        const unsigned char* src = mipData[lvl - 1].data();
        unsigned char* dst = mipData[lvl].data();
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int sx = x * 2, sy = y * 2;
                // Box filter 2x2 (clamp edges)
                int sx1 = (sx + 1 < pw) ? sx + 1 : sx;
                int sy1 = (sy + 1 < ph) ? sy + 1 : sy;
                for (int c = 0; c < 4; c++) {
                    int sum = (int)src[(sy * pw + sx) * 4 + c]
                            + (int)src[(sy * pw + sx1) * 4 + c]
                            + (int)src[(sy1 * pw + sx) * 4 + c]
                            + (int)src[(sy1 * pw + sx1) * 4 + c];
                    dst[(y * w + x) * 4 + c] = (unsigned char)(sum / 4);
                }
            }
        }
    }

    // Створення cudaMipmappedArray
    cudaChannelFormatDesc desc = cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned);
    cudaExtent extent = make_cudaExtent(width, height, 0);
    cudaMipmappedArray_t mipmapArray;
    cudaMallocMipmappedArray(&mipmapArray, &desc, extent, numLevels);

    // Копіювання кожного mip-рівня
    for (int lvl = 0; lvl < numLevels; lvl++) {
        cudaArray_t levelArray;
        cudaGetMipmappedArrayLevel(&levelArray, mipmapArray, lvl);
        cudaMemcpy2DToArray(levelArray, 0, 0,
                            mipData[lvl].data(),
                            mipW[lvl] * 4 * sizeof(unsigned char),
                            mipW[lvl] * 4 * sizeof(unsigned char),
                            mipH[lvl],
                            cudaMemcpyHostToDevice);
    }

    // Resource descriptor
    cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypeMipmappedArray;
    resDesc.res.mipmap.mipmap = mipmapArray;

    // Texture descriptor: trilinear + wrap horizontal
    cudaTextureDesc texDesc = {};
    texDesc.addressMode[0] = cudaAddressModeWrap;   // U: equirectangular wrap
    texDesc.addressMode[1] = cudaAddressModeClamp;   // V: clamp poles
    texDesc.filterMode = cudaFilterModeLinear;        // Bilinear within level
    texDesc.mipmapFilterMode = cudaFilterModeLinear;  // Linear between levels (trilinear)
    texDesc.readMode = cudaReadModeNormalizedFloat;
    texDesc.normalizedCoords = 1;
    texDesc.maxMipmapLevelClamp = (float)(numLevels - 1);

    cudaTextureObject_t texObj = 0;
    cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr);
    return texObj;
}

extern "C" void initTexture(const unsigned char* data, int width, int height, TextureSlot texSlot) {
    if (s_texInitialized[texSlot]) return;

    cudaTextureObject_t texObj;
    if (texSlot == tex_background) {
        texObj = createCudaMipmappedTexture(data, width, height);
    } else {
        texObj = createCudaTexture(data, width, height);
    }

    cudaMemcpyToSymbol(g_textures, &texObj, sizeof(cudaTextureObject_t), texSlot *sizeof(cudaTextureObject_t));
    s_texInitialized[texSlot] = true;
}

extern "C" void setUseDiskTexture(int useTexture) {
    cudaMemcpyToSymbol(d_useDiskTexture, &useTexture, sizeof(int));
}

extern "C" void setUseBackgroundTexture(int useTexture) {
    cudaMemcpyToSymbol(d_useBackgroundTexture, &useTexture, sizeof(int));
}

static bool s_taaEnabled = true;

extern "C" void setEnableTAA(int enable) {
    s_taaEnabled = (enable != 0);
    cudaMemcpyToSymbol(d_enableTAA, &enable, sizeof(int));
}

extern "C" void setDiskTempMax(float temp) {
    cudaMemcpyToSymbol(d_diskTempMax, &temp, sizeof(float));
}

extern "C" void setExposure(float exposure) {
    cudaMemcpyToSymbol(d_exposure, &exposure, sizeof(float));
}

extern "C" void setBlackholeSpin(float spin) {
    s_blackholeSpin = spin;
    cudaMemcpyToSymbol(d_blackholeSpin, &spin, sizeof(float));
    // Перерахувати Novikov-Thorne константи для нового спіну
    s_ntInitialized = false;
}

extern "C" void setDiskH0(float h0) {
    cudaMemcpyToSymbol(d_diskH0, &h0, sizeof(float));
}

extern "C" void setDensityScale(float s) {
    cudaMemcpyToSymbol(d_densityScale, &s, sizeof(float));
}

extern "C" void setTonemap(int enable) {
    cudaMemcpyToSymbol(d_tonemap, &enable, sizeof(int));
}

extern "C" void launchCudaRender(
    cudaSurfaceObject_t surface,
    int width,
    int height,
    const Camera& camera
) {
    if (!s_blackbodyInitialized) initBlackbodyTexture();
    if (!s_ntInitialized) initNovikovThorne();

    updateCudaCamera(camera);
    cudaMemcpyToSymbol(d_frameCount, &s_frameCount, sizeof(unsigned int));
    s_frameCount++;

    // Управління буфером акумуляції
    bool needReset = false;

    // Resize буфера якщо потрібно
    if (d_accumWidth != width || d_accumHeight != height) {
        if (d_accumBuffer) {
            cudaFree(d_accumBuffer);
        }
        cudaMalloc(&d_accumBuffer, width * height * sizeof(float4));
        d_accumWidth = width;
        d_accumHeight = height;
        needReset = true;
    }

    // Скидаємо акумуляцію якщо камера змінилась
    if (cameraChanged(camera, d_prevCamera)) {
        needReset = true;
    }
    d_prevCamera = camera;

    if (needReset || !s_taaEnabled) {
        d_accumSamples = 0;
    }
    d_accumSamples++;
    if (!s_taaEnabled) d_accumSamples = 1;

    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

    renderKernel<<<grid, block>>>(surface, d_accumBuffer, width, height, d_accumSamples);
}
