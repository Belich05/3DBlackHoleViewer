#include "Camera.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cmath>
#include <algorithm>
#include <vector>
#include "TextureSlots.h"
#include "KerrMath.h"
// ray marching limits
#define MAX_STEPS 1024
#define MAX_DIST 50.0f   // escape radius

// black hole
#define BLACKHOLE_MASS 1.0f // G = c = 1

// disk texture radius; the thick disk goes further (d_diskOuter)
#define DISK_OUTER 25.0f
__constant__ Camera d_camera;
__constant__ unsigned int d_frameCount;  // TAA jitter seed

__device__ cudaTextureObject_t BlackbodySampler;

__device__ cudaTextureObject_t DiskTextureSampler;
__constant__ int d_useDiskTexture;  // 0 = procedural noise
__constant__ int d_useBackgroundTexture;
__constant__ int d_enableTAA;
__constant__ float d_diskTempMax;  // peak disk temperature, K
__constant__ float d_exposure;
__constant__ float d_blackholeSpin; // a/M, 0..0.998
__constant__ float d_diskH0;     // disk H/R at ISCO
__constant__ float d_densityScale;  // 1 = art disk (see-through), 100 = thick disk
__constant__ int d_tonemap;         // 1 = ACES
__constant__ float d_diskOuter = DISK_OUTER;  // 25 (art) or 100 (thick)
__constant__ int d_fixedAccretion;  // 1 = temperature depends on spin (thick disk)


__device__ cudaTextureObject_t g_textures[tex_count];
static bool s_texInitialized[tex_count];
static float s_blackholeSpin = 0.9f;  // host copy

using kerr::NTConstants;
__constant__ NTConstants d_nt;

// TAA accumulation buffer
static float4* d_accumBuffer = nullptr;
static int d_accumWidth = 0;
static int d_accumHeight = 0;
static unsigned int d_accumSamples = 0;
static Camera d_prevCamera;  // to reset TAA when the camera moves

// hash -> [0, 1]
__device__ float hash(unsigned int seed) {
    seed = (seed ^ 61) ^ (seed >> 16);
    seed *= 9;
    seed = seed ^ (seed >> 4);
    seed *= 0x27d4eb2d;
    seed = seed ^ (seed >> 15);
    return (seed & 0xFFFFFF) / (float)0xFFFFFF;
}
// vector helpers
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

__device__ inline float event_horizon() {
    return kerr::event_horizon(d_blackholeSpin, BLACKHOLE_MASS);
}

// disk half-thickness H ~ r^(9/8)
__device__ float disk_scale_height(float r, float isco) {
    float H0 = d_diskH0 * isco;
    return H0 * powf(r / isco, 9.0f / 8.0f);
}


__device__ float sdAccretionDisk(const float3& p) {
    float r = length(make_float2(p.x, p.z));
    float isco = kerr::isco_radius(d_blackholeSpin);
    float ringDist = fmaxf(isco - r, r - d_diskOuter);
    float H = disk_scale_height(fmaxf(r, isco), isco);
    float heightDist = fabsf(p.y) - H;
    return fmaxf(ringDist, heightDist);
}

__device__ float sdSphere(const float3& p){
    float sphereRadius = 3;
    return length(p) - sphereRadius;
}

__device__ float3 blackbody(float temp) {
    float t_norm = (clamp(temp, 1000.0f, 40000.0f) - 1000.0f) / 39000.0f;
    float4 c = tex1D<float4>(BlackbodySampler, t_norm);
    return make_float3(c.x, c.y, c.z);
}

// ACES tonemapping (Narkowicz fit): soft highlights instead of clipping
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

// debug grid on the disk: 0 on a line, 1 between lines
__device__ float disk_grid(float3 pos, float gridSpacing, float lineWidth) {
    float r = sqrtf(pos.x * pos.x + pos.z * pos.z);
    float phi = atan2f(pos.z, pos.x);

    float radialDist = fmodf(r, gridSpacing);
    radialDist = fminf(radialDist, gridSpacing - radialDist);

    // a line every 15 degrees
    float angularSpacing = 3.14159265f / 12.0f;
    float angularDist = fmodf(fabsf(phi), angularSpacing);
    angularDist = fminf(angularDist, angularSpacing - angularDist);
    angularDist *= r;

    float radialLine = smoothstep(0.0f, lineWidth, radialDist);
    float angularLine = smoothstep(0.0f, lineWidth, angularDist);

    return radialLine * angularLine;
}

// procedural noise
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

// integer hash, works at any coordinate (unlike the sin() hash above)
__device__ float lattice_hash(int x, int y) {
    unsigned int h = (unsigned int)x * 374761393u + (unsigned int)y * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return (float)((h ^ (h >> 16)) & 0xFFFFFF) / (float)0xFFFFFF;
}

// 2D value noise, repeats in y every `period` cells
__device__ float value_noise_periodic(float x, float y, int period) {
    float fx = floorf(x), fy = floorf(y);
    int ix = (int)fx, iy = (int)fy;
    float tx = x - fx, ty = y - fy;
    tx = tx * tx * (3.0f - 2.0f * tx);
    ty = ty * ty * (3.0f - 2.0f * ty);
    int y0 = ((iy % period) + period) % period;
    int y1 = (y0 + 1) % period;
    float a = lattice_hash(ix, y0), b = lattice_hash(ix + 1, y0);
    float c = lattice_hash(ix, y1), d = lattice_hash(ix + 1, y1);
    float lo = a + (b - a) * tx;
    float hi = c + (d - c) * tx;
    return lo + (hi - lo) * ty;
}

// noise for the thick disk beyond the texture, in (ln r, phi) so spots grow with r
// fix: the sin() hash lost float precision far out, the outer disk looked pixelated
__device__ float outer_disk_noise(const vec4& pos, float r) {
    float u = logf(r) * 12.0f;
    float v = atan2f(pos.z, pos.x) * (1.0f / 6.2831853f);
    float n = 0.65f * value_noise_periodic(u, v * 24.0f, 24)
            + 0.35f * value_noise_periodic(u * 2.3f + 17.0f, v * 64.0f, 64);
    return 0.3f + 0.6f * n;
}

__device__ float sample_3d_noise(vec4 p) {
    float3 i = make_float3(floorf(p.x), floorf(p.y), floorf(p.z));
    float3 f = make_float3(fract(p.x), fract(p.y), fract(p.z));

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

// disk texture brightness at world XZ (top-down view)
__device__ float sample_disk_texture(vec4 pos) {
    float u = 0.5f + pos.x / (2.0f * DISK_OUTER);
    float v = 0.5f + pos.z / (2.0f * DISK_OUTER);
    float4 texColor = tex2D<float4>(g_textures[tex_disk], u, v);
    return 0.299f * texColor.x + 0.587f * texColor.y + 0.114f * texColor.z;
}
__device__ float3 sample_bg_texture(vec4 pos, float lod = 0.0f) {
    float len = length(make_float3(pos.x, pos.y, pos.z));
    // fix: background uv must use the normalized direction, otherwise rays smeared it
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

// Sigma = r^2 + a^2 cos^2(theta), spin axis is y
__device__ float get_kerr_sigma(const vec4& p, float r){
    return pow2(r) + pow2(d_blackholeSpin) * pow2(p.y) / pow2(r);
}

__device__ float get_kerr_bend_f(const vec4& p, float r){
    float sigma = get_kerr_sigma(p, r);
    return 2.f * BLACKHOLE_MASS * r / sigma;
}

// Kerr-Schild vector l_mu. Spin axis is y (disk in XZ), so Kerr (x, y, z) = our (x, z, y)
__device__ vec4 get_kerr_l_mu(const vec4& p, float r, float sign) {
    float a = d_blackholeSpin;
    float r2 = r * r;
    float a2 = a * a;
    float inv_denom = 1.0f / (r2 + a2);

    vec4 l_mu;
    l_mu.t = -sign;  // l_t = -1

    l_mu.x = (r * p.x + a * p.z) * inv_denom;
    l_mu.z = (r * p.z - a * p.x) * inv_denom;

    l_mu.y = p.y / r;

    return l_mu;
}
// v^mu = g^{mu nu} p_nu, with g^{mu nu} = eta - f l l (no 4x4 matrix needed)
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

// dp/dlambda = -dH/dx, analytic derivatives (were numeric before)
// dp_i = 1/2 (d_i f) kappa^2 + f kappa (d_i l) p,  kappa = l . p
// dp_t = 0: the metric does not depend on time
__device__ vec4 compute_dp(const vec4& x, const vec4& p,
                           float r, float sigma, float f, const vec4& l, float kappa) {
    const float a = d_blackholeSpin;
    const float a2 = a * a;
    const float r2 = r * r;
    const float r3 = r2 * r;
    const float D = r2 + a2;
    const float inv_D2 = 1.0f / (D * D);
    const float inv_r2 = 1.0f / r2;
    const float inv_sigma2 = 1.0f / (sigma * sigma);
    const float Q = 2.0f * r - 2.0f * a2 * x.y * x.y / r3; // 2r - 2a^2 y^2 / r^3
    const float N_x = r * x.x + a * x.z;                   // l_x * D
    const float N_z = r * x.z - a * x.x;                   // l_z * D
    const float M2 = 2.0f * BLACKHOLE_MASS;
    const float two_r = 2.0f * r;
    const float kappa2 = kappa * kappa;
    const float fk = f * kappa;

    // r depends on x, y, z
    const float r_over_sigma = r / sigma;
    const float dr_x = x.x * r_over_sigma;
    const float dr_y = x.y * D / (r * sigma);
    const float dr_z = x.z * r_over_sigma;

    vec4 dp;
    dp.t = 0.0f;

    // d/dx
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

    // d/dy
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

    // d/dz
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

// RK4 step. Metric values are computed once per stage and used for both v and dp
__device__ void hamiltonian_step(vec4& x, vec4& p, vec4& v_out, float dlambda) {
    float h2 = dlambda * 0.5f;
    float h6 = dlambda / 6.0f;

    // weighted sums instead of keeping all 4 stages
    vec4 dx_sum = {0,0,0,0};
    vec4 dp_sum = {0,0,0,0};

    float r, s, f, kappa;
    vec4 l, v, dpv;

    // k1
    r = get_kerr_r(x);
    s = get_kerr_sigma(x, r);
    f = 2.0f * BLACKHOLE_MASS * r / s;
    l = get_kerr_l_mu(x, r, 1);
    kappa = eta_contract(l, p);
    v   = compute_velocity(p, f, l, kappa);
    dpv = compute_dp(x, p, r, s, f, l, kappa);
    v_out = v;
    dx_sum = v;
    dp_sum = dpv;

    // k2
    vec4 xt = x + v * h2;
    vec4 pt = p + dpv * h2;

    r = get_kerr_r(xt);
    s = get_kerr_sigma(xt, r);
    f = 2.0f * BLACKHOLE_MASS * r / s;
    l = get_kerr_l_mu(xt, r, 1);
    kappa = eta_contract(l, pt);
    v   = compute_velocity(pt, f, l, kappa);
    dpv = compute_dp(xt, pt, r, s, f, l, kappa);
    dx_sum = dx_sum + v * 2.0f;        // weight 2
    dp_sum = dp_sum + dpv * 2.0f;

    // k3
    xt = x + v * h2;
    pt = p + dpv * h2;

    r = get_kerr_r(xt);
    s = get_kerr_sigma(xt, r);
    f = 2.0f * BLACKHOLE_MASS * r / s;
    l = get_kerr_l_mu(xt, r, 1);
    kappa = eta_contract(l, pt);
    v   = compute_velocity(pt, f, l, kappa);
    dpv = compute_dp(xt, pt, r, s, f, l, kappa);
    dx_sum = dx_sum + v * 2.0f;        // weight 2
    dp_sum = dp_sum + dpv * 2.0f;

    // k4
    xt = x + v * dlambda;
    pt = p + dpv * dlambda;

    r = get_kerr_r(xt);
    s = get_kerr_sigma(xt, r);
    f = 2.0f * BLACKHOLE_MASS * r / s;
    l = get_kerr_l_mu(xt, r, 1);
    kappa = eta_contract(l, pt);
    v   = compute_velocity(pt, f, l, kappa);
    dpv = compute_dp(xt, pt, r, s, f, l, kappa);
    dx_sum = dx_sum + v;               // weight 1
    dp_sum = dp_sum + dpv;

    x = x + dx_sum * h6;
    p = p + dp_sum * h6;
}

__device__ float compute_doppler_factor(vec4 U_gas, vec4 k_photon, vec4& pos) {
    float r = get_kerr_r(pos);
    float f = get_kerr_bend_f(pos, r);
    vec4 l = get_kerr_l_mu(pos, r, 1);

    float eta_Uk = -U_gas.t * k_photon.t
                 + U_gas.x * k_photon.x
                 + U_gas.y * k_photon.y
                 + U_gas.z * k_photon.z;

    float l_dot_U = l.t * U_gas.t + l.x * U_gas.x + l.y * U_gas.y + l.z * U_gas.z;
    float l_dot_k = l.t * k_photon.t + l.x * k_photon.x + l.y * k_photon.y + l.z * k_photon.z;

    // g(U, k) = eta(U, k) + f (l.U)(l.k), D = -1 / g(U, k)
    float g_Uk = eta_Uk + f * l_dot_U * l_dot_k;

    if (g_Uk >= 0.0f) {
        return -1.0f;  // unphysical
    }

    // fix (rays stuck on the front of the disk): edge-on g(U, k) -> 0 and D blew up, now D <= 10
    float D = -1.0f / fminf(g_Uk, -0.1f);
    return D;
}
__device__ vec4 calculate_disk_4velocity_ks(const vec4& pos, float r, float a, float M) {
    float sqrtM = sqrtf(M);
    float omega = sqrtM / (r * sqrtf(r) + a * sqrtM);

    // circular orbit, Omega = sqrt(M) / (r^1.5 + a sqrt(M))
    vec4 V = {1.0f, -pos.z * omega, 0.0f, pos.x * omega};

    float f = get_kerr_bend_f(pos, r);

    vec4 l = get_kerr_l_mu(pos, r, 1);
    float k_dot_V = l.t * V.t + l.x * V.x + l.y * V.y + l.z * V.z;

    float eta_VV = -V.t * V.t + V.x * V.x + V.y * V.y + V.z * V.z;

    float g_VV = eta_VV + f * k_dot_V * k_dot_V;

    // no such orbit here
    if (g_VV >= 0.0f) {
        return {0.0f, 0.0f, 0.0f, 0.0f};
    }
    // fix: same edge-on problem, the normalization blew up as g_VV -> 0
    g_VV = fminf(g_VV, -0.01f);

    float norm = 1.0f / sqrtf(-g_VV);
    return {V.t * norm, V.x * norm, V.y * norm, V.z * norm};
}

// Page-Thorne flux, see KerrMath.h
__device__ float page_thorne_flux(float r) {
    return kerr::page_thorne_flux(r, d_blackholeSpin, d_nt);
}

// gas density (absorption) at pos. noiseOut is reused for the temperature
__device__ float disk_density(const vec4& pos, float isco, float& noiseOut) {
    noiseOut = 0.0f;
    float r = get_kerr_r(pos);

    // soft inner (ISCO) and outer edges
    float innerFade = smoothstep(isco, isco + 0.3f, r);
    float outerFade = 1.0f - smoothstep(d_diskOuter * 0.96f, d_diskOuter, r);
    float edgeFade = innerFade * outerFade;
    if (edgeFade < 0.001f) return 0.0f;

    float H = disk_scale_height(fmaxf(r, isco), isco);

    // Gaussian in height
    float heightFalloff = expf(-0.5f * pow2(pos.y / H));
    if (heightFalloff < 0.01f) return 0.0f;

    // Shakura-Sunyaev: rho ~ r^(-69/40) f^(3/5), f = 1 - sqrt(r_isco / r)
    float f_isco = fmaxf(1.0f - sqrtf(isco / r), 0.0f);
    float noise;
    if (d_useDiskTexture) {
        noise = sample_disk_texture(pos);
        // beyond the texture the thick disk uses procedural noise
        if (d_diskOuter > DISK_OUTER) {
            float w = smoothstep(DISK_OUTER - 11.0f, DISK_OUTER - 5.0f, r);
            noise = noise * (1.0f - w) + outer_disk_noise(pos, r) * w;
        }
    } else {
        noise = sample_3d_noise(pos);
    }
    noiseOut = noise;
    float noiseModulation = d_useDiskTexture ? (0.3f + 0.7f * noise) : (0.8f + 0.2f * noise);
    // 3.0 keeps the old brightness of the art disk after the integration fix
    float density = d_densityScale * noiseModulation * 3.0f
                  * powf(isco / fmaxf(r, isco), 69.0f / 40.0f)
                  * powf(f_isco, 3.0f / 5.0f)
                  * heightFalloff * edgeFade;
    return density > 0.001f ? density : 0.0f;
}

// Doppler factor D and observed temperature D * T at pos. Slow, so once per segment
__device__ bool disk_source_params(const vec4& pos, const vec4& rayDir,
                                   float& dopplerFactor, float& baseObservedTemp) {
    float r = get_kerr_r(pos);
    if (r < event_horizon()) return false;

    // fix (rays stuck on the front of the disk): gas velocity is taken on the equator,
    // off the plane the normalization broke edge-on
    vec4 gas_pos = pos;
    gas_pos.y = 0.0f;
    vec4 U_gas = calculate_disk_4velocity_ks(gas_pos, r, d_blackholeSpin, BLACKHOLE_MASS);

    if (!isfinite(U_gas.t) || !isfinite(U_gas.x) || !isfinite(U_gas.z) || U_gas.t <= 0.0f) {
        return false;
    }

    dopplerFactor = compute_doppler_factor(U_gas, rayDir, gas_pos);
    if (dopplerFactor < 0.0f) return false;
    dopplerFactor = fminf(dopplerFactor, 5.0f);

    // T ~ F^(1/4)
    float flux_nt = page_thorne_flux(r);
    // art disk: peak is always d_diskTempMax. Thick disk: d_diskTempMax is the peak at spin 0.9,
    // a slower spin gives a cooler disk
    float flux_norm = d_fixedAccretion ? d_nt.flux_ref : d_nt.flux_max;
    float baseTemp = d_diskTempMax * powf(fmaxf(flux_nt / flux_norm, 0.001f), 0.25f);
    baseObservedTemp = baseTemp * dopplerFactor;
    return true;
}


// photon 4-vector for a camera ray: finds k^t from g(k, k) = 0
__device__ vec4 init_null_vector(const vec4& x, const float3& raydir) {
    float r = get_kerr_r(x);
    float f = get_kerr_bend_f(x, r);
    vec4 l = get_kerr_l_mu(x, r, 1);

    float alpha = l.x * raydir.x + l.y * raydir.y + l.z * raydir.z;

    // quadratic in k^t, take the root going forward in time
    float discriminant = 1.0f - f * (1.0f - alpha * alpha);
    float k_t;

    if (fabsf(1.0f - f) < 1e-6f) {
        // f = 1: the equation is linear
        k_t = (1.0f + f * alpha * alpha) / (2.0f * f * alpha);
    } else {
        k_t = (sqrtf(fmaxf(discriminant, 0.0f)) - f * alpha) / (1.0f - f);
    }

    return {k_t, raydir.x, raydir.y, raydir.z};
}

// Disk light along one ray step a -> b, split into substeps: dI = S (1 - exp(-tau)).
// fix: the old version used one sample per step and got tau wrong for a thick disk
__device__ void integrate_disk_segment(const vec4& a, const vec4& b, const vec4& dir,
                                       float dlambda, float isco, float4& acc) {
    vec4 mid = (a + b) * 0.5f;
    float r_mid = get_kerr_r(mid);
    if (r_mid < isco * 0.9f || r_mid > d_diskOuter * 1.1f) return;

    // both ends far above or below the disk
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

        // slow part, only once gas is found
        if (!paramsReady) {
            if (!disk_source_params(mid, dir, D, T_base)) return;
            paramsReady = true;
        }

        // texture also changes the temperature a bit
        float tempModulation = d_useDiskTexture ? (0.7f + 0.3f * noise) : 1.0f;
        float T_obs = T_base * tempModulation;

        // S = B(T_obs) ~ T_obs^4, this includes beaming
        float x = T_obs / d_diskTempMax;
        float3 S = blackbody(T_obs) * (x * x * x * x) * d_exposure;

        // path length in the gas frame is dlambda / D
        float Tr = expf(-rho * dt / D);
        float3 emission = S * (1.0f - Tr);

        // front to back, w = light still passing
        acc.x += emission.x * acc.w;
        acc.y += emission.y * acc.w;
        acc.z += emission.z * acc.w;
        acc.w *= Tr;
        if (acc.w < 0.01f) return;
    }
}

__device__ float3 rayMarchLoop(const float3& rayorigin, const float3& raydir) {
    vec4 x = {0.0f, rayorigin.x, rayorigin.y, rayorigin.z};
    vec4 k_up = init_null_vector(x, raydir);

    // p_mu = g_mu_nu k^nu
    float r_init = get_kerr_r(x);
    float sigma_init = get_kerr_sigma(x, r_init);
    float f_init = 2.0f * BLACKHOLE_MASS * r_init / sigma_init;
    // fix: the black hole disappeared when the camera was further than 50M
    float r_escape = fmaxf(MAX_DIST, fmaxf(d_diskOuter * 1.2f, r_init * 1.05f));
    vec4 l_init = get_kerr_l_mu(x, r_init, 1);
    float l_dot_k = l_init.t * k_up.t + l_init.x * k_up.x + l_init.y * k_up.y + l_init.z * k_up.z;
    float fl = f_init * l_dot_k;
    vec4 p = {-k_up.t + fl * l_init.t,
               k_up.x + fl * l_init.x,
               k_up.y + fl * l_init.y,
               k_up.z + fl * l_init.z};

    float ISCO = kerr::isco_radius(d_blackholeSpin);
    float r_h = event_horizon();
    float r_ph = kerr::photon_orbit_radius(d_blackholeSpin, BLACKHOLE_MASS, true);

    // rgb = light, w = transparency left
    float4 accumulatedColor = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
    vec4 v = compute_velocity(x, p);
    bool escaped = false;

    // adaptive step
    float stepSize = fminf(get_kerr_r(x) * 0.03f, 0.3f);
    float prev_r = get_kerr_r(x);
    float H_prev = 0.0f;   // H = 0 for a photon
    int stall_count = 0;
    float min_r = prev_r;  // closest approach, for background mip level

    for (int i = 0; i < MAX_STEPS; i++) {
        float r = get_kerr_r(x);

        // fell into the hole
        if (r < r_h) break;
        if (r < min_r) min_r = r;

        // stuck on the photon orbit
        float dr_abs = fabsf(r - prev_r);
        if (i > 10 && dr_abs < 1e-4f * stepSize) {
            if (++stall_count > 20) break;
        } else {
            stall_count = 0;
        }
        prev_r = r;

        v = compute_velocity(x, p);

        // fix (concentric circles at spin near 0 and 1): step size comes from the change of H
        // per step, not from fixed zones around the hole
        if (i > 0) {
            float H_cur = 0.5f * (p.t * v.t + p.x * v.x + p.y * v.y + p.z * v.z);
            float dH = fabsf(H_cur - H_prev);
            H_prev = H_cur;
            const float dH_target = 1e-4f;
            float step_factor = sqrtf(dH_target / (dH + 1e-10f));
            step_factor = fminf(fmaxf(step_factor, 0.3f), 2.0f);
            stepSize *= step_factor;
            stepSize = fmaxf(stepSize, r * 0.001f);
        }

        stepSize = fminf(stepSize, r * 0.06f);

        // near the photon sphere small errors grow fast, so smaller steps
        float r_margin = r - r_h;
        if (r < r_ph * 1.5f) {
            float depth = (r_ph * 1.5f - r) / (r_ph * 1.5f - r_h);
            float coeff = 0.04f * (1.0f - depth) + 0.005f * depth;
            stepSize = fminf(stepSize, r_margin * coeff);
        }

        // don't jump over the disk
        float sdf_disk = fabsf(sdAccretionDisk(make_float3(x.x, x.y, x.z)));
        float H = disk_scale_height(fmaxf(r, ISCO), ISCO);
        float v_mag = length(make_float3(v.x, v.y, v.z));
        float safe_sdf_step = sdf_disk / fmaxf(v_mag, 1.0f);
        if (safe_sdf_step < stepSize) {
            // fix: a too small minimum step trapped rays near the disk
            stepSize = fmaxf(safe_sdf_step * 0.5f, H * 0.5f / fmaxf(v_mag, 1.0f));
        }

        vec4 x_old = x;
        vec4 v_old = v;
        hamiltonian_step(x, p, v, stepSize);

        integrate_disk_segment(x_old, x, v_old, stepSize, ISCO, accumulatedColor);

        // opaque, nothing behind is visible
        if (accumulatedColor.w < 0.01f) break;

        // step jumped over the horizon
        float r_after = get_kerr_r(x);
        if (r_after < r_h) break;

        if (r_after > r_escape) {
            escaped = true;
            break;
        }
    }

    float3 background;
    if (escaped) {
        vec4 v_escape = compute_velocity(x, p);
        if (d_useBackgroundTexture) {
            // fix (background aliasing): blurrier mip level where lensing is strong
            float lensing = 1.0f - smoothstep(r_ph * 1.01f, r_ph * 4.0f, min_r);
            float proximity_lod = 6.0f * lensing;

            // and where the ray was bent a lot
            float3 v_esc_dir = normalize(make_float3(v_escape.x, v_escape.y, v_escape.z));
            float cos_defl = dot(normalize(raydir), v_esc_dir);
            float deflection = acosf(fmaxf(-1.0f, fminf(1.0f, cos_defl)));
            float defl_lod = deflection * (4.0f / 3.14159265f);  // 0..4

            float lod = fmaxf(proximity_lod, defl_lod);
            background = sample_bg_texture(v_escape, lod);
        } else {
            background = make_float3(0.01f, 0.01f, 0.02f);
        }
    } else {
        background = make_float3(0.0f, 0.0f, 0.0f);
    }

    return make_float3(
        accumulatedColor.x + background.x * accumulatedColor.w,
        accumulatedColor.y + background.y * accumulatedColor.w,
        accumulatedColor.z + background.z * accumulatedColor.w
    );
}
// camera ray direction for a pixel
__device__ float3 generateRayDirection(float x, float y, int width, int height) {
    float u = 2.0f * x / width - 1.0f;
    float v = (1.0f - 2.0f * y / height) / d_camera.aspectRatio;

    float scale = tanf(d_camera.fov * 0.5f);
    u *= scale;
    v *= scale;

    float3 dir = normalize(
        d_camera.forward +
        d_camera.right * u +
        d_camera.up * v
    );

    return dir;
}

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

    // TAA: random offset inside the pixel
    float jitterX = 0.0f, jitterY = 0.0f;
    if (d_enableTAA) {
        unsigned int seed = x + y * width + d_frameCount * 15485863;
        jitterX = hash(seed) - 0.5f;
        jitterY = hash(seed + 1) - 0.5f;
    }

    float3 ro = d_camera.position;
    float3 rd = generateRayDirection(x + 0.5f + jitterX, y + 0.5f + jitterY, width, height);
    float3 color = rayMarchLoop(ro, rd);

    // average over TAA frames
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

    // tonemap after averaging
    if (d_tonemap) {
        float3 t = aces_tonemap(make_float3(accum.x, accum.y, accum.z));
        accum = make_float4(t.x, t.y, t.z, 1.0f);
    }

    unsigned char cr = (unsigned char)(fminf(fmaxf(accum.x, 0.0f), 1.0f) * 255.0f);
    unsigned char cg = (unsigned char)(fminf(fmaxf(accum.y, 0.0f), 1.0f) * 255.0f);
    unsigned char cb = (unsigned char)(fminf(fmaxf(accum.z, 0.0f), 1.0f) * 255.0f);
    unsigned char ca = 255;

    unsigned int packed = (ca << 24) | (cb << 16) | (cg << 8) | cr;
    surf2Dwrite(packed, outputSurface, x * sizeof(unsigned int), y);
}

// host side

extern "C" void updateCudaCamera(const Camera& camera) {
    cudaMemcpyToSymbol(d_camera, &camera, sizeof(Camera));
}

static unsigned int s_frameCount = 0;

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

static NTConstants computeNovikovThorne(float a) {
    return kerr::compute_nt_constants(a, DISK_OUTER);
}

static void initNovikovThorne() {
    NTConstants nt = computeNovikovThorne(s_blackholeSpin);
    nt.flux_ref = computeNovikovThorne(0.9f).flux_max;
    cudaMemcpyToSymbol(d_nt, &nt, sizeof(NTConstants));
    s_ntInitialized = true;
}

static void initBlackbodyTexture() {
    // temperature -> RGB table (Tanner Helland fit)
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

    cudaChannelFormatDesc desc = cudaCreateChannelDesc<float4>();
    cudaArray_t arr;
    cudaMallocArray(&arr, &desc, N);
    cudaMemcpy2DToArray(arr, 0, 0, lut, N * sizeof(float4), N * sizeof(float4), 1, cudaMemcpyHostToDevice);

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

    cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = arr;

    cudaTextureDesc texDesc = {};
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.filterMode = cudaFilterModeLinear;
    texDesc.readMode = cudaReadModeNormalizedFloat;  // 0..255 -> 0..1
    texDesc.normalizedCoords = 1;

    cudaTextureObject_t texObj = 0;
    cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr);
    return texObj;
}

// mipmapped texture for the background (mips are built on the CPU)
cudaTextureObject_t createCudaMipmappedTexture(const unsigned char* data, int width, int height) {
    int maxDim = (width > height) ? width : height;
    int numLevels = 1;
    while ((1 << numLevels) < maxDim) numLevels++;
    numLevels++;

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
                // average of 2x2 pixels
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

    cudaChannelFormatDesc desc = cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned);
    cudaExtent extent = make_cudaExtent(width, height, 0);
    cudaMipmappedArray_t mipmapArray;
    cudaMallocMipmappedArray(&mipmapArray, &desc, extent, numLevels);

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

    cudaResourceDesc resDesc = {};
    resDesc.resType = cudaResourceTypeMipmappedArray;
    resDesc.res.mipmap.mipmap = mipmapArray;

    cudaTextureDesc texDesc = {};
    texDesc.addressMode[0] = cudaAddressModeWrap;    // wraps around horizontally
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.filterMode = cudaFilterModeLinear;
    texDesc.mipmapFilterMode = cudaFilterModeLinear;  // trilinear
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
    // disk constants depend on spin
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

extern "C" void setDiskOuter(float r) {
    cudaMemcpyToSymbol(d_diskOuter, &r, sizeof(float));
}

extern "C" void setFixedAccretionRate(int enable) {
    cudaMemcpyToSymbol(d_fixedAccretion, &enable, sizeof(int));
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

    bool needReset = false;

    if (d_accumWidth != width || d_accumHeight != height) {
        if (d_accumBuffer) {
            cudaFree(d_accumBuffer);
        }
        cudaMalloc(&d_accumBuffer, width * height * sizeof(float4));
        d_accumWidth = width;
        d_accumHeight = height;
        needReset = true;
    }

    // restart TAA when the camera moves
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
