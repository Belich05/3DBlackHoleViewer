#pragma once
// Black hole and disk formulas, used by the CUDA kernel, the UI and the tests. Units: G = c = M = 1
#include <math.h>

#ifdef __CUDACC__
#define KERR_HD __host__ __device__
#else
#define KERR_HD
#endif

namespace kerr {

// r+ = M + sqrt(M^2 - a^2)
KERR_HD inline float event_horizon(float a, float M = 1.0f) {
    return M + sqrtf(M * M - a * a);
}

// ISCO, Bardeen-Press-Teukolsky formula. a < 0 gives the retrograde orbit
KERR_HD inline float isco_radius(float a) {
    float sign = (a >= 0) ? 1.0f : -1.0f;
    float abs_a = fabsf(a);
    float z1 = 1.0f + powf(1.0f - abs_a * abs_a, 1.0f / 3.0f)
                    * (powf(1.0f + abs_a, 1.0f / 3.0f) + powf(1.0f - abs_a, 1.0f / 3.0f));
    float z2 = sqrtf(3.0f * abs_a * abs_a + z1 * z1);
    return 3.0f + z2 - sign * sqrtf((3.0f - z1) * (3.0f + z1 + 2.0f * z2));
}

// equatorial photon orbit
KERR_HD inline float photon_orbit_radius(float a, float M, bool prograde) {
    float arg = prograde ? (-a / M) : (a / M);
    arg = fmaxf(-1.0f, fminf(1.0f, arg));
    float angle = acosf(arg);
    return 2.0f * M * (1.0f + cosf(2.0f / 3.0f * angle));
}

// Page-Thorne constants for one spin value
struct NTConstants {
    float x0;           // sqrt(r_isco)
    float x1, x2, x3;   // roots of x^3 - 3x + 2a = 0
    float c1, c2, c3;   // log term coefficients
    float flux_max;     // peak flux, for normalization
    float flux_ref;     // peak flux at spin 0.9 (fixed accretion rate mode)
};

// Page-Thorne flux, x = sqrt(r). Zero at the ISCO, ~ r^-3 far away. Only ratios are used
KERR_HD inline float page_thorne_flux(float r, float a, const NTConstants& nt) {
    float x = sqrtf(r);
    // fix: was x^2 instead of x^4, the flux fell as r^-2 and the outer disk was too hot
    float D = x * x * x * x * (x * x * x - 3.0f * x + 2.0f * a);
    if (D < 1e-10f) return 0.0f;

    float bracket = x - nt.x0
                  - 1.5f * a * logf(x / nt.x0)
                  - nt.c1 * logf(fabsf((x - nt.x1) / (nt.x0 - nt.x1)))
                  - nt.c2 * logf(fabsf((x - nt.x2) / (nt.x0 - nt.x2)))
                  - nt.c3 * logf(fabsf((x - nt.x3) / (nt.x0 - nt.x3)));

    return fmaxf(bracket / D, 0.0f);
}

// peak flux is searched on [r_isco, r_out]
inline NTConstants compute_nt_constants(float a, float r_out) {
    const float r_isco = isco_radius(a);

    NTConstants nt{};
    nt.x0 = sqrtf(r_isco);

    // roots of x^3 - 3x + 2a = 0
    float acos_a = acosf(fminf(fmaxf(a, -1.0f), 1.0f));
    nt.x1 = 2.0f * cosf((acos_a - 3.14159265358979f) / 3.0f);
    nt.x2 = 2.0f * cosf((acos_a + 3.14159265358979f) / 3.0f);
    nt.x3 = -2.0f * cosf(acos_a / 3.0f);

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

    nt.flux_max = 0.0f;
    for (int i = 1; i < 10000; i++) {
        float r = r_isco + 0.01f + (r_out - r_isco - 0.01f) * i / 9999.0f;
        float flux = page_thorne_flux(r, a, nt);
        if (flux > nt.flux_max) nt.flux_max = flux;
    }
    if (nt.flux_max < 1e-10f) nt.flux_max = 1.0f;
    nt.flux_ref = nt.flux_max;
    return nt;
}

} // namespace kerr
