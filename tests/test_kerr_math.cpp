// Unit tests for the Kerr / Novikov-Thorne formulas in src/KerrMath.h.
// Reference values: Bardeen, Press & Teukolsky (1972), Page & Thorne (1974).
#include <gtest/gtest.h>
#include <cmath>
#include "KerrMath.h"

namespace {
constexpr float kDiskOuter = 25.0f;  // DISK_OUTER in Ray.cu
}

TEST(EventHorizon, KnownValues) {
    EXPECT_NEAR(kerr::event_horizon(0.0f), 2.0f, 1e-6f);   // Schwarzschild r = 2M
    EXPECT_NEAR(kerr::event_horizon(1.0f), 1.0f, 1e-6f);   // extremal Kerr r = M
    EXPECT_NEAR(kerr::event_horizon(0.6f), 1.8f, 1e-6f);   // 1 + sqrt(1 - 0.36)
}

TEST(Isco, Schwarzschild) {
    EXPECT_NEAR(kerr::isco_radius(0.0f), 6.0f, 1e-5f);
}

TEST(Isco, ExtremalKerr) {
    EXPECT_NEAR(kerr::isco_radius(1.0f), 1.0f, 1e-4f);    // prograde
    EXPECT_NEAR(kerr::isco_radius(-1.0f), 9.0f, 1e-4f);   // retrograde
}

TEST(Isco, IntermediateSpins) {
    EXPECT_NEAR(kerr::isco_radius(0.5f), 4.2330f, 1e-3f);
    EXPECT_NEAR(kerr::isco_radius(0.9f), 2.3209f, 1e-3f);
    EXPECT_NEAR(kerr::isco_radius(0.998f), 1.2370f, 1e-3f);
}

TEST(Isco, DecreasesWithSpin) {
    float prev = kerr::isco_radius(0.0f);
    for (float a = 0.1f; a < 0.999f; a += 0.1f) {
        float r = kerr::isco_radius(a);
        EXPECT_LT(r, prev) << "a = " << a;
        EXPECT_GT(r, kerr::event_horizon(a)) << "ISCO must be outside the horizon, a = " << a;
        prev = r;
    }
}

TEST(PhotonOrbit, KnownValues) {
    EXPECT_NEAR(kerr::photon_orbit_radius(0.0f, 1.0f, true), 3.0f, 1e-5f);
    EXPECT_NEAR(kerr::photon_orbit_radius(0.0f, 1.0f, false), 3.0f, 1e-5f);
    EXPECT_NEAR(kerr::photon_orbit_radius(1.0f, 1.0f, true), 1.0f, 1e-4f);
    EXPECT_NEAR(kerr::photon_orbit_radius(1.0f, 1.0f, false), 4.0f, 1e-4f);
}

TEST(PhotonOrbit, BetweenHorizonAndIsco) {
    for (float a = 0.0f; a < 0.999f; a += 0.1f) {
        float r_ph = kerr::photon_orbit_radius(a, 1.0f, true);
        EXPECT_GT(r_ph, kerr::event_horizon(a)) << "a = " << a;
        EXPECT_LT(r_ph, kerr::isco_radius(a)) << "a = " << a;
    }
}

TEST(NovikovThorne, RootsSolveCubic) {
    for (float a : {0.0f, 0.3f, 0.7f, 0.9f, 0.998f}) {
        kerr::NTConstants nt = kerr::compute_nt_constants(a, kDiskOuter);
        for (float x : {nt.x1, nt.x2, nt.x3}) {
            EXPECT_NEAR(x * x * x - 3.0f * x + 2.0f * a, 0.0f, 1e-4f) << "a = " << a << ", x = " << x;
        }
        EXPECT_NEAR(nt.x0 * nt.x0, kerr::isco_radius(a), 1e-4f);
    }
}

TEST(NovikovThorne, FluxIsZeroAtIsco) {
    for (float a : {0.0f, 0.5f, 0.9f, 0.998f}) {
        kerr::NTConstants nt = kerr::compute_nt_constants(a, kDiskOuter);
        float r_isco = kerr::isco_radius(a);
        EXPECT_NEAR(kerr::page_thorne_flux(r_isco, a, nt) / nt.flux_max, 0.0f, 1e-3f) << "a = " << a;
        EXPECT_GT(kerr::page_thorne_flux(r_isco * 1.5f, a, nt), 0.0f) << "a = " << a;
    }
}

TEST(NovikovThorne, FluxIsFiniteAndNonNegative) {
    for (float a : {0.0f, 0.5f, 0.9f, 0.998f}) {
        kerr::NTConstants nt = kerr::compute_nt_constants(a, kDiskOuter);
        for (float r = kerr::isco_radius(a); r < 200.0f; r *= 1.01f) {
            float F = kerr::page_thorne_flux(r, a, nt);
            EXPECT_TRUE(std::isfinite(F)) << "a = " << a << ", r = " << r;
            EXPECT_GE(F, 0.0f) << "a = " << a << ", r = " << r;
        }
    }
}

TEST(NovikovThorne, FluxFallsAsRToMinus3FarAway) {
    // far from the hole F ~ r^-3, so doubling r divides the flux by 8
    for (float a : {0.0f, 0.9f}) {
        kerr::NTConstants nt = kerr::compute_nt_constants(a, kDiskOuter);
        float ratio = kerr::page_thorne_flux(2000.0f, a, nt) / kerr::page_thorne_flux(1000.0f, a, nt);
        EXPECT_NEAR(ratio, 1.0f / 8.0f, 0.01f) << "a = " << a;
    }
}

TEST(NovikovThorne, PeakFluxGrowsWithSpin) {
    // a faster spin moves the ISCO inward, so the disk gets hotter at a fixed accretion rate
    float prev = 0.0f;
    for (float a : {0.0f, 0.5f, 0.9f, 0.998f}) {
        float peak = kerr::compute_nt_constants(a, kDiskOuter).flux_max;
        EXPECT_GT(peak, prev) << "a = " << a;
        prev = peak;
    }
}
