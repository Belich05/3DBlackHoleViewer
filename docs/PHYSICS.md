# Physics and formulas

All formulas used by the renderer, in one place. Units: $G = c = M = 1$.
The spin axis is $y$ and the disk lies in the $xz$ plane.
Function names in brackets point to the code (`src/Ray.cu`, `src/KerrMath.h`).

## Kerr metric (Kerr-Schild form)

$$g_{\mu\nu} = \eta_{\mu\nu} + f\, l_\mu l_\nu, \qquad g^{\mu\nu} = \eta^{\mu\nu} - f\, l^\mu l^\nu$$

$$f = \frac{2Mr}{\Sigma}, \qquad \Sigma = r^2 + \frac{a^2 y^2}{r^2}$$

$$l_\mu = \left(-1,\ \frac{r x + a z}{r^2 + a^2},\ \frac{y}{r},\ \frac{r z - a x}{r^2 + a^2}\right)$$

The radius $r$ is not the distance $\rho = \sqrt{x^2+y^2+z^2}$, it comes from

$$r^2 = \tfrac12\left(\rho^2 - a^2 + \sqrt{(\rho^2 - a^2)^2 + 4 a^2 y^2}\right)$$

(`get_kerr_r`, `get_kerr_sigma`, `get_kerr_l_mu`)

Because of this form the inverse metric is never stored as a 4x4 matrix:
$v^\mu = g^{\mu\nu} p_\nu = \eta^{\mu\nu} p_\nu - f\,\kappa\, l^\mu$ with $\kappa = l^\mu p_\mu$ (`compute_velocity`).

## Light rays (null geodesics)

Hamiltonian form:

$$H = \tfrac12 g^{\mu\nu} p_\mu p_\nu = 0, \qquad
\frac{dx^\mu}{d\lambda} = g^{\mu\nu} p_\nu, \qquad
\frac{dp_\mu}{d\lambda} = -\frac{\partial H}{\partial x^\mu}
= \tfrac12 (\partial_\mu f)\,\kappa^2 + f\kappa\,(\partial_\mu l^\nu)\, p_\nu$$

$p_t$ is constant (the metric does not depend on time). The derivatives of $f$ and $l$ are written
out by hand, using $\partial r/\partial x = x r/\Sigma$, $\partial r/\partial y = y (r^2+a^2)/(r\Sigma)$,
$\partial r/\partial z = z r/\Sigma$ (`compute_dp`). Integration is classic RK4 (`hamiltonian_step`).

**Step size.** For a photon $H = 0$ exactly, so the change of $H$ over one step measures the error.
The step is scaled by $\sqrt{\Delta H_{target} / \Delta H}$ (between 0.3x and 2x), limited to
$0.001r \ldots 0.06r$, and made smaller near the photon sphere and the disk (`rayMarchLoop`).

**Camera ray.** For a direction $\vec n$ the time component $k^t$ comes from $g(k, k) = 0$:

$$(f - 1)(k^t)^2 - 2 f \alpha\, k^t + (1 + f\alpha^2) = 0, \qquad \alpha = \vec l \cdot \vec n$$

taking the root that goes forward in time (`init_null_vector`).

## Characteristic radii

Event horizon: $r_+ = M + \sqrt{M^2 - a^2}$ (`event_horizon`)

ISCO (Bardeen, Press & Teukolsky 1972), $-$ for prograde orbits:

$$Z_1 = 1 + (1 - a^2)^{1/3}\left[(1+a)^{1/3} + (1-a)^{1/3}\right], \qquad Z_2 = \sqrt{3a^2 + Z_1^2}$$

$$r_{isco} = 3 + Z_2 \mp \sqrt{(3 - Z_1)(3 + Z_1 + 2Z_2)}$$

(`isco_radius`)

Equatorial photon orbit: $r_{ph} = 2M\left(1 + \cos\left(\tfrac23 \arccos(\mp a)\right)\right)$ (`photon_orbit_radius`)

## Accretion disk

**Temperature** (Novikov-Thorne, flux from Page & Thorne 1974), with $x = \sqrt r$, $x_0 = \sqrt{r_{isco}}$:

$$F(x) \propto \frac{x - x_0 - \tfrac32 a \ln\frac{x}{x_0} - \sum_{i=1}^{3} c_i \ln\frac{x - x_i}{x_0 - x_i}}{x^4\,(x^3 - 3x + 2a)}$$

$x_i$ are the roots of $x^3 - 3x + 2a = 0$ and $c_i = \dfrac{3 (x_i - a)^2}{x_i \prod_{j \ne i}(x_i - x_j)}$.
$F = 0$ at the ISCO and $F \propto r^{-3}$ far away (`page_thorne_flux`, `compute_nt_constants`).

$$T = T_{max} \left(\frac{F}{F_{norm}}\right)^{1/4}$$

Art mode: $F_{norm}$ is the peak flux for the current spin, so the peak is always $T_{max}$.
Realistic mode: $F_{norm}$ is the peak flux at $a = 0.9$ (fixed accretion rate), so a slower spin
gives a cooler disk (`disk_source_params`).

**Density** (Shakura-Sunyaev, gas pressure + electron scattering):

$$\rho \propto r^{-69/40} \left(1 - \sqrt{r_{isco}/r}\right)^{3/5} e^{-y^2 / 2H^2}, \qquad
H = H_0\, r_{isco} \left(\frac{r}{r_{isco}}\right)^{9/8}$$

multiplied by the texture value (`disk_density`, `disk_scale_height`).

**Gas motion.** Circular Keplerian orbits on the equator:

$$\Omega = \frac{\sqrt M}{r^{3/2} + a\sqrt M}, \qquad U \propto (1,\ -z\Omega,\ 0,\ x\Omega), \quad g(U, U) = -1$$

(`calculate_disk_4velocity_ks`)

**Doppler factor** (includes gravitational redshift): $D = -1 / g(U, k)$, and $T_{obs} = D\, T$
(`compute_doppler_factor`).

## Radiative transfer

Each ray step through the disk is split into substeps (`integrate_disk_segment`). For every substep:

$$\tau = \rho\, \frac{\Delta\lambda}{D}, \qquad
S = B(T_{obs}) \left(\frac{T_{obs}}{T_{max}}\right)^4, \qquad
I \mathrel{+}= w\, S\, (1 - e^{-\tau}), \qquad w \mathrel{\times}= e^{-\tau}$$

$w$ is the light that still passes. The ray stops when $w < 0.01$.
$B(T)$ is the color of a blackbody (Tanner Helland's RGB fit), the $T_{obs}^4$ factor gives the
brightness, including relativistic beaming.

## Tonemapping

Realistic mode uses the ACES fit by Narkowicz:

$$c' = \frac{c\,(2.51c + 0.03)}{c\,(2.43c + 0.59) + 0.14}$$

## References

- Kerr (1963), Phys. Rev. Lett. 11, 237
- Bardeen, Press & Teukolsky (1972), ApJ 178, 347
- Novikov & Thorne (1973), in *Black Holes (Les Astres Occlus)*
- Page & Thorne (1974), ApJ 191, 499
- Shakura & Sunyaev (1973), A&A 24, 337
