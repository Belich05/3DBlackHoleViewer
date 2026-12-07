"""Procedural accretion disk texture (top-down view), numpy only.

The renderer reads only the luminance of this texture (density and temperature
modulation), mapped over world XZ in [-R_OUT, R_OUT]. Structure:
  * noise is built in log-polar coordinates (log r, phi): there a round blob is
    a round blob in physical space whose size scales with r, so detail is finer
    near the hole and coarser at the rim;
  * Keplerian differential rotation (Omega ~ r^-3/2) shears it into spiral arms;
  * a radial envelope with a ragged outer edge;
  * the inner disk is calmer and brighter (CENTER_CALM).

usage: python tools/gen_disk_texture.py assets/textures/accretion_disk.png [size] [seed]
The defaults (1024 px, seed 7) reproduce the committed texture.
"""
import sys
import numpy as np
from PIL import Image

R_OUT = 25.0          # must match DISK_OUTER in Ray.cu
R_MIN = 0.8
NR, NP = 512, 2048    # log-polar grid: radial x azimuthal samples
CENTER_CALM = 0.6    # 0 = uniform turbulence, 1 = smooth inner disk


def filtered_noise(rng, k_r, k_p, slope=0.0):
    """White noise on the (log r, phi) grid, low-passed with a Gaussian of widths
    k_r, k_p (cycles per grid), optionally with a power-law tail for fine detail.
    Periodic in both axes, so the phi wrap is seamless."""
    w = rng.standard_normal((NR, NP))
    fr = np.fft.fftfreq(NR)[:, None] * NR
    fp = np.fft.fftfreq(NP)[None, :] * NP
    q = np.sqrt((fr / k_r) ** 2 + (fp / k_p) ** 2)
    spec = np.exp(-q ** 2)
    if slope:
        spec += 0.15 * (1.0 + q) ** -slope
    n = np.real(np.fft.ifft2(np.fft.fft2(w) * spec))
    return (n - n.mean()) / n.std()


def sample(field, lr_idx, p_idx):
    """Bilinear lookup, clamped in log r and wrapped in phi."""
    i0 = np.clip(np.floor(lr_idx).astype(int), 0, NR - 2)
    ti = np.clip(lr_idx - i0, 0.0, 1.0)
    j0 = np.floor(p_idx).astype(int)
    tj = p_idx - j0
    j0 %= NP
    j1 = (j0 + 1) % NP
    a = field[i0, j0] * (1 - tj) + field[i0, j1] * tj
    b = field[i0 + 1, j0] * (1 - tj) + field[i0 + 1, j1] * tj
    return a * (1 - ti) + b * ti


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "accretion_disk.png"
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 7)

    # A blob with k_r cycles over the log r range has width lr_span / k_r in log r;
    # it is round when its phi width 2pi / k_p matches, i.e. k_p = k_r * 2pi / lr_span.
    lr_span = np.log(R_OUT / R_MIN)
    iso = 2 * np.pi / lr_span

    streaks = filtered_noise(rng, k_r=40, k_p=10)                 # long arcs along phi
    clumps = filtered_noise(rng, k_r=30, k_p=30 * iso)            # round blobs
    speckle = filtered_noise(rng, k_r=140, k_p=140 * iso, slope=3.0)  # fine mottling
    edge = filtered_noise(rng, k_r=2, k_p=12)                     # ragged rim

    # Cartesian pixel -> world (x, z) -> (r, phi)
    c = (np.arange(size) + 0.5) / size * 2 - 1
    x, z = np.meshgrid(c * R_OUT, c * R_OUT)
    r = np.maximum(np.hypot(x, z), R_MIN)
    phi = np.arctan2(z, x)

    # Keplerian shear: inner gas has turned further, which winds the noise into spirals
    phi_s = phi + 2.2 * (r / 6.0) ** -1.5
    lr_idx = np.log(r / R_MIN) / lr_span * (NR - 1)
    p_idx = (phi_s / (2 * np.pi)) % 1.0 * NP

    s = sample(streaks, lr_idx, p_idx)
    cl = sample(clumps, lr_idx, p_idx)
    sp = sample(speckle, lr_idx, p_idx)
    e = sample(edge, lr_idx, (phi / (2 * np.pi)) % 1.0 * NP)

    # bright inner/middle disk, dimmer toward a ragged rim
    rim = 21.5 + 1.8 * e
    env = smoothstep(1.2, 3.0, r) * (1.0 - smoothstep(rim - 6.0, rim, r))
    env *= 0.75 + 0.25 * (1.0 - smoothstep(4.0, 18.0, r))

    # calmer, brighter inner disk: turbulence and speckles weaken toward the hole
    calm = CENTER_CALM * (1.0 - smoothstep(3.0, 11.0, r))
    lum = 0.62 + 0.08 * calm + (1.0 - 0.6 * calm) * (0.16 * s + 0.12 * cl)
    spots = smoothstep(0.6, 1.6, sp) * (1.0 - 0.8 * calm)   # dark speckles
    lum *= 1.0 - 0.45 * spots
    lum = np.clip(lum * env, 0.0, 1.0)

    # cream -> brown palette (cosmetic; the renderer uses luminance only)
    dark = np.array([0.30, 0.18, 0.09])
    mid = np.array([0.78, 0.60, 0.40])
    light = np.array([1.00, 0.95, 0.84])
    t = lum[..., None]
    rgb = np.where(t < 0.55, dark + (mid - dark) * (t / 0.55),
                   mid + (light - mid) * ((t - 0.55) / 0.45))
    rgb = np.clip(rgb * smoothstep(0.0, 0.08, t), 0.0, 1.0)

    alpha = (env > 0.01).astype(np.float64)
    img = np.dstack([rgb, alpha[..., None]])
    Image.fromarray((img * 255 + 0.5).astype(np.uint8), "RGBA").save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
