# 3D Black Hole Viewer

Real-time renderer of a rotating (Kerr) black hole with a volumetric accretion disk, written in C++ and CUDA.
For every pixel the program traces a light ray along a null geodesic in curved spacetime
and integrates the light emitted by the disk along this path.

![Art mode](docs/art_wide.jpg)

## Two modes

| Art mode (default) | Realistic mode ("Optically thick disk") |
|---|---|
| ![Art mode, near edge-on](docs/art_edge.jpg) | ![Realistic mode](docs/thick_wide.jpg) |
| ![Art mode orbit](docs/orbit.gif) | ![Realistic mode orbit](docs/orbit_thick.gif) |
| Semi-transparent disk with a starfield behind it. The disk temperature is normalized for every spin, so the disk always has the same peak brightness. | Optically thick disk that extends to 100 M. The accretion rate is fixed, so a slowly rotating black hole has a cooler and dimmer disk. The starfield is turned off: at the exposure needed for the disk, stars would be too dim to see. |

## Physics

- **Kerr metric** in Kerr-Schild coordinates. These coordinates have no singularity at the event horizon,
  so rays can cross it without numerical problems.
- **Geodesics** are integrated with RK4 in Hamiltonian form, with analytic metric derivatives.
  The step size is adaptive and becomes smaller near the photon sphere, where rays are most sensitive.
- **Accretion disk** uses the Novikov-Thorne thin disk model. The inner edge is at the ISCO,
  and the temperature profile comes from the Page-Thorne flux.
  Density and thickness follow the Shakura-Sunyaev model.
- **Relativistic effects.** The gas moves on Keplerian orbits, so the disk shows Doppler shift
  and relativistic beaming (the approaching side is brighter and bluer), plus gravitational redshift.
- **Radiative transfer.** Emission and absorption are integrated along every ray step
  through the disk volume, with front-to-back compositing.

All formulas are collected in [docs/PHYSICS.md](docs/PHYSICS.md).

### Physically accurate

- shape of the black hole shadow, the photon ring and gravitational lensing of the disk;
- Doppler shift, beaming and gravitational redshift;
- radial temperature profile of the disk, and in realistic mode its dependence on spin.

### Art decisions

- In art mode the disk is semi-transparent. A real disk of this type is optically thick
  (realistic mode shows this).
- Turbulence in the disk comes from a procedural texture, not from a gas simulation.
- Temperature is converted to color with a blackbody approximation, without a full spectrum
  or a camera response model.
- The starfield is a background image, its brightness is not physical.

## Features

- CUDA kernel writes directly into an OpenGL texture (CUDA-OpenGL interop)
- Temporal anti-aliasing (TAA): frames are accumulated while the camera does not move
- ACES tonemapping in realistic mode
- ImGui panel: spin, disk temperature, exposure, disk thickness, mode, textures, TAA

## Build

Requirements:
- Windows, Visual Studio 2022 (C++ workload), CMake 3.16+, Git
- CUDA Toolkit 13.1
- NVIDIA GPU. The project is set up for compute capability 7.5 (GTX 16xx / RTX 20xx).
  For other GPUs change `CMAKE_CUDA_ARCHITECTURES` in `CMakeLists.txt`.

```bash
git clone --recursive https://github.com/Belich05/3DBlackHoleViewer.git
cd 3DBlackHoleViewer
.\vcpkg\bootstrap-vcpkg.bat
cmake -B build -S .
cmake --build build --config Release
.\build\Release\3DViewer.exe
```

Shaders and textures are copied next to the executable, so it can be started from any folder.

Tested on a laptop with a GTX 1650.

## Tests

The Kerr and accretion disk formulas live in one header, `src/KerrMath.h`. The CUDA kernel,
the UI and the unit tests all use it, so the tested code is the same code that renders the image.
The tests (GoogleTest) check it against known values: horizon, ISCO and photon orbit radius
for several spins, zero flux at the ISCO, the r^-3 falloff of the flux far from the hole,
and that a faster spin gives a hotter disk.

```bash
ctest --test-dir build -C Release
```

## Controls

| Input | Action |
|---|---|
| Left mouse drag | Orbit the camera |
| Mouse wheel, W / S | Zoom |
| A / D | Rotate around the black hole |

## Project structure

```
src/
  Ray.cu                 geodesics, disk model, radiative transfer, CUDA kernel
  KerrMath.h             Kerr and Novikov-Thorne formulas (shared by GPU, UI and tests)
  AssetPath.cpp/h        finds shaders and textures next to the exe
  Renderer.cpp/h         OpenGL and CUDA setup, settings
  ImguiRenderer.cpp/h    UI
  App.cpp/h, main.cpp    window, input, main loop
  CameraController.*     orbit camera
docs/
  PHYSICS.md             all formulas
tests/
  test_kerr_math.cpp     unit tests
tools/
  gen_disk_texture.py    procedural disk texture generator
assets/
  shaders/, textures/
```

## Credits

- Star background by [bumbibanane](https://blenderartists.org/u/bumbibanane) (Blender Artists),
  used with the author's permission. The picture belongs to its author.
- The disk texture is generated by `tools/gen_disk_texture.py`.

## Papers

- Kerr (1963): the Kerr metric
- Bardeen, Press & Teukolsky (1972): orbits around a rotating black hole, ISCO
- Novikov & Thorne (1973), Page & Thorne (1974): thin disk model and its flux
- Shakura & Sunyaev (1973): disk structure
