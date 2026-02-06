# 3D Black Hole Viewer

Real-time physically-based black hole visualization using CUDA volumetric ray marching with general relativistic light bending in Kerr spacetime.

![Black Hole Preview](accretion_disk_by_supersean08_df2cozb-fullview.png)

## Physics

- **Kerr metric** (Kerr-Schild coordinates) for spinning black holes
- **Geodesic integration** via RK4 Hamiltonian formulation
- **Novikov-Thorne / Page-Thorne (1974)** accretion disk temperature profile
- **Blackbody radiation** from 1D LUT (1000-40000 K)
- **Relativistic effects**: Doppler shift, beaming, gravitational lensing
- **Shakura-Sunyaev** thin disk density profile
- **Volumetric radiative transfer**: Kirchhoff's law with front-to-back compositing

## Features

- CUDA-accelerated volumetric ray marching (512 steps max)
- Optional 2D disk texture overlay (density + temperature modulation)
- Temporal anti-aliasing (TAA) with accumulation buffer
- ACES filmic tonemapping
- Real-time ImGui controls:
  - Black hole spin (0 = Schwarzschild, 0.998 = extreme Kerr)
  - Disk temperature (1500-30000 K)
  - Disk thickness H/R ratio
  - Camera exposure
  - TAA toggle
  - Disk texture toggle

## Dependencies

- [GLFW](https://www.glfw.org/), [glad](https://glad.dav1d.de/), [stb_image](https://github.com/nothings/stb) — via vcpkg (auto-installed)
- [GLM](https://github.com/g-truc/glm), [Dear ImGui](https://github.com/ocornut/imgui), [EnTT](https://github.com/skypjack/entt) — git submodules
- [CUDA Toolkit 12.x](https://developer.nvidia.com/cuda-toolkit), OpenGL 3.3+

## Requirements

- **GPU**: NVIDIA with CUDA Compute Capability 6.1+ (GTX 1060 or newer)
- **CUDA Toolkit** 12.x
- **Visual Studio 2022** with C++ desktop development workload
- **CMake** 3.16+
- **Git**

## Build

```bash
git clone --recursive https://github.com/Belich05/3DBlackHoleViewer.git
cd 3DBlackHoleViewer
.\vcpkg\bootstrap-vcpkg.bat
cmake -B build -S .
cmake --build build --config Release
.\build\Release\3DViewer.exe
```

## Controls

| Input | Action |
|-------|--------|
| Left mouse drag | Orbit camera |
| Scroll wheel | Zoom in/out |
| W/A/S/D | Move camera |

## Project Structure

```
src/
  Ray.cu              - CUDA ray marching kernel, Kerr geodesics, volumetric rendering
  Renderer.cpp/h      - OpenGL/CUDA interop, texture loading
  ImguiRenderer.cpp/h - UI panels and controls
  App.cpp             - Main loop, input handling
  CameraController.h  - Spherical camera orbit
  Camera.h            - Camera data struct (shared CPU/GPU)
assets/
  shaders/            - GLSL vertex/fragment shaders
  textures/           - Accretion disk textures
```

## References

- Page, D. N. & Thorne, K. S. (1974). "Disk-Accretion onto a Black Hole." *Astrophysical Journal*, 191, 499-506.
- Shakura, N. I. & Sunyaev, R. A. (1973). "Black holes in binary systems." *Astronomy and Astrophysics*, 24, 337-355.
- Kerr, R. P. (1963). "Gravitational Field of a Spinning Mass." *Physical Review Letters*, 11(5), 237-238.
