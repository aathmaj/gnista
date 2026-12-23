<div align="center">

# Gnista

**GPU-accelerated 3D point-cloud viewer, inspector, Gaussian splat converter, and processing workstation**

[![Rust](https://img.shields.io/badge/Rust-1.89%2B-orange?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org)
[![WGPU](https://img.shields.io/badge/WGPU-30.0-3fb950?style=flat-square&logo=webgpu&logoColor=white)](https://wgpu.rs)
[![Version](https://img.shields.io/badge/Release-v0.4.0-58a6ff?style=flat-square)](ROADMAP.md)
[![Platform](https://img.shields.io/badge/Platform-Win%20%7C%20macOS%20%7C%20Linux-555555?style=flat-square)](#building-and-testing)
[![License](https://img.shields.io/badge/License-MIT%20%2F%20Apache%202.0-007ec6?style=flat-square)](LICENSE-MIT)

[Quick Start](#quick-start) &nbsp;&middot;&nbsp;
[Demos](#demo-and-screenshots) &nbsp;&middot;&nbsp;
[Features](#features-in-detail) &nbsp;&middot;&nbsp;
[CLI Reference](#headless-cli-reference) &nbsp;&middot;&nbsp;
[Architecture](#architecture) &nbsp;&middot;&nbsp;
[Roadmap](ROADMAP.md) &nbsp;&middot;&nbsp;
[Building](#building-and-testing)

</div>

---

Gnista is a cross-platform, GPU-accelerated 3D point-cloud workstation written in Rust. It streams multi-gigabyte LiDAR, photogrammetry, spatial/IR, and 3D Gaussian Splatting (`.splat`) datasets out-of-core, renders them at full `f64` survey coordinates without vertex jitter using **Eye-Dome Lighting (EDL)** and **Weighted Blended Order-Independent Transparency (OIT)**, and provides both an interactive docked GUI and a scriptable headless CLI for filtering, segmentation, change detection, meshing, and deliverables export.

---

## Table of Contents

1. [Workstation Status](#workstation-status)
2. [Screenshots](#screenshots)
3. [Quick Start](#quick-start)
4. [Features in Detail](#features-in-detail)
   - [Rendering and Visualization](#rendering-and-visualization)
   - [Processing and Analysis](#processing-and-analysis)
   - [3D Gaussian Splatting and Video Pipeline](#3d-gaussian-splatting-and-video-pipeline)
   - [Measurement and Inspection](#measurement-and-inspection)
5. [Supported Formats](#supported-formats)
6. [Headless CLI Reference](#headless-cli-reference)
7. [Controls and Shortcuts](#controls-and-shortcuts)
8. [Architecture](#architecture)
9. [Open-Source Stack and Dependencies](#open-source-stack-and-dependencies)
10. [Building and Testing](#building-and-testing)
11. [Roadmap and License](#roadmap-and-license)

---

## Workstation Status

| Subsystem | Coverage | Status | Highlights |
| --- | --- | --- | --- |
| **Core Rendering & GPU** | `[##########]` **100%** | Complete | RTE `f64->f32`, frustum + SSE/LOD culling, LRU VRAM cache, 2-pass EDL + presets, Weighted Blended OIT, Split-Screen Swipe Compare, Normal-Lit shading, 3D Mesh Wireframe Overlays |
| **Processing & Analysis** | `[##########]` **100%** | Complete | Spatial/Voxel/Random Subsample, SOR/ROR, PCA Normals, RANSAC, ICP, C2C, M3C2, C2M + 2.5D Meshing, Ground Filter (PMF), Connected Components, Region Growing, DEM/Hillshade/Contours |
| **3D Gaussian Splatting** | `[##########]` **100%** | Phase 2 | Native 32-byte `.splat` + INRIA 3DGS `.ply` I/O (`ply-rs`), RGB-D/IR depth-frame fusion (`image`), floater pruning, volumetric 3D meshing, `splat3d.wgsl` covariance shader, `ffmpeg`/`brush` video bridge |
| **Formats & I/O** | `[######### ]` **90%** | Active | COPC/LAZ (out-of-core), LAS/LAZ, E57, PLY, `.splat`, ASCII/CSV, OBJ/STL mesh import, DXF/CSV/PNG/GIF exports |
| **Workstation UI & CLI** | `[##########]` **100%** | Complete | Persistent `egui_dock` layout, Quick-Action Toolbar, Floating HUD, Custom Ramp Editor, Class Filtering, Flight-Line Keyframes, Sequence PNG/GIF Export, Full Headless CLI |

> See [ROADMAP.md](ROADMAP.md) for the milestone plan from **v0.5** through **v1.0**.

---

## Demo and Screenshots

<div align="center">
  <img src="docs/demo.gif" width="840" alt="Gnista animated demo reel">
  <br>
  <em>Showcase reel generated from the four headless GPU renders below. Generate a live 360-degree turntable GIF with <code>gnista --demo terrain --export-gif docs/turntable.gif --size 960x540 --fps 12</code>.</em>
</div>

<br>

| Terrain demo (`--demo terrain`) | Two overlapping scans (`--demo two-scans`) |
| :---: | :---: |
| <img src="docs/terrain.png" width="420" alt="Terrain demo"> | <img src="docs/two-scans.png" width="420" alt="Two overlapping scans"> |

| Building facade (`building.ply`) | COPC terrain (`terrain.copc.laz`) |
| :---: | :---: |
| <img src="docs/building.png" width="420" alt="Building facade"> | <img src="docs/from-file.png" width="420" alt="COPC terrain"> |

All four screenshots are rendered headlessly from the checked-in synthetic scenes using `--screenshot`.

### Complex Demo Scenes

All four high-density multi-structure demos (`city`, `bridge`, `industrial`, `canyon`) are built directly into Gnista's deterministic generators (`src/examples/mod.rs`).

| City (`--demo city` · 120k pts) | City Turntable |
| :---: | :---: |
| <img src="docs/city.png" width="420" alt="City demo screenshot"> | <img src="docs/city.gif" width="420" alt="City demo turntable"> |

| Suspension Bridge (`--demo bridge` · 100k pts) | Bridge Turntable |
| :---: | :---: |
| <img src="docs/bridge.png" width="420" alt="Bridge demo screenshot"> | <img src="docs/bridge.gif" width="420" alt="Bridge demo turntable"> |

| Industrial Plant (`--demo industrial` · 100k pts) | Industrial Turntable |
| :---: | :---: |
| <img src="docs/industrial.png" width="420" alt="Industrial demo screenshot"> | <img src="docs/industrial.gif" width="420" alt="Industrial demo turntable"> |

| Sedimentary Canyon (`--demo canyon` · 120k pts) | Canyon Turntable |
| :---: | :---: |
| <img src="docs/canyon.png" width="420" alt="Canyon demo screenshot"> | <img src="docs/canyon.gif" width="420" alt="Canyon demo turntable"> |

Re-render any scene with the live GPU renderer on a desktop session using `.\scripts\render_demos.ps1` or:

```powershell
gnista --demo city --screenshot docs/city.png --size 1280x720 --yaw 42 --pitch 28 --distance 0.85
gnista --demo bridge --export-gif docs/bridge.gif --size 800x450 --fps 12
```

---

## Quick Start

```bash
# Open the workstation on a built-in synthetic demo scene
cargo run --release -- --demo terrain

# Open any point-cloud or Gaussian splat file
cargo run --release -- examples/data/building.ply

# Inspect file metadata and bounds headlessly
cargo run --release -- --info examples/data/terrain.copc.laz
```

Built-in deterministic `--demo <NAME>` scenes (no external downloads required):
- `city` — 120k-point UTM-scale urban district with skyscrapers (lit window grids), asphalt roads, lane stripes, park fountain, and boulevard trees
- `bridge` — 100k-point suspension/arch bridge spanning a carved river canyon with pylons, parabolic cables, vertical hangers, deck, and guardrails
- `industrial` — 100k-point refinery plant with cylindrical storage tanks, conical roofs, colour-coded overhead pipe racks, and a tall flare stack
- `canyon` — 120k-point sedimentary canyon with meandering river channel and layered terracotta/sandstone strata
- `terrain` — rough terrain with building, trees, and pond (UTM `f64` RTE rendering)
- `building` — multi-facade architectural scan with RGB
- `topography` — contoured topo-bathymetric elevation surface
- `vegetation` — multi-return airborne canopy and ground
- `two-scans` — overlapping scans offset for ICP registration and M3C2/C2C testing
- `ascii` — tabular survey sample

---

## Features in Detail

### Rendering and Visualization
- **Relative-to-Eye (`f64 -> f32`) Precision**: Subtracts per-cloud `f64` origins on the CPU/uniform split so georeferenced UTM coordinates (`~5e5, 4.1e6`) render without vertex jitter even at sub-millimetre zoom.
- **Out-of-Core Octree & LRU VRAM Cache**: Streams COPC/LAZ and octree-indexed clouds within a configurable 5M–100M point VRAM budget using CPU frustum culling and screen-space-error (SSE) LOD traversal.
- **Two-Pass WGSL Eye-Dome Lighting (EDL)**: Depth pre-pass + 8-neighbour depth-gradient shading with four tuned presets (*Airborne Terrain*, *Indoor Architecture*, *Dense Vegetation*, *High-Density Fine*) plus manual strength and radius sliders.
- **Order-Independent Transparency (Weighted Blended OIT)**: Renders opaque clouds first with depth writes, then accumulates translucent clouds into `Rgba16Float` accumulation and `R8Unorm` revealage targets (`points.wgsl` + `oit.wgsl`) for order-independent blending.
- **Split-Screen Swipe Comparison**: Side-by-side synchronized camera comparison (`View -> Split-screen compare` or toolbar `Split`) with an interactive draggable vertical divider (`8%` to `92%`).
- **Normal-Lit Shading (`Lit`)**: Optional directional Lambertian shading modulated by PCA surface normals.
- **3D Mesh Wireframe Overlays**: Preview reconstructed 2.5D surfaces or load `.obj`/`.stl` triangle meshes directly over point clouds in the 3D viewport.
- **Custom Colour-Map Editor & Class Filtering**: 8 built-in ramps (`Viridis`, `Turbo`, `Jet`, `Inferno`, `Grayscale`, `Magma`, `Plasma`, `Cividis`) plus an editable multi-stop `Custom` ramp persisted to `custom_ramp.ron`, draggable scalar histograms, and per-class ASPRS visibility checkboxes.
- **Floating Viewport HUD**: Top-left tool/projection/EDL pill, bottom-left scalar colorbar legend, and live hovered/picked point attribute card (`f64` XYZ, RGB, intensity, ASPRS class, active scalar value).
- **Flight-Line Keyframes & Sequence Export**: Capture camera stations for smooth Catmull-Rom flythroughs (`View -> Flight line`), step/play sibling clouds (`Sequence` bar), and export numbered PNGs or animated GIFs.

### Processing and Analysis
All processing jobs run asynchronously on background worker threads with progress reporting, cancellation (`Ctrl+Esc`), and command-pattern undo/redo (`Ctrl+Z` / `Ctrl+Y`).

- **Subsampling & Outlier Removal**: Spatial minimum-distance, voxel-grid, and random subsampling; Statistical Outlier Removal (SOR) and Radius Outlier Removal (ROR).
- **PCA Normals & Surface Fields**: Local kNN/radius PCA normal estimation with orientation propagation, surface roughness, and local point density scalar fields.
- **Ground Filtering (PMF-style)**: Multi-scale 2D XY morphological opening (`ops::ground`) classifying ASPRS `Ground (2)` vs `Unclassified (1)` or splitting into `[ground]` / `[non-ground]` clouds.
- **Euclidean Connected Components**: Spatial grid flood-fill clustering (`ops::cluster`) writing a `Cluster` scalar field or splitting into child clouds.
- **Region Growing Segmentation**: Planar/smooth patch segmentation (`ops::region_grow`) using PCA normal-angle and surface-variation curvature thresholds.
- **RANSAC Plane Fitting**: Robust plane extraction.
- **Registration & Change Detection**:
  - **M3C2-style Signed Change Detection** (`ops::m3c2`): Cylinder projection along local surface normals yielding signed distances (`M3C2_dist`) and local roughness uncertainty (`M3C2_uncertainty`).
  - **Cloud-to-Mesh (C2M) & 2.5D Surface Reconstruction** (`ops::mesh`): Reconstruct 2.5D triangulated surfaces, load `.obj`/`.stl` meshes, and compute signed point-to-triangle distances (`C2M`).
  - **Cloud-to-Cloud (C2C) & ICP Registration**: Nearest-neighbour distance and Iterative Closest Point alignment with RMS report and 4x4 transform matrix.
- **Raster, Contours & Slicing**:
  - **2.5D DEM & Hillshade PNG** export (`ops::raster`).
  - **Marching-Squares Contours** exported to ASCII **DXF** or **CSV**.
  - **Cross-Section Profile** 2D **CSV** and **DXF** export from the Profile tab.
  - **Clip-Box Slicing**: Single-slab extraction or multi-slab sweep along X, Y, or Z (`ops::slice`).

### 3D Gaussian Splatting and Video Pipeline
- **Native `.splat` & INRIA 3DGS `.ply` I/O (`src/formats/splat.rs`, `src/formats/splat_ply.rs`)**: Reads and writes standard 32-byte binary `.splat` files and binary little-endian INRIA 3DGS `.ply` files (via `ply-rs`), converting SH DC coefficients (`SH_C0`), sigmoid opacities, log scales, and normalized quaternions cleanly.
- **RGB-D and Infrared Depth-Frame Fusion (`src/ops/rgbd.rs`)**: Back-projects synchronized colour or single-channel IR/thermal images with 8-bit/16-bit depth PNGs (via `image`) directly into 3D point clouds, `.splat`, or INRIA `.ply` models. Single-channel IR imagery is mapped through `Inferno`.
- **Point Cloud / Spatial-IR to `.splat` (`--to-splat`)**: Converts any LiDAR, RGB-D, or IR/intensity cloud into oriented 3D Gaussian splats using local kNN spacing and PCA normal quaternion alignment.
- **Floater Pruning (`--prune-splat`)**: Filters low-opacity floater splats and oversized background ellipsoids before meshing or export.
- **2.5D & Volumetric 3D Splat-to-Mesh (`--splat-to-mesh [--volumetric]`)**: Reconstructs either 2.5D terrain meshes or watertight 3D voxel-boundary triangle meshes exported to Wavefront `.obj`.
- **Elliptical Covariance 3DGS Shader (`src/render/splat3d.wgsl`)**: WGSL vertex/fragment shader validated by `naga` that projects 3D covariance `R * S * S^T * R^T` through the pinhole Jacobian into 2D screen-space conic ellipses with Gaussian falloff.
- **Video-to-3DGS Bridge (`--from-video`)**: Uses `ffmpeg` to extract keyframes from `.mp4`/`.mov`/`.mkv` video and invokes `brush` (if installed on `PATH`) to train a `.splat` model.

### Measurement and Inspection
- Exact `f64` point picking with full attribute readout
- 2-point distance (`dX`, `dY`, `dZ`, Euclidean distance)
- Multi-segment polyline length
- 3-point angle measurement
- 2.5D grid volume computation
- Interactive 2D Profile and Scalar Histogram tabs

---

## Supported Formats

| Format | Read | Write | Notes |
| --- | :---: | :---: | --- |
| `.copc.laz` | Yes | Yes | Native out-of-core octree streaming and LOD previews (behind default `copc` feature) |
| `.las` / `.laz` | Yes | Yes | Full attributes, GPS time, return numbers, ASPRS classification |
| `.e57` | Yes | Yes | Pure-Rust ASTM E57 reader/writer, multi-scan support |
| `.ply` | Yes | Yes | Binary and ASCII, RGB |
| `.splat` | Yes | Yes | 32-byte binary 3D Gaussian Splatting format |
| `.xyz` / `.pts` / `.txt` / `.csv` | Yes | Yes (CSV) | Configurable column mapping dialog with header auto-detection |
| `.obj` / `.stl` | Yes | Yes (OBJ) | Triangle meshes for C2M distance, 2.5D surface export, and viewport overlays |
| `.dxf` / `.png` / `.gif` | No | Yes | Contours/profile DXF, DEM/hillshade PNG, screenshots, and animated GIFs |

---

## Headless CLI Reference

Every processing, conversion, and rendering operation can be executed headlessly without opening a window:

```bash
# Format conversion, subsampling, and outlier removal
gnista --convert in.copc.laz out.laz
gnista --subsample in.laz out.ply --voxel 0.05
gnista --subsample in.laz out.ply --random 0.25
gnista --sor in.las out.las --k 12 --sigma 1.5
gnista --ror in.las out.las --radius 0.5 --k 4

# Registration, clustering, ground filtering, and segmentation
gnista --icp scan-a.las scan-b.las merged.laz --iterations 50
gnista --ground-filter terrain.laz classified.laz --grid-size 1.5 --height-threshold 0.4
gnista --cluster building.ply clusters.laz --radius 0.5 --min-points 50
gnista --region-grow in.laz regions.laz --angle 15 --min-points 50

# Change detection, C2M, DEM, contours, and slicing
gnista --m3c2 epoch1.laz epoch2.laz diff.laz
gnista --c2m scan.laz surface.obj c2m.laz
gnista --dem terrain.copc.laz hillshade.png --hillshade
gnista --contours terrain.copc.laz contours.dxf --contour-interval 2.0
gnista --slice import.laz slice.laz --slice-axis z --slice-step 0.5 --slice-thickness 0.4

# 3D Gaussian Splatting conversions & RGB-D/IR fusion
gnista --to-splat scan.laz model.splat
gnista --fuse-rgbd color_or_ir.png depth16.png scan.splat
gnista --prune-splat model.splat clean.ply --min-opacity 0.25
gnista --splat-to-mesh clean.ply surface.obj
gnista --splat-to-mesh clean.ply object_3d.obj --volumetric
gnista --from-video walkthrough.mp4 scene.splat

# Headless rendering, sequence export, and GIF export
gnista --demo terrain --screenshot docs/terrain.png --size 1280x720 --distance 0.9
gnista --demo two-scans --export-sequence ./frames --size 1280x720
gnista --demo terrain --export-gif docs/turntable.gif --size 960x540 --fps 12
gnista --info in.copc.laz
```

| Flag | Arguments / Default | Description |
| --- | --- | --- |
| `--convert` | `IN OUT` | Convert between supported cloud formats |
| `--subsample` | `IN OUT` | Subsample using `--voxel`, `--spatial`, or `--random` |
| `--sor` / `--ror` | `IN OUT` | Statistical (`--k`, `--sigma`) or Radius (`--radius`, `--k`) outlier filter |
| `--icp` | `FROM TO OUT` | ICP alignment (`--iterations`, default `50`) and merge |
| `--ground-filter` | `IN OUT` | PMF ground classification (`--grid-size`, `--height-threshold`) |
| `--cluster` | `IN OUT` | Euclidean connected-components clustering (`--radius`, `--min-points`) |
| `--region-grow` | `IN OUT` | Normal-based region growing (`--angle`, `--curvature`, `--min-points`) |
| `--m3c2` | `REF COMP OUT` | M3C2 signed change detection (`--radius`) |
| `--c2m` | `CLOUD MESH OUT` | Cloud-to-Mesh distance against `.obj`/`.stl` or 2.5D reconstructed cloud |
| `--dem` | `IN OUT.png` | Export 2.5D DEM PNG (`--grid-size`, `--hillshade`) |
| `--contours` | `IN OUT` | Extract elevation contours to `.dxf` or `.csv` (`--contour-interval`) |
| `--slice` | `IN OUT` | Batch slice along `--slice-axis` (`--slice-step`, `--slice-thickness`) |
| `--to-splat` | `IN OUT.splat` | Convert point cloud / spatial / IR scan to 3D Gaussian Splat |
| `--fuse-rgbd` | `COLOR DEPTH OUT` | Back-project RGB or IR image + depth PNG into `.splat` or INRIA `.ply` |
| `--prune-splat` | `IN OUT` | Prune low-opacity floater splats (supports `.splat` and INRIA 3DGS `.ply`) |
| `--min-opacity` | `0.2` | Minimum opacity `[0..1]` for `--prune-splat` and `--splat-to-mesh` |
| `--splat-to-mesh` | `IN OUT.obj` | Reconstruct 2.5D or watertight volumetric 3D mesh (`--volumetric`) |
| `--volumetric` | flag | Use 3D voxel-boundary meshing instead of 2.5D grid for `--splat-to-mesh` |
| `--from-video` | `VIDEO OUT.splat` | Extract video keyframes (`ffmpeg`) and run `brush` 3DGS trainer |
| `--screenshot` | `PNG` | Render `--demo` or `--render` headlessly (`--size`, `--yaw`, `--pitch`, `--distance`) |
| `--export-sequence` | `DIR` | Export multi-cloud sequence frames as numbered PNGs |
| `--export-gif` | `OUT.gif` | Export multi-cloud sequence or 360-degree turntable as animated GIF (`--fps`) |
| `--edl-preset` | `NAME` | `Airborne Terrain`, `Indoor Architecture`, `Dense Vegetation`, `High-Density Fine` |
| `--info` | `IN` | Print point count, attributes, and `f64` bounds |

---

## Controls and Shortcuts

| Action | Input |
| --- | --- |
| Orbit camera | Left drag (or right drag) |
| Pan camera | Middle drag, or `Alt` + Left drag |
| Zoom at cursor | Mouse wheel |
| Frame selection / scene | `F` |
| Standard views (Top, Front, Right, Bottom, Back, Left) | `1` .. `6` |
| Fly navigation mode | View -> Fly mode (`W A S D` + `Q` / `E`) |
| Lasso / Box point selection | `Shift` + Left drag (`Space` toggles Lasso / Box) |
| Undo / Redo | `Ctrl+Z` / `Ctrl+Y` (or `Ctrl+Shift+Z`) |
| Cancel active tool / Cancel running jobs | `Esc` / `Ctrl+Esc` |
| Keyboard shortcut cheatsheet | `F1` |

---

## Architecture

The core library (`cloud`, `formats`, `io`, `octree`, `ops`, `job`) is UI-free and testable without a GPU; `ui` and `app` form a thin docked workstation shell over `Project`.

```text
src/
  main.rs               Window bootstrap (drag-and-drop enabled)
  lib.rs                Crate root
  cli.rs                Headless CLI parser and command dispatch
  app.rs                Dock layout, menus, toolbar, shortcuts, background job wiring
  project.rs            Document state: DB tree, camera, selection, meshes, split-compare, history
  job.rs                Background task manager with progress and cancellation
  recent.rs             Recent-files persistence (`recent.txt`)
  cloud/                SoA storage, AABB, DB tree, colour specs, custom colormaps, shading
  formats/              las, copc, e57, ply, splat, ascii/csv readers and writers
  io/                   Format dispatch, merging, numbered batch export
  octree/               Out-of-core octree builder, storage, frustum/SSE LOD queries
  render/               RTE camera, projections, frustum, wgpu PointRenderer, points.wgsl, oit.wgsl, edl.rs
  ops/                  filters, normals, cluster, ground, region_grow, registration, distance,
                        m3c2, mesh, raster, slice, splat, selection, measure, history
  scene/                Per-cloud octree index wrapper
  ui/                   viewport (HUD, OIT, split-compare, mesh overlay), properties, db_tree,
                        data_views (profile/histogram), sequence, flight, capture, console, theme, workspace
  examples/             Deterministic seeded demo generators and headless GPU snapshotter
tests/                  Integration tests (formats, octree, ops)
```

---

## Open-Source Stack and Dependencies

Gnista builds on established open-source crates and external tools rather than reimplementing low-level codecs, GPU abstractions, or SfM/3DGS trainers from scratch:

| Layer | Crate / Tool | Role |
| --- | --- | --- |
| GUI & Docking | `eframe` / `egui` 0.38, `egui_dock` 0.23, `rfd` | Cross-platform UI, dockable workstation layout, native file dialogs |
| GPU & Shaders | `wgpu` 30.0, `egui-wgpu`, `bytemuck`, `pollster` | Vulkan/Metal/DX12/WebGPU rendering, EDL, Weighted Blended OIT |
| Math & Parallelism | `glam` 0.34, `nalgebra` 0.35, `rayon` 1.12 | Linear algebra, SVD/PCA, multi-threaded processing |
| Point-Cloud I/O | `las` / `laz` 0.11, `copc-*` 0.10, `e57` 0.11, `ply-rs` | LAS/LAZ, out-of-core COPC, ASTM E57, PLY codecs |
| Image & Video | `image` 0.25 (`png`, `gif`), `ffmpeg` (optional CLI) | Screenshots, DEM/hillshade PNG, animated GIF, video keyframe extraction |
| 3DGS Training | `brush` / `colmap` / `glomap` (optional CLI) | External Structure-from-Motion and differentiable 3DGS optimization |
| CLI & Persistence | `clap` 4, `serde`, `ron`, `serde_json` | Headless CLI parsing, `workspace.ron`, `custom_ramp.ron` |

Planned open-source integrations for `v0.5`–`v1.0` include `pyo3` + `maturin` (Python bindings), `mcap` (ROS 2 bags), `proj` (CRS/EPSG reprojection), `geotiff` (georeferenced DEMs), and `rhai` (custom scalar-field formulas and plugins).

---

## Building and Testing

Requires **Rust 1.89+** and a Vulkan, Metal, or DirectX 12 capable GPU for the GUI and headless GPU renderer.

```bash
git clone https://github.com/aathmaj/gnista
cd gnista
cargo build --release
```

Linux windowing and Vulkan dependencies:

```bash
sudo apt install libxkbcommon-dev libwayland-dev libx11-dev libxcb1-dev \
     libudev-dev libvulkan1 mesa-vulkan-drivers
```

Feature flags:
- `copc` (enabled by default): enables `copc-reader` / `copc-writer` / `copc-core`. Build with `--no-default-features` to omit COPC support.

Quality gate (enforced by CI with `RUSTFLAGS=-D warnings`):

```bash
cargo fmt --all --check
cargo clippy --all-targets
cargo test --all-targets
cargo build --release
```

---

## Roadmap and License

- Roadmap: [ROADMAP.md](ROADMAP.md)
- License: Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
