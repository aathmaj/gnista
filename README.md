<div align="center">

# ⚡ Gnista

**GPU-accelerated 3D point-cloud viewer, inspector, and processing workstation**  
*An open-source Rust counterpart to CloudCompare — built on `eframe`, `wgpu`, and `egui_dock`.*

![Version](https://img.shields.io/badge/version-0.4.0-58a6ff?style=flat-square)
![Rust](https://img.shields.io/badge/rust-1.89%2B-orange?style=flat-square&logo=rust)
![WGPU](https://img.shields.io/badge/wgpu-30.0-3fb950?style=flat-square)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-blueviolet?style=flat-square)
![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-lightgrey?style=flat-square)

</div>

---

Gnista opens multi-gigabyte LiDAR and photogrammetry scans out-of-core, renders them with **Eye-Dome Lighting (EDL)** and **Weighted Blended OIT** at survey coordinates without vertex jitter, and provides the filtering, segmentation, change-detection, meshing, and export tools needed to turn raw scans into deliverables.

---

## 📊 Workstation Status

| Subsystem | Coverage | Highlights |
| --- | --- | --- |
| **Core Rendering & GPU** | `██████████` **100%** | RTE `f64→f32`, frustum + SSE/LOD, LRU VRAM cache, EDL + presets, Weighted Blended OIT, Split-Screen Compare |
| **Processing & Analysis** | `██████████` **100%** | Subsample, SOR/ROR, PCA Normals, RANSAC, ICP, C2C, **M3C2**, **C2M + 2.5D Mesh**, **Ground Filter**, **Connected Components**, **Region Growing**, **DEM / Hillshade / Contours** |
| **Formats & I/O** | `█████████░` **90%** | COPC/LAZ (out-of-core), LAS/LAZ, E57, PLY, ASCII/CSV, OBJ/STL mesh import, DXF/CSV/PNG exports |
| **Workstation UI & CLI** | `██████████` **100%** | Dockable panels, Quick-Action Toolbar, Floating HUD (Picked Point + Colorbar), Custom Ramp Editor, Class Filtering, Flight-Line Keyframes, Sequence PNG Export, Headless CLI |

> See [ROADMAP.md](ROADMAP.md) for the full release history and planned `v0.5+` features.

---

## 📸 Screenshots

| Terrain demo (`--demo terrain`) | Two overlapping scans (`--demo two-scans`) |
| :---: | :---: |
| <img src="docs/terrain.png" width="420" alt="Terrain demo"> | <img src="docs/two-scans.png" width="420" alt="Two overlapping scans"> |

| Building facade (`building.ply`) | COPC terrain (`terrain.copc.laz`) |
| :---: | :---: |
| <img src="docs/building.png" width="420" alt="Building facade"> | <img src="docs/from-file.png" width="420" alt="COPC terrain"> |

All four are rendered headlessly from the checked-in synthetic scenes with `--screenshot`.

---

## 🚀 Quick Start

```bash
cargo run --release -- --demo terrain            # open the GUI on a demo scene
cargo run --release -- examples/data/building.ply  # open a point-cloud file
cargo run --release -- --info examples/data/terrain.copc.laz
```

Built-in deterministic `--demo <name>` scenes: `terrain`, `building`, `topography`, `vegetation`, `two-scans`, and `ascii`.

---

## ✨ Features

### 🎨 Rendering & Visualization
- **Relative-to-Eye (`f64 → f32`)** transforms keep georeferenced UTM clouds rock-steady at sub-millimetre zoom.
- **Out-of-core Octree + LRU VRAM Cache** (5M–100M point budget) with CPU frustum culling and screen-space-error LOD traversal.
- **Two-Pass WGSL Eye-Dome Lighting (EDL)** with tuned presets (*Airborne Terrain*, *Indoor Architecture*, *Dense Vegetation*, *High-Density Fine*) + manual strength/radius sliders.
- **Order-Independent Transparency (OIT)**: Weighted Blended OIT (`Rgba16Float` accumulation + `R8Unorm` revealage) for overlapping semi-transparent clouds.
- **Split-Screen Dual-Viewport Comparison**: Side-by-side synchronized camera comparison (`View ▸ Split-screen compare` or toolbar `Split`).
- **Floating Viewport HUD**: Live picked-point attribute inspector (`f64` XYZ, RGB, intensity, ASPRS class, scalar value), scalar colorbar legend, and active tool/projection/EDL badge.
- **Custom Colour-Map Editor & Class Filtering**: 8 built-in ramps + editable `Custom` multi-stop gradient (persisted to `custom_ramp.ron`), draggable scalar histograms, and per-class ASPRS visibility toggles.
- **Flight-Line Keyframes & Sequence Export**: Catmull-Rom camera station keyframes (`View ▸ Flight line`), sibling-cloud sequence playback, and numbered PNG frame export.

### 🧪 Processing & Analysis (Async, Cancellable, Undoable)
- **Filtering & Subsampling**: Spatial, voxel-grid, random subsampling; Statistical (SOR) and Radius (ROR) outlier removal.
- **Normals & Surface Attributes**: PCA normal estimation with orientation propagation, roughness, and local density scalar fields.
- **Segmentation & Classification**:
  - **Ground Filter (PMF-style)**: Multi-scale morphological opening classifying ASPRS `Ground (2)` vs `Unclassified (1)` or splitting ground/non-ground.
  - **Connected Components**: Euclidean spatial clustering (`Cluster` scalar field or split into child clouds).
  - **Region Growing**: Normal-angle + surface-variation planar patch segmentation (`Region` scalar field or split).
  - **RANSAC Plane** fitting.
- **Change Detection & Distance**:
  - **M3C2**: Normal-oriented signed change detection with local cylinder projection and uncertainty (`M3C2_dist`, `M3C2_uncertainty`).
  - **Cloud-to-Mesh (C2M) & 2.5D Meshing**: Reconstruct 2.5D triangulated surfaces (export `.obj`), load `.obj`/`.stl` meshes, and compute signed C2M distances.
  - **Cloud-to-Cloud (C2C)** nearest-neighbour distance & **ICP Registration** (point-pair / colour-pair seeding + 4×4 matrix report).
- **Raster, Contours & Profile Export**:
  - **2.5D DEM & Hillshade PNG** heightmap / shaded-relief export.
  - **Marching-Squares Contours** exported to **DXF** or **CSV**.
  - **Cross-Section Profile** 2D CSV / DXF export directly from the Profile tab.
  - **Slice Extraction**: Clip-box slab extraction or multi-slab sweep along X/Y/Z.

---

## 📦 Supported Formats

| Format | Read | Write | Notes |
| --- | :---: | :---: | --- |
| `.copc.laz` | ✅ | ✅ | Native out-of-core octree streaming, LOD previews |
| `.las` / `.laz` | ✅ | ✅ | Full attributes, GPS time, return numbers, ASPRS classes |
| `.e57` | ✅ | ✅ | Pure-Rust ASTM E57, multi-scan |
| `.ply` | ✅ | ✅ | Binary and ASCII, RGB |
| `.xyz` / `.pts` / `.txt` / `.csv` | ✅ | ✅ (CSV) | Configurable column mapping dialog |
| `.obj` / `.stl` | ✅ | ✅ (OBJ) | Triangle meshes for C2M distance & 2.5D surface export |
| `.dxf` / `.png` | — | ✅ | Contours/profile DXF, DEM/hillshade PNG, sequence frames |

---

## 🖥️ Headless CLI

Every major operation works headlessly without opening a window:

```bash
# Format conversion, subsampling & outlier removal
gnista --convert in.copc.laz out.laz
gnista --subsample in.laz out.ply --voxel 0.05
gnista --sor in.las out.las --k 12 --sigma 1.5
gnista --ror in.las out.las --radius 0.5 --k 4

# Registration, clustering, ground filtering & segmentation
gnista --icp scan-a.las scan-b.las merged.laz --iterations 50
gnista --ground-filter terrain.laz classified.laz --grid-size 1.5 --height-threshold 0.4
gnista --cluster building.ply clusters.laz --radius 0.5 --min-points 50
gnista --region-grow in.laz regions.laz --angle 15 --min-points 50

# Change detection, C2M, DEM, contours & slicing
gnista --m3c2 epoch1.laz epoch2.laz diff.laz
gnista --c2m scan.laz surface.obj c2m.laz
gnista --dem terrain.copc.laz hillshade.png --hillshade
gnista --contours terrain.copc.laz contours.dxf --contour-interval 2.0
gnista --slice import.laz slice.laz --slice-axis z --slice-step 0.5 --slice-thickness 0.4

# Headless rendering & sequence export
gnista --demo terrain --screenshot docs/terrain.png --size 1280x720 --distance 0.9
gnista --demo two-scans --export-sequence ./frames --size 1280x720
gnista --info in.copc.laz
```

---

## 🛠️ Building

Requires Rust **1.89+** and a Vulkan / Metal / DX12 capable GPU for the GUI (the headless CLI runs anywhere).

```bash
git clone https://github.com/Aathmaj/gnista
cd gnista
cargo build --release
```

Linux dependencies:

```bash
sudo apt install libxkbcommon-dev libwayland-dev libx11-dev libxcb1-dev \
     libudev-dev libvulkan1 mesa-vulkan-drivers
```

---

## ⌨️ Controls & Shortcuts

| Action | Input |
| --- | --- |
| Orbit / Pan / Zoom | Left drag / Middle or Alt+Left drag / Wheel |
| Frame selection / scene | `F` |
| Standard views (Top, Front, Right, Bottom, Back, Left) | `1` … `6` |
| Fly mode | View ▸ Fly mode (`W A S D` + `Q`/`E`) |
| Lasso / Box selection | `Shift` + left drag (`Space` toggles) |
| Undo / Redo | `Ctrl+Z` / `Ctrl+Y` |
| Shortcut cheatsheet / Cancel jobs | `F1` / `Ctrl+Esc` |

---

## 📄 License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) at your option.
