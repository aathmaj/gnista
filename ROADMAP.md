# Gnista Roadmap (v0.1 → v1.0)

This document tracks what has been shipped in Gnista through **v0.4.0** and the milestone plan leading up to **v1.0.0**.

---

## ✅ Shipped (v0.1 – v0.4)

### v0.1 – Core Workstation
- [x] `eframe` / `egui` / `egui_dock` workstation shell with DB tree, Properties, Console, Profile, Histogram, View, and Status Bar
- [x] Out-of-core octree streaming + LRU VRAM cache (5M–100M point budget)
- [x] Relative-to-eye (`f64 → f32`) rendering with two-pass WGSL Eye-Dome Lighting (EDL)
- [x] Readers/writers: COPC/LAZ, LAS/LAZ, E57, PLY (ASCII/binary), configurable ASCII/CSV
- [x] Filters & tools: spatial/voxel/random subsampling, SOR, ROR, PCA normals, roughness/density, RANSAC, ICP, C2C, lasso/box selection, 2-point/polyline/angle/2.5D volume measurements, undo/redo

### v0.2 – Segmentation & EDL Presets
- [x] Region growing on PCA normals (`ops::region_grow`, `--region-grow`)
- [x] Four tuned EDL presets (`Airborne Terrain`, `Indoor Architecture`, `Dense Vegetation`, `High-Density Fine`)

### v0.3 – Opacity, Workspace, Sequence & Slicing
- [x] Per-cloud opacity slider with two-pass opaque + translucent rendering
- [x] Persistent `workspace.ron` dock layout with versioned fallback & reset
- [x] Sibling-cloud sequence playback bar (`ui::sequence`)
- [x] Clip-box slab extraction & multi-slab axis sweep (`ops::slice`, `--slice`)

### v0.4 – Advanced Analysis, OIT, Flight Lines & GUI Revamp
- [x] **M3C2-style Signed Change Detection** (`ops::m3c2`, `--m3c2`)
- [x] **Cloud-to-Mesh (C2M) Distance & 2.5D Surface Reconstruction** + `.obj`/`.stl` loader (`ops::mesh`, `--c2m`)
- [x] **Progressive Morphological Ground Filter** classifying ASPRS Ground (`2`) vs Unclassified (`1`) (`ops::ground`, `--ground-filter`)
- [x] **Euclidean Connected-Components Clustering** (`ops::cluster`, `--cluster`)
- [x] **2.5D DEM / Hillshade PNG & Marching-Squares Contours (DXF/CSV)** (`ops::raster`, `--dem`, `--contours`)
- [x] **Cross-Section Profile DXF & CSV Export** in the Profile tab
- [x] **Order-Independent Transparency (Weighted Blended OIT)** in `points.wgsl` + `oit.wgsl`
- [x] **Split-Screen Dual-Viewport Comparison** with synchronized cameras (`SplitCompare`)
- [x] **Custom Colour-Map Editor** (`ColorMap::Custom`, `custom_ramp.ron`, live stop pickers)
- [x] **Class-Based Filtering** (per-class ASPRS visibility checkboxes + Show/Hide all)
- [x] **Floating Viewport HUD** (picked-point attribute inspector card, scalar colorbar legend, active tool/EDL pill)
- [x] **Skeleton-Based Flight-Line Keyframes** (`ui::flight`) + **Sequence PNG Frame Export** (GUI & `--export-sequence`)
- [x] **GUI Revamp** (obsidian/slate theme, card-grouped inspector, expanded quick-action toolbar)

---

## 🗺️ Path to v1.0

### v0.5 – WebGPU Demo, Video Export, 3D Mesh Overlays & Shading
- [x] **Direct GIF Encoding**: Export `--export-gif`, Sequence bar, and Flight Line flythroughs directly to animated `.gif` (`image` GIF encoder).
- [x] **3D Mesh Viewport Rendering**: Render reconstructed 2.5D surfaces and imported `.obj`/`.stl` meshes as wireframe overlays alongside point clouds (`Process ▸ Mesh / Raster`).
- [x] **Normal-Lit / EDL Hybrid Shading**: Optional Lambertian surface shading when PCA normals are available (`Lit` toolbar toggle / `ViewSettings::normal_lighting`).
- [x] **Swipe-Divider Overlay Mode**: Interactive draggable vertical swipe handle on Split-Screen Compare (`SplitCompare::divider`).
- [x] **Cross-Platform Release CI**: GitHub Actions release workflow (`.github/workflows/release.yml`) building Windows, macOS, and Linux binaries on `v*` tags.
- [ ] **WebAssembly / WebGPU Browser Demo**: Zero-install `eframe` + `wgpu` web build (`gnista.dev`) with drag-and-drop `.laz`/`.ply` and built-in demo scenes.
- [ ] **MP4 Video Encoding & Hero Demo Media**: Optional `ffmpeg` MP4 muxing and 15s README hero GIF/video.

### v0.6 – Project Sessions, Robotics & 3D Gaussian Splatting
- [ ] **Project Bundles (`.gnista`)**: Save and restore full workstation sessions (cloud paths, transforms, scalar specs, clip box, flight keyframes, opacity, camera).
- [ ] **3D Gaussian Splatting (`.splat` / `.ply`) Hybrid Viewer**: GPU-sorted Gaussian Splat renderer alongside LiDAR point clouds for overlaying ground-truth scans on 3DGS captures.
- [ ] **ROS / Robotics Formats (`.pcd`, `.ptx`, `.mcap`, `.bag`)**: Native readers/writers and sequence playback for robotics and terrestrial laser scanning workflows.
- [ ] **GeoTIFF (`.tif`) Raster Export**: Export 2.5D DEMs and hillshades as georeferenced GeoTIFFs.
- [ ] **Scanner Trajectory Import**: Import `.traj` / `.csv` station poses directly into Flight-Line keyframes.

### v0.7 – Python Ecosystem, Georeferencing & Batch Pipelines
- [ ] **Python Bindings (`gnista-py` via `PyO3` / `maturin`)**: `pip install gnista` for calling `gnista.show(points)` from NumPy/Jupyter/Open3D and running M3C2/ground-filter/ICP at Rust speed.
- [ ] **Global Shift Dialog & Precision Guard**: Explicit CloudCompare-style global shift prompt on import/export for large survey coordinates.
- [ ] **CRS / EPSG Reprojection**: Coordinate reference system metadata inspection and reprojection between projected/geographic CRSs (`proj`).
- [ ] **Batch / Pipeline CLI Recipes**: Chain multiple operations in one pass or via a `.ron`/`.toml` recipe file without intermediate disk writes.
- [ ] **Scalar-Field Formula Evaluator**: Custom expression engine (`(Z - Ground) * Intensity`) for derived scalar fields.

### v0.8 – 3D Surface Reconstruction & Advanced Registration
- [ ] **Screened Poisson 3D Surface Reconstruction**: Watertight 3D triangle meshing beyond 2.5D terrain grids.
- [ ] **Global / Feature-Based Coarse Registration**: FPFH / RANSAC automatic alignment before ICP refinement.
- [ ] **Multi-Scan Bundle Adjustment**: Simultaneous alignment of 3+ overlapping scans with loop closure.

### v0.9 – GPU Compute Acceleration & 1B+ Point Scalability
- [ ] **GPU Compute Spatial Hashing**: `wgpu` compute shaders for multi-million-point SOR, ROR, PCA normals, C2C, and M3C2 (`50M pts in <1s`).
- [ ] **Streaming Multi-Cloud Cache (1B+ Points)**: Predictive prefetching and compressed octree chunks for city-scale USGS/AHN COPC datasets at 60+ FPS.
- [ ] **Automated GUI Interaction Test Harness**: Headless UI regression suite covering dock drag, histogram sliders, and viewport picking.

### v1.0 – Production Release & Ecosystem Launch
- [ ] **Stable CLI & Library API**: Semver-locked `gnista` crate API and documented CLI contract.
- [ ] **Cross-Platform Installers & Packaging**: Signed Windows `.msi`/`.exe`, macOS `.dmg` (Universal), Linux AppImage / `.deb` / Flatpak, `cargo install`, `winget`, and `brew`.
- [ ] **Plugin / Scripting Hooks**: Extensible `.rhai` / Python / WASM plugin interface for custom filters and importers.
- [ ] **Complete User Manual & Public Benchmarks**: Full documentation site, 100M+ point benchmarks vs. CloudCompare/MeshLab, and crates.io publication.
