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

### v0.5 – Video Export, 3D Mesh Overlays & Shading
- [ ] **Direct Video / GIF Encoding**: Export `--export-sequence` and Flight Line flythroughs directly to `.mp4` / `.gif` (via `gif` crate or `ffmpeg` integration).
- [ ] **3D Mesh Viewport Rendering**: Render reconstructed 2.5D surfaces and imported `.obj`/`.stl` meshes as wireframe or shaded triangles alongside point clouds.
- [ ] **Normal-Lit / EDL Hybrid Shading**: Optional Lambertian / Blinn-Phong surface shading when PCA normals are available.
- [ ] **Swipe-Divider Overlay Mode**: Interactive vertical swipe handle on top of side-by-side Split-Screen Compare.

### v0.6 – Project Sessions & Additional Formats
- [ ] **Project Bundles (`.gnista`)**: Save and restore full workstation sessions (cloud paths, transforms, scalar specs, clip box, flight keyframes, opacity, camera).
- [ ] **ROS `.pcd` & Terrestrial `.ptx` Support**: Native readers and writers for robotics and terrestrial laser scanning workflows.
- [ ] **GeoTIFF (`.tif`) Raster Export**: Export 2.5D DEMs and hillshades as georeferenced GeoTIFFs.
- [ ] **Scanner Trajectory Import**: Import `.traj` / `.csv` station poses directly into Flight-Line keyframes.

### v0.7 – Georeferencing, CRS & Batch Pipelines
- [ ] **Global Shift Dialog & Precision Guard**: Explicit CloudCompare-style global shift prompt on import/export for large survey coordinates.
- [ ] **CRS / EPSG Reprojection**: Coordinate reference system metadata inspection and reprojection between projected/geographic CRSs.
- [ ] **Batch / Pipeline CLI Recipes**: Chain multiple operations in one pass or via a `.ron`/`.toml` recipe file without intermediate disk writes.

### v0.8 – 3D Surface Reconstruction & Advanced Registration
- [ ] **Screened Poisson 3D Surface Reconstruction**: Watertight 3D triangle meshing beyond 2.5D terrain grids.
- [ ] **Global / Feature-Based Coarse Registration**: FPFH / RANSAC automatic alignment before ICP refinement.
- [ ] **Multi-Scan Bundle Adjustment**: Simultaneous alignment of 3+ overlapping scans with loop closure.

### v0.9 – GPU Compute Acceleration & Scalability
- [ ] **GPU Compute Spatial Hashing**: `wgpu` compute shaders for multi-million-point SOR, ROR, PCA normals, C2C, and M3C2.
- [ ] **Streaming Multi-Cloud Cache**: Predictive prefetching and compressed octree chunks for 1B+ point datasets.
- [ ] **Automated GUI Interaction Test Harness**: Headless UI regression suite covering dock drag, histogram sliders, and viewport picking.

### v1.0 – Production Release
- [ ] **Stable CLI & Library API**: Semver-locked `gnista` crate API and documented CLI contract.
- [ ] **Cross-Platform Installers & Packaging**: Signed Windows `.msi`/`.exe`, macOS `.dmg` (Universal), and Linux AppImage / `.deb` / Flatpak.
- [ ] **Plugin / Scripting Hooks**: Extensible scalar-field and filter scripting interface.
- [ ] **Complete User Manual & Benchmarks**: Full documentation site, dataset benchmarks, and crates.io publication.
