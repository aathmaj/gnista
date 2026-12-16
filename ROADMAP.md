# Gnista Roadmap

This document tracks what has been shipped in Gnista through **v0.4.0** and what is planned for future releases.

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

## 🔮 Future Ideas (v0.5+)

### Rendering & Visualization
- [ ] **Direct Video / GIF Encoding**: Bundle `gif` or invoke `ffmpeg` from `--export-sequence` / Flight Line export to produce `.mp4` / `.gif` directly.
- [ ] **Normal-Lit / Eye-Dome Hybrid Shading**: Optional Lambertian / Blinn-Phong surface lighting when PCA normals are present.
- [ ] **Swipe-Divider Overlay Mode**: Optional single-viewport vertical swipe handle in addition to side-by-side split-screen.
- [ ] **3D Mesh Rendering**: Render reconstructed 2.5D or imported OBJ/STL meshes as wireframe/shaded overlays in the `wgpu` viewport.

### Processing & Analysis
- [ ] **Screened Poisson 3D Surface Reconstruction**: Full watertight 3D meshing beyond 2.5D terrain grids.
- [ ] **GPU-Accelerated kNN / ICP / Filtering**: Compute-shader spatial hashing for multi-million-point SOR, normals, and M3C2.
- [ ] **Batch / Pipeline CLI Recipes**: Chain multiple operations in one pass or via a `.ron`/`.toml` recipe file without intermediate disk writes.
- [ ] **Trajectory / Scanner Station Import**: Import `.traj` / `.csv` scanner poses directly into Flight-Line keyframes.

### Formats, Persistence & Ecosystem
- [ ] **Project Bundles (`.gnista`)**: Save/load full workspace state (cloud paths, transforms, scalar specs, clip box, flight keyframes, opacity).
- [ ] **Additional Formats**: ROS `.pcd`, terrestrial `.ptx`, and GeoTIFF (`.tif`) raster DEM export with spatial reference tags.
- [ ] **CRS / EPSG Reprojection & Global Shift Dialog**: Explicit survey coordinate shift & PROJ reprojection on import/export.
- [ ] **Automated GUI Interaction Tests**: Headless/harness UI tests covering dock drag, histogram sliders, and viewport picking.
