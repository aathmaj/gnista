# PointForge

A GPU-accelerated 3D point-cloud viewer, inspector and processing workstation
for Windows, macOS and Linux — a Rust counterpart to CloudCompare, built on
`eframe`, `wgpu` and `egui_dock`.

PointForge opens multi-gigabyte LiDAR and photogrammetry scans out-of-core,
renders them with Eye-Dome Lighting at survey coordinates without vertex
jitter, and gives you the editing, measurement and registration tools you need
to turn raw scans into deliverables.

## Features

**Workstation UI** — dockable, resizable panels (`egui_dock`): scene
hierarchy with folders, visibility checkboxes and multi-selection; GPU viewport
embedding a `wgpu` render callback; scalar-field inspector with histograms and
range sliders; operation console; measurement table; status bar with FPS, VRAM
budget, `f64` cursor coordinates, selection count and cancelable job progress.

**Formats**

| Format | Read | Write | Notes |
| --- | --- | --- | --- |
| `.copc.laz` | ✅ | ✅ | Native out-of-core octree streaming, LOD previews |
| `.las` / `.laz` | ✅ | ✅ | Full attribute set, GPS time, return numbers |
| `.e57` | ✅ | ✅ | Pure-Rust ASTM E57, multi-scan |
| `.ply` | ✅ | ✅ | Binary and ASCII, RGB |
| `.xyz` / `.pts` / `.txt` / `.csv` | ✅ | ✅ (CSV) | Configurable column mapping dialog |

Anything that is not COPC is indexed into an out-of-core octree on background
threads; the viewport shows a sparse preview immediately.

**Rendering**

- Relative-to-eye (`f64` world − `f64` eye → `f32`) transforms, so
  georeferenced UTM clouds stay rock-steady when you zoom to a bolt head.
- Compute-side frustum culling and screen-space-error LOD traversal feeding an
  LRU VRAM cache bounded by a 5M–100M point budget, drawn with
  `draw_indirect`.
- Two-pass WGSL Eye-Dome Lighting, round anti-aliased point sprites,
  adjustable point size, perspective and orthographic cameras.
- Colour by RGB, elevation, intensity, ASPRS classification (editable palette
  and visibility), return number, normals, or any computed scalar field, with
  Viridis / Turbo / Jet / Inferno / Magma / Plasma / Cividis / Greyscale ramps
  and interactive min/max ranges.
- Interactive six-plane cross-section box (per-axis min/max sliders and face
  toggles in the Properties panel) plus an axis orientation gizmo in the
  viewport.

**Editing & processing** (all asynchronous, with progress and cancellation)

- GPU lasso and rectangle selection: segment in, segment out (splits a new
  cloud in the tree), invert, assign classification, delete.
- Undo/redo for every edit (Ctrl+Z / Ctrl+Y), backed by the command pattern.
- Subsampling: spatial (minimum spacing), voxel-grid, random percentage.
- Outlier removal: statistical (SOR) and radius (ROR) with parallel KNN.
- PCA normal estimation with orientation propagation, local roughness and
  density scalar fields.
- RANSAC plane / ground segmentation.
- Registration: 3+ point-pair picking, colour-pair seeding, and ICP refinement
  with RMS report and the resulting 4×4 matrix.
- Cloud-to-cloud (C2C) nearest-neighbour distances, split/filter by scalar
  range, merge clouds.

**Measurement** — point picking with full attributes (`f64` X/Y/Z, RGB,
intensity, classification, GPS time), 2-point distance with ΔX/ΔY/ΔZ,
multi-segment polyline length, 3-point angle, and 2.5D grid volume.

**Headless CLI** — the same engine without a window:

```text
pointforge --convert in.copc.laz out.laz
pointforge --subsample in.laz out.ply --voxel 0.05
pointforge --subsample in.laz out.ply --random 0.25
pointforge --sor in.las out.las --k 12 --sigma 1.5
pointforge --ror in.las out.las --radius 0.5 --k 4
pointforge --icp scan-a.las scan-b.las merged.laz --iterations 50
pointforge --info in.copc.laz
```

## Building

Requires a Rust toolchain (1.89+) and a Vulkan / Metal / DX12 capable GPU for
the GUI. The headless CLI runs anywhere.

```bash
git clone https://github.com/pointforge/pointforge
cd pointforge
cargo build --release
./target/release/pointforge                 # workstation
./target/release/pointforge --info scan.laz # headless
```

Linux also needs the usual windowing packages:

```bash
sudo apt install libxkbcommon-dev libwayland-dev libx11-dev libxcb1-dev \
     libudev-dev libvulkan1 mesa-vulkan-drivers
```

COPC support is behind the default `copc` feature; build with
`--no-default-features` to drop the reader/writer.

## Using the viewer

| Action | Input |
| --- | --- |
| Orbit | Left drag (or right drag) |
| Pan | Middle drag, or Alt + left drag |
| Zoom | Mouse wheel |
| Frame selection (`F`) | `F` |
| Standard views (top, front, right, bottom, back, left) | `1` … `6` |
| Fly mode | View ▸ Fly mode, then `W A S D` + `Q`/`E` |
| Lasso / box selection | `Shift` + left drag; `Space` toggles lasso ⇄ box |
| Undo / redo | `Ctrl+Z` / `Ctrl+Y` |
| Cancel background jobs / clear tools | `Esc` (`Ctrl+Esc` cancels jobs) |

Drag a file onto the window (or *File ▸ Import*) to open it. Import dialogs for
ASCII files let you map X, Y, Z, R, G, B, intensity, classification and scalar
columns; header names are matched automatically.

## Architecture

```text
src/
  app.rs            dock layout, menus, shortcuts, dialogs
  project.rs        document state: tree, camera, selections, jobs, history
  cloud/            struct-of-arrays storage, DB tree, colour specs, shading
  formats/          las, laz, copc, e57, ply, ascii/csv readers and writers
  io/               format dispatch, merging, export
  octree/           out-of-core octree build, storage, queries
  render/           RTE camera, projections, frustum, SSR traversal, wgpu
                    pipelines and the EDL post-process
  ops/              filters, normals/RANSAC, registration, distance,
                    selection, measurement, undo/redo history
  job/              background task manager with progress + cancellation
  ui/               scene tree, viewport, properties, console, status bar
  cli.rs            headless subcommands
tests/              integration tests for octree, formats and operations
```

The core (cloud model, formats, octree, operations) is UI-free and fully
unit-testable without a GPU; the GUI is a thin shell over it.

## Testing

```bash
cargo test          # unit + integration tests
cargo clippy --all-targets
```

The suite covers octree construction/traversal and query correctness against
brute force, every filter and registration routine, measurement maths,
undo/redo, and round-trips through LAS, LAZ, COPC, PLY, E57 and CSV that go
through the same import/export dispatch the GUI and CLI use. Colours,
intensities, classifications and return numbers are checked point by point,
and deliberately malformed files must return errors, never panic.

## License

Dual-licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. Contributions are accepted under the same terms.
