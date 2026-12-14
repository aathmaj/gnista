# PointForge

A GPU-accelerated 3D point-cloud viewer, inspector and processing workstation
for Windows, macOS and Linux — a Rust counterpart to CloudCompare, built on
`eframe`, `wgpu` and `egui_dock`.

PointForge opens multi-gigabyte LiDAR and photogrammetry scans out-of-core,
renders them with Eye-Dome Lighting at survey coordinates without vertex
jitter, and gives you the editing, measurement and registration tools you need
to turn raw scans into deliverables.

## Screenshots

| Terrain demo | Two overlapping scans |
| --- | --- |
| <img src="docs/terrain.png" width="420" alt="Terrain demo"> | <img src="docs/two-scans.png" width="420" alt="Two overlapping scans"> |

| Building (`building.ply`) | COPC terrain (`terrain.copc.laz`) |
| --- | --- |
| <img src="docs/building.png" width="420" alt="Building facade"> | <img src="docs/from-file.png" width="420" alt="COPC terrain"> |

All four are rendered headlessly from the checked-in data with
`--screenshot` (see *Headless CLI* below).

## Quick start

```bash
cargo run --release -- --demo terrain      # open the workstation on a demo scene
cargo run --release -- examples/data/building.ply
cargo run --release -- --info examples/data/terrain.copc.laz
```

`--demo <name>` builds a deterministic synthetic scene, so the viewer is
usable without any data: `terrain`, `building`, `topography`, `vegetation`,
`two-scans` and `ascii`.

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
- CPU frustum culling and screen-space-error LOD traversal feeding an
  LRU VRAM cache bounded by a 5M–100M point budget; the visible chunks of a
  cloud are stitched into one vertex buffer and drawn as a single instanced
  call.
- Two-pass WGSL Eye-Dome Lighting with four tuned presets (Airborne Terrain,
  Indoor Architecture, Dense Vegetation, High-Density Fine) plus manual
  strength/radius sliders, round anti-aliased point sprites, adjustable point
  size, perspective and orthographic cameras.
- Colour by RGB, elevation, intensity, ASPRS classification (editable palette
  and visibility), return number, normals, or any computed scalar field, with
  Viridis / Turbo / Jet / Inferno / Magma / Plasma / Cividis / Greyscale ramps
  and interactive min/max ranges.
- Interactive six-plane cross-section box (per-axis min/max sliders and face
  toggles in the Properties panel), axis orientation gizmo, scale bar and
  north arrow in the viewport.
- Turntable animation, `1`–`6` standard views, and a `F1` shortcut cheatsheet.

**Editing & processing** (all asynchronous, with progress and cancellation)

- GPU lasso and rectangle selection: segment in, segment out (splits a new
  cloud in the tree), invert, assign classification, delete.
- Undo/redo for every edit (Ctrl+Z / Ctrl+Y), backed by the command pattern.
- Subsampling: spatial (minimum spacing), voxel-grid, random percentage.
- Outlier removal: statistical (SOR) and radius (ROR) with parallel KNN.
- PCA normal estimation with orientation propagation, local roughness and
  density scalar fields.
- RANSAC plane / ground segmentation.
- Region growing on PCA normals: clusters are grown where neighbouring normals
  agree within an angle threshold and the local surface variation stays under
  a curvature threshold. Results land in a `Region` scalar field or are split
  into child clouds, and are undoable.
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
pointforge --region-grow in.laz regions.laz --angle 15 --min-points 50
pointforge --region-grow vegetation.e57 veg.laz --angle 25 --curvature 0.3
pointforge --info in.copc.laz
```

Opening files and rendering images:

A `--demo` screenshot uses that demo's own colouring; a `--render` file is
coloured by its RGB attribute when present, otherwise by the ASPRS class
palette or an elevation ramp.

```text
pointforge scan.laz                                  # GUI
pointforge --demo terrain                            # GUI on a synthetic demo
pointforge --demo terrain --write out.laz            # export the demo
pointforge --render in.copc.laz --screenshot out.png # headless render
pointforge --demo terrain --screenshot docs/terrain.png --size 1280x720 --distance 0.9
```

| Flag | Meaning |
| --- | --- |
| `--demo <name>` | Build a synthetic scene: `terrain`, `building`, `topography`, `vegetation`, `two-scans`, `ascii` |
| `--seed <n>` | Seed for the demo generators (default `7`) |
| `--render <file>` | Load a file for headless rendering instead of the GUI |
| `--screenshot <png>` | Write the rendered frame to a PNG |
| `--size <WxH>` | Render size (default `1600x900`) |
| `--distance <k>` | Camera distance as a multiple of the cloud diagonal |
| `--yaw <deg>` / `--pitch <deg>` | Camera orientation |
| `--point-size <px>` | Splat diameter in pixels |
| `--edl <true\|false>` / `--edl-strength <s>` | Eye-Dome Lighting toggle and strength |
| `--edl-preset <name>` | EDL preset: `Airborne Terrain`, `Indoor Architecture`, `Dense Vegetation`, `High-Density Fine` (case-insensitive; `Custom` or no preset keeps the explicit values) |
| `--region-grow <in> <out>` | Region-growing segmentation, one output file per cluster |
| `--angle <deg>` | Region-growing normal deviation threshold (default `15`) |
| `--curvature <c>` | Region-growing surface-variation threshold (default `0.05`) |
| `--min-points <n>` | Drop region-growing clusters smaller than `n` points (default `50`) |
| `--voxel <size>` | Voxel size for `--subsample` |

`examples/data/` ships reference scans used by the tests and screenshots:

| File | Points | Notes |
| --- | --- | --- |
| `terrain.copc.laz` | 60 000 | real COPC file, UTM-like coordinates (~5e5, 4.1e6) |
| `two-scans-1.laz` / `-2.laz` | 30 000 each | overlapping scans for ICP |
| `building.ply` | 40 000 | facade, binary PLY with RGB |
| `vegetation.e57` | 70 000 | multi-return airborne scan |
| `survey.csv` | 5 000 | `X,Y,Z,R,G,B,Intensity,Classification` |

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
| Shortcut cheatsheet | `F1` |
| Recent files | *File ▸ Recent* |
| Turntable animation | View ▸ Turntable |
| EDL preset | View tab ▸ *EDL preset* dropdown |
| Region growing | Process ▸ *Region growing* |
| Cancel background jobs / clear tools | `Esc` (`Ctrl+Esc` cancels jobs) |

Drag a file onto the window (or *File ▸ Import* or *File ▸ Recent*) to open
it. Import dialogs for ASCII files let you map X, Y, Z, R, G, B, intensity,
classification and scalar columns; header names are matched automatically.
Scalar ranges can be dragged directly on the histograms in the Properties
panel.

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
                    pipelines, the EDL post-process and its presets
  ops/              filters, normals/RANSAC, region growing, registration,
                    distance, selection, measurement, undo/redo history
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
brute force, every filter and registration routine, region-growing
segmentation of synthetic surfaces, measurement maths,
undo/redo, and round-trips through LAS, LAZ, COPC, PLY, E57 and CSV that go
through the same import/export dispatch the GUI and CLI use. Colours,
intensities, classifications and return numbers are checked point by point,
and deliberately malformed files must return errors, never panic.

## License

Dual-licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. Contributions are accepted under the same terms.
