# Gnista

A GPU-accelerated 3D point-cloud viewer, inspector and processing workstation
for Windows, macOS and Linux — a Rust counterpart to CloudCompare, built on
`eframe`, `wgpu` and `egui_dock`.

Gnista opens multi-gigabyte LiDAR and photogrammetry scans out-of-core,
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
- Per-cloud opacity (0–100 % slider in Properties). Opaque clouds are drawn
  first with depth writes and EDL; translucent clouds follow in a
  depth-tested, alpha-blended second pass that leaves depth untouched, so
  overlays and as-built comparisons blend deterministically without OIT.
- Colour by RGB, elevation, intensity, ASPRS classification (editable palette
  and visibility), return number, normals, or any computed scalar field, with
  Viridis / Turbo / Jet / Inferno / Magma / Plasma / Cividis / Greyscale ramps
  and interactive min/max ranges.
- Interactive six-plane cross-section box (per-axis min/max sliders and face
  toggles in the Properties panel), axis orientation gizmo, scale bar and
  north arrow in the viewport.
- **Extract slice**: pull the clipped slab out into a new child cloud, or
  sweep the clip box along X/Y/Z with a step and thickness to produce one
  cloud per slab — undoable, and available headlessly with `--slice`.
- **Sequence playback**: step or auto-play through the visible clouds of a
  folder (or the current selection) as animation frames, with prev/next,
  loop and 1–30 FPS. Playback only toggles visibility — undo history is not
  touched.
- **Persistent workspace**: the dock layout, pane visibility and sequence-bar
  toggle are saved to `workspace.ron` in the user config directory and
  restored on start; a mismatched or corrupt file falls back to the default
  layout. View ▸ *Reset workspace layout* restores it on demand.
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
- Slice extraction: clip-box slab → new cloud, or a batch sweep along one axis
  with a configurable step and slab thickness.
- Registration: 3+ point-pair picking, colour-pair seeding, and ICP refinement
  with RMS report and the resulting 4×4 matrix.
- Cloud-to-cloud (C2C) nearest-neighbour distances, split/filter by scalar
  range, merge clouds.

**Measurement** — point picking with full attributes (`f64` X/Y/Z, RGB,
intensity, classification, GPS time), 2-point distance with ΔX/ΔY/ΔZ,
multi-segment polyline length, 3-point angle, and 2.5D grid volume.

**Headless CLI** — the same engine without a window:

```text
gnista --convert in.copc.laz out.laz
gnista --subsample in.laz out.ply --voxel 0.05
gnista --subsample in.laz out.ply --random 0.25
gnista --sor in.las out.las --k 12 --sigma 1.5
gnista --ror in.las out.las --radius 0.5 --k 4
gnista --icp scan-a.las scan-b.las merged.laz --iterations 50
gnista --region-grow in.laz regions.laz --angle 15 --min-points 50
gnista --region-grow vegetation.e57 veg.laz --angle 25 --curvature 0.3
gnista --slice import.laz slice.laz --slice-axis z --slice-step 0.5 --slice-thickness 0.4
gnista --info in.copc.laz
```

Opening files and rendering images:

A `--demo` screenshot uses that demo's own colouring; a `--render` file is
coloured by its RGB attribute when present, otherwise by the ASPRS class
palette or an elevation ramp.

```text
gnista scan.laz                                  # GUI
gnista --demo terrain                            # GUI on a synthetic demo
gnista --demo terrain --write out.laz            # export the demo
gnista --render in.copc.laz --screenshot out.png # headless render
gnista --demo terrain --screenshot docs/terrain.png --size 1280x720 --distance 0.9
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
| `--slice <in> <out>` | Batch slice a file, writing one numbered output per slab (`<out>_slice_000_…`, `_001_…`) |
| `--slice-axis <x\|y\|z>` | Axis the sweep steps along (default `z`) |
| `--slice-step <size>` | Distance between slab planes in world units (required by `--slice`) |
| `--slice-thickness <size>` | Slab thickness (defaults to the step, so slabs touch) |
| `--voxel <size>` | Voxel size for `--subsample` |

`examples/data/` ships reference scenes used by the tests and screenshots. They
are **synthetic**: every file is produced by Gnista's own deterministic demo
generators and written through the project's own writers (seed `7`), not
third-party survey data — regenerate or extend them any time with
`--demo <name> --write <file>`. The UTM-like coordinates on `terrain.copc.laz`
exist to exercise `f64` relative-to-eye rendering.

| File | Points | Notes |
| --- | --- | --- |
| `terrain.copc.laz` | 60 000 | COPC/LAZ round-trip, UTM-like coordinates (~5e5, 4.1e6) |
| `two-scans-1.laz` / `-2.laz` | 30 000 each | overlapping scans for ICP |
| `building.ply` | 40 000 | facade, binary PLY with RGB |
| `vegetation.e57` | 70 000 | multi-return airborne scan |
| `survey.csv` | 5 000 | `X,Y,Z,R,G,B,Intensity,Classification` |

## Building

Requires a Rust toolchain (1.89+) and a Vulkan / Metal / DX12 capable GPU for
the GUI. The headless CLI runs anywhere.

```bash
git clone https://github.com/Aathmaj/gnista
cd gnista
cargo build --release
./target/release/gnista                 # workstation
./target/release/gnista --info scan.laz # headless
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
| Cloud opacity | Properties ▸ *Display* ▸ *Opacity* slider |
| Region growing | Process ▸ *Region growing* |
| Extract slice | Properties ▸ *Cross-section clip box* ▸ *Extract clipped slab* |
| Sequence bar / layout | View ▸ *Sequence bar*, View ▸ *Workspace panes*, View ▸ *Reset workspace layout* |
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
  ops/              filters, normals/RANSAC, region growing, slice extraction,
                    registration, distance, selection, measurement, undo/redo
  job/              background task manager with progress + cancellation
  ui/               scene tree, viewport, properties, console, status bar,
                    sequence playback, persisted dock layout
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
segmentation of synthetic surfaces, slice extraction and multi-slice sweeps,
workspace-layout serialization and corrupt-file fallback, sequence playback,
per-cloud opacity blending (a headless `wgpu` render of two overlapping clouds
is read back and checked for blended pixels), measurement maths,
undo/redo, and round-trips through LAS, LAZ, COPC, PLY, E57 and CSV that go
through the same import/export dispatch the GUI and CLI use. Colours,
intensities, classifications and return numbers are checked point by point,
and deliberately malformed files must return errors, never panic.

## License

Dual-licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. Contributions are accepted under the same terms.
