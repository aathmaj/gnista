//! Octree indexing and spatial queries, exercised through the public API the
//! renderer and the CLI use.

#[path = "common/mod.rs"]
mod common;

use common::{cube, plane};
use pointforge::cloud::{Aabb, Cloud, CloudData};
use pointforge::octree::build::build;
use pointforge::octree::node::FlatNode;
use pointforge::octree::query::{PointCloudView, VisibleChunks, query_box, traverse};
use pointforge::render::camera::Camera;
use pointforge::render::culling::Frustum;
use pointforge::scene::{SceneCloud, index_cloud};

/// Builds the octree plus its chunks for a cloud.
fn build_parts(data: &CloudData, max_points: usize) -> (Vec<FlatNode>, Vec<Vec<u32>>) {
    let built =
        build(data, data.bounds(), max_points, None).expect("a non-empty cloud always builds");
    (built.nodes, built.chunks)
}

/// Points of a cloud as the closure shape `query_box` expects.
fn points_of(data: &CloudData) -> impl Fn(u32) -> [f64; 3] + '_ {
    move |i| data.point(i as usize)
}

#[test]
fn every_point_lands_in_exactly_one_leaf() {
    for n in [1usize, 2, 7, 64, 1_000, 20_000] {
        let data = cube(n, 10.0, 7);
        let (nodes, chunks) = build_parts(&data, 256);
        let mut owner = vec![u32::MAX; n];
        for (id, node) in nodes.iter().enumerate() {
            if node.is_leaf != 1 {
                continue;
            }
            let chunk = &chunks[node.chunk as usize];
            assert_eq!(
                chunk.len() as u32,
                node.point_count,
                "leaf {id} count mismatch at n = {n}"
            );
            for &p in chunk {
                assert_eq!(
                    owner[p as usize],
                    u32::MAX,
                    "point {p} appears twice at n = {n}"
                );
                owner[p as usize] = id as u32;
            }
        }
        assert!(
            owner.iter().all(|&o| o != u32::MAX),
            "{n} points: some points were lost"
        );
    }
}

#[test]
fn leaves_respect_the_point_budget() {
    let data = plane(20_000, 3);
    let (nodes, chunks) = build_parts(&data, 512);
    let leaves: Vec<&FlatNode> = nodes.iter().filter(|n| n.is_leaf == 1).collect();
    assert!(
        leaves.len() > 1,
        "a 20k cloud with 512 points per leaf must split"
    );
    // The builder cannot always hit the target exactly (a leaf may stop
    // splitting when a cell holds identical coordinates), so allow 4x.
    for leaf in leaves {
        assert!(
            leaf.point_count as usize <= 512 * 4,
            "leaf holds {} points",
            leaf.point_count
        );
        assert_eq!(chunks[leaf.chunk as usize].len(), leaf.point_count as usize);
    }
}

#[test]
fn internal_nodes_keep_breadth_first_child_ranges() {
    let data = cube(5_000, 4.0, 11);
    let (nodes, _) = build_parts(&data, 200);
    for (i, node) in nodes.iter().enumerate() {
        if node.is_leaf == 1 {
            continue;
        }
        assert!(node.child_count > 0, "internal node {i} has no children");
        let first = node.first_child as usize;
        let last = first + node.child_count as usize;
        assert!(last <= nodes.len(), "node {i} points past the end");
        for child in &nodes[first..last] {
            assert_eq!(child.level, node.level + 1);
            assert!(child.min[0] >= node.min[0] - 1e-9 && child.max[0] <= node.max[0] + 1e-9);
        }
    }
}

#[test]
fn node_roundtrips_through_its_binary_record() {
    let data = cube(1_000, 3.0, 5);
    let (nodes, _) = build_parts(&data, 128);
    for node in &nodes {
        let mut buf = Vec::new();
        node.write_le(&mut buf);
        assert_eq!(buf.len(), pointforge::octree::node::NODE_RECORD_BYTES);
        let back = FlatNode::read_le(&buf).expect("a record we just wrote must parse");
        assert_eq!(format!("{back:?}"), format!("{node:?}"));
    }
}

#[test]
fn truncated_node_records_are_rejected() {
    let data = cube(64, 1.0, 2);
    let (nodes, _) = build_parts(&data, 8);
    let mut buf = Vec::new();
    nodes[0].write_le(&mut buf);
    for cut in 0..buf.len() {
        assert!(
            FlatNode::read_le(&buf[..cut]).is_none(),
            "a {cut}-byte record must not parse"
        );
    }
}

#[test]
fn box_query_matches_a_brute_force_scan() {
    let data = cube(3_000, 10.0, 17);
    let (nodes, chunks) = build_parts(&data, 200);
    for (lo, hi) in [
        ([1.0; 3], [4.0; 3]),
        ([0.0; 3], [10.0; 3]),
        ([9.0, 9.0, 0.0], [10.0, 10.0, 1.0]),
    ] {
        let query = Aabb::from_min_max(lo, hi);
        let mut got = query_box(&nodes, &chunks, &points_of(&data), &query);
        got.sort_unstable();
        let expected: Vec<u32> = (0..data.len() as u32)
            .filter(|&i| query.contains(&data.point(i as usize)))
            .collect();
        assert_eq!(got, expected, "box {lo:?}..{hi:?}");
    }
}

#[test]
fn box_query_outside_the_cloud_is_empty() {
    let data = cube(500, 2.0, 4);
    let (nodes, chunks) = build_parts(&data, 64);
    let far = Aabb::from_min_max([100.0; 3], [101.0; 3]);
    assert!(query_box(&nodes, &chunks, &points_of(&data), &far).is_empty());
}

#[test]
fn indexing_an_empty_cloud_yields_an_empty_index() {
    let cloud = Cloud::new_in_memory(1, "empty", CloudData::new());
    let index = index_cloud(&cloud, 1_000);
    assert!(index.nodes.is_empty());
    assert_eq!(index.points, 0);
    let scene = SceneCloud::new(cloud);
    assert!(scene.is_empty());
    assert_eq!(scene.preview_points(), 0);
}

/// Camera looking at a box from one of its corners.
fn framing_box(camera: &mut Camera, min: [f64; 3], max: [f64; 3]) {
    camera.frame_box(min, max);
    camera.yaw = 0.9;
    camera.pitch = 0.6;
}

fn frustum_of(camera: &Camera, aspect: f32) -> Frustum {
    let eye = camera.eye();
    let f = camera.forward();
    let u = camera.up();
    let view = pointforge::render::projection::view(
        glam::Vec3::new(eye[0] as f32, eye[1] as f32, eye[2] as f32),
        glam::Vec3::new(f[0] as f32, f[1] as f32, f[2] as f32),
        glam::Vec3::new(u[0] as f32, u[1] as f32, u[2] as f32),
    );
    // Orthographic depth bounds keep every node in front of the eye visible.
    let height = camera.distance as f32 * 2.5;
    let proj =
        pointforge::render::projection::orthographic(height, aspect, -height * 4.0, height * 4.0);
    Frustum::from_view_proj(proj * view)
}

#[test]
fn traversal_selects_every_leaf_of_a_framed_cloud() {
    let cloud = Cloud::new_in_memory(1, "cube", cube(4_000, 10.0, 21));
    let scene = SceneCloud::with_voxel_points(cloud, 200);
    let mut camera = Camera::default();
    framing_box(&mut camera, scene.bounds().min, scene.bounds().max);
    let frustum = frustum_of(&camera, 16.0 / 9.0);
    let mut out = VisibleChunks::default();
    // A tiny point size makes the screen-space error large, so traversal must
    // descend all the way to the leaves.
    let view = PointCloudView {
        point_size: 0.01,
        sse_bias: 0.01,
        point_budget: u64::MAX,
        clip: None,
    };
    traverse(
        &scene.index.nodes,
        &camera,
        &frustum,
        1080.0,
        &view,
        &mut out,
    );
    let leaves = scene.index.leaves() as u64;
    assert_eq!(
        out.chunks.len() as u64,
        leaves,
        "a framed cloud must show every leaf"
    );
    assert_eq!(out.point_count, 4_000);
}

#[test]
fn traversal_respects_the_point_budget() {
    let cloud = Cloud::new_in_memory(1, "cube", cube(4_000, 10.0, 22));
    let scene = SceneCloud::with_voxel_points(cloud, 200);
    let mut camera = Camera::default();
    framing_box(&mut camera, scene.bounds().min, scene.bounds().max);
    let frustum = frustum_of(&camera, 16.0 / 9.0);
    let mut out = VisibleChunks::default();
    let view = PointCloudView {
        point_size: 0.01,
        sse_bias: 0.01,
        point_budget: 500,
        clip: None,
    };
    traverse(
        &scene.index.nodes,
        &camera,
        &frustum,
        1080.0,
        &view,
        &mut out,
    );
    assert!(
        out.point_count <= 500,
        "budget exceeded: {} points",
        out.point_count
    );
}

/// A perspective frustum that matches how the renderer builds its clip box:
/// everything beyond the far plane (and behind the near plane) is culled.
fn perspective_frustum_of(camera: &Camera, aspect: f32) -> Frustum {
    let eye = camera.eye();
    let f = camera.forward();
    let u = camera.up();
    let view = pointforge::render::projection::view(
        glam::Vec3::new(eye[0] as f32, eye[1] as f32, eye[2] as f32),
        glam::Vec3::new(f[0] as f32, f[1] as f32, f[2] as f32),
        glam::Vec3::new(u[0] as f32, u[1] as f32, u[2] as f32),
    );
    let proj = pointforge::render::projection::perspective(
        std::f32::consts::FRAC_PI_3,
        aspect,
        pointforge::render::projection::NEAR,
        camera.distance as f32 * 4.0,
    );
    Frustum::from_view_proj(proj * view)
}

#[test]
fn traversal_culls_nodes_behind_the_camera() {
    let cloud = Cloud::new_in_memory(1, "cube", cube(2_000, 10.0, 23));
    let scene = SceneCloud::with_voxel_points(cloud, 200);
    let mut camera = Camera::default();
    framing_box(&mut camera, scene.bounds().min, scene.bounds().max);
    // Keep the eye where it is but turn it around: the cloud is now behind it.
    let eye = camera.eye();
    let f = camera.forward();
    camera.look_at(
        eye,
        [
            eye[0] - f[0] * 10.0,
            eye[1] - f[1] * 10.0,
            eye[2] - f[2] * 10.0,
        ],
    );
    let frustum = perspective_frustum_of(&camera, 16.0 / 9.0);
    let mut out = VisibleChunks::default();
    traverse(
        &scene.index.nodes,
        &camera,
        &frustum,
        1080.0,
        &PointCloudView::default(),
        &mut out,
    );
    assert_eq!(
        out.point_count, 0,
        "nothing should be drawn when looking away"
    );
}

#[test]
fn traversal_keeps_the_cloud_when_facing_it() {
    let cloud = Cloud::new_in_memory(1, "cube", cube(2_000, 10.0, 26));
    let scene = SceneCloud::with_voxel_points(cloud, 200);
    let mut camera = Camera::default();
    framing_box(&mut camera, scene.bounds().min, scene.bounds().max);
    let frustum = perspective_frustum_of(&camera, 16.0 / 9.0);
    let mut out = VisibleChunks::default();
    traverse(
        &scene.index.nodes,
        &camera,
        &frustum,
        1080.0,
        &PointCloudView::default(),
        &mut out,
    );
    assert!(out.point_count > 0, "a framed cloud must be drawn");
}

#[test]
fn traversal_skips_nodes_outside_the_clipping_box() {
    let cloud = Cloud::new_in_memory(1, "cube", cube(2_000, 10.0, 24));
    let scene = SceneCloud::with_voxel_points(cloud, 200);
    let mut camera = Camera::default();
    framing_box(&mut camera, scene.bounds().min, scene.bounds().max);
    let frustum = frustum_of(&camera, 16.0 / 9.0);
    let mut out = VisibleChunks::default();
    // A clipping box around one corner of the cube keeps only that corner.
    let clip = Aabb::from_min_max([0.0; 3], [1.0; 3]);
    let view = PointCloudView {
        point_size: 0.01,
        sse_bias: 0.01,
        point_budget: u64::MAX,
        clip: Some(clip),
    };
    traverse(
        &scene.index.nodes,
        &camera,
        &frustum,
        1080.0,
        &view,
        &mut out,
    );
    assert!(
        out.point_count > 0,
        "the corner region should still show points"
    );
    assert!(
        out.point_count < 2_000,
        "the clipping box must remove points"
    );
}

#[test]
fn zero_height_viewport_traverses_nothing() {
    let cloud = Cloud::new_in_memory(1, "cube", cube(200, 1.0, 25));
    let scene = SceneCloud::new(cloud);
    let camera = Camera::default();
    let frustum = frustum_of(&camera, 1.0);
    let mut out = VisibleChunks::default();
    traverse(
        &scene.index.nodes,
        &camera,
        &frustum,
        0.0,
        &PointCloudView::default(),
        &mut out,
    );
    assert_eq!(out.point_count, 0);
}

#[test]
fn preview_mode_indexes_a_partial_cloud() {
    // Scans arriving over the network are indexed before they finish.
    let cloud = Cloud::new_in_memory(1, "partial", plane(1_500, 9));
    let mut scene = SceneCloud::preview(cloud);
    assert!(scene.preview);
    assert!(!scene.index.nodes.is_empty());
    scene.drop_fine_levels(1);
    assert!(
        scene
            .index
            .nodes
            .iter()
            .filter(|n| n.is_leaf == 1)
            .all(|n| n.level <= 1)
    );
    // Rebuilding the index after more points arrive clears the preview flag.
    scene.rebuild(200);
    assert!(!scene.preview);
    assert_eq!(scene.index.points, 1_500);
}
