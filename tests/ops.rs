//! Processing, measurement and history tests.

#[path = "common/mod.rs"]
mod common;

use gnista::cloud::{Cloud, CloudData, DbTree, RenderColorSpec};
use gnista::job::Progress;
use gnista::ops::distance::{c2c_distances, density, roughness};
use gnista::ops::filters::{
    radius_outlier_filter, random_subsample, sor_filter, spatial_subsample, voxel_subsample,
};
use gnista::ops::history::{AddCloud, History};
use gnista::ops::measure::{Angle, Polyline, Segment};
use gnista::ops::normals::{NormalOptions, estimate_normals, ransac_planes};
use gnista::ops::region_grow::{self, RegionGrowOptions, region_grow};
use gnista::ops::registration::{Transform, icp};
use gnista::ops::selection;
use gnista::ops::slice::{SliceAxis, SliceBox, extract_slice, multi_slice, slice_cloud};

fn progress() -> std::sync::Arc<Progress> {
    Progress::new(100)
}

fn with_offset(mut data: CloudData, offset: [f64; 3]) -> CloudData {
    for i in 0..data.len() {
        data.x[i] += offset[0];
        data.y[i] += offset[1];
        data.z[i] += offset[2];
    }
    data
}

#[test]
fn voxel_subsample_keeps_one_point_per_cell() {
    let data = common::plane(10_000, 1);
    let keep = voxel_subsample(&data, 1.0, &progress()).expect("voxel");
    assert!(!keep.is_empty());
    assert!(
        keep.len() < data.len(),
        "1 m voxels must decimate 20 m of cloud"
    );
    // No two kept points may share a voxel.
    let mut cells: std::collections::HashSet<(i64, i64, i64)> = std::collections::HashSet::new();
    for &i in &keep {
        let p = data.point(i as usize);
        let key = (
            (p[0] / 1.0).floor() as i64,
            (p[1] / 1.0).floor() as i64,
            (p[2] / 1.0).floor() as i64,
        );
        assert!(cells.insert(key), "two points kept in the same voxel");
    }
}

#[test]
fn spatial_and_random_subsamples_respect_their_parameters() {
    let data = common::plane(5_000, 2);
    let spatial = spatial_subsample(&data, 0.5, &progress()).expect("spatial");
    assert!(spatial.len() < data.len());

    let random = random_subsample(&data, 0.25, 42, &progress()).expect("random");
    let expected = 1_250.0;
    assert!(
        (random.len() as f64 - expected).abs() < expected * 0.1,
        "got {}",
        random.len()
    );
}

#[test]
fn subsampling_rejects_impossible_parameters() {
    let data = common::plane(100, 3);
    assert!(voxel_subsample(&data, 0.0, &progress()).is_err());
    assert!(spatial_subsample(&data, -1.0, &progress()).is_err());
    assert!(random_subsample(&data, 0.0, 1, &progress()).is_err());
    assert!(voxel_subsample(&CloudData::new(), 1.0, &progress()).is_err());
}

#[test]
fn statistical_outlier_removal_drops_far_fliers() {
    let mut data = common::plane(4_000, 4);
    let fliers = [
        [500_000.0, 4_100_000.0, 500.0],
        [500_010.0, 4_100_010.0, 400.0],
        [499_990.0, 4_099_990.0, 600.0],
    ];
    for f in fliers {
        data.push_point(f);
    }
    data.ensure_aligned();
    let keep = sor_filter(&data, 12, 2.5, 0.5, &progress()).expect("sor");
    assert!(keep.len() >= 3_900, "SOR removed too much: {}", keep.len());
    for flier in 4_000..data.len() {
        assert!(
            !keep.contains(&(flier as u32)),
            "flier {flier} survived SOR"
        );
    }
}

#[test]
fn radius_outlier_removal_drops_isolated_points() {
    let mut data = common::plane(4_000, 6);
    data.push_point([500_123.0, 4_100_456.0, 90.0]);
    let lone = data.len() - 1;
    let keep = radius_outlier_filter(&data, 1.0, 3, &progress()).expect("ror");
    assert!(
        !keep.contains(&(lone as u32)),
        "the isolated point must be removed"
    );
    assert!(keep.len() > 3_800);
}

#[test]
fn pca_normals_of_a_tilted_plane_point_along_its_normal() {
    let data = common::plane(3_000, 7);
    let opts = NormalOptions {
        k: 16,
        radius: 1.5,
        orient_towards: Some([500_000.0, 4_100_000.0, 200.0]),
    };
    let normals = estimate_normals(&data, &opts, &progress()).expect("normals");
    assert_eq!(normals.normals.len(), data.len());
    // The synthetic plane is z = 0.5x - 0.25y, so the normal is (-0.5, 0.25, 1)/|.|
    let expect = [-0.5f64, 0.25, 1.0];
    let len = (expect[0] * expect[0] + expect[1] * expect[1] + expect[2] * expect[2]).sqrt();
    let valid: Vec<usize> = (0..normals.valid.len())
        .filter(|i| normals.valid[*i] == 1)
        .collect();
    assert!(valid.len() > data.len() / 2, "too few valid normals");
    let mut agree = 0;
    for &i in &valid {
        let n = normals.normals[i];
        let dot =
            (n[0] as f64 * expect[0] + n[1] as f64 * expect[1] + n[2] as f64 * expect[2]) / len;
        if dot.abs() > 0.95 {
            agree += 1;
        }
    }
    assert!(
        agree as f64 > valid.len() as f64 * 0.9,
        "{agree}/{} normals agree",
        valid.len()
    );
}

#[test]
fn ransac_finds_the_dominant_plane() {
    let data = common::plane(5_000, 8);
    let planes = ransac_planes(&data, 0.05, 200, 0.3, 3, 9, &progress()).expect("ransac");
    assert!(!planes.is_empty());
    let (plane, inliers) = &planes[0];
    assert!(
        inliers.len() > data.len() * 9 / 10,
        "only {} inliers",
        inliers.len()
    );
    assert!(
        (plane.normal[2].abs() - 0.87).abs() < 0.1,
        "normal {:#?}",
        plane.normal
    );
}

#[test]
fn cloud_to_cloud_distance_measures_a_known_offset() {
    let a = common::plane(2_000, 10);
    let b = with_offset(a.clone(), [0.0, 0.0, 0.5]);
    let (distances, stats) = c2c_distances(&a, &b, 1.0, &progress()).expect("c2c");
    assert_eq!(distances.len(), a.len());
    // With ~0.3 m point spacing the nearest neighbour is the shifted twin.
    assert!((stats.mean - 0.5).abs() < 0.05, "mean {}", stats.mean);
    assert!(stats.max < 1.0);
    assert!(roughness(&a, 8, 1.0, &progress()).is_ok());
    let dens = density(&a, 1.0, &progress()).expect("density");
    assert_eq!(dens.len(), a.len());
    assert!(dens.iter().all(|d| d.is_finite() && *d > 0.0));
}

#[test]
fn icp_recovers_a_small_translation() {
    let reference = common::plane(3_000, 11);
    // Point-to-plane ICP cannot slide along a plane, so translate along the
    // surface normal: the direction a real scan-to-scan offset would show.
    let normal: [f64; 3] = [-0.5, 0.25, 1.0];
    let len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    let offset = [
        normal[0] / len * 0.3,
        normal[1] / len * 0.3,
        normal[2] / len * 0.3,
    ];
    let moved = with_offset(reference.clone(), offset);
    let report = icp(
        &moved,
        &reference,
        30,
        1e-7,
        Transform::default(),
        &progress(),
        3_000,
        false,
    )
    .expect("icp");
    assert!(
        report.rms_after <= report.rms_before,
        "ICP made things worse"
    );
    assert!(report.rms_after < 0.02, "RMS {} too high", report.rms_after);
    assert!(report.pairs > 1_000, "only {} pairs", report.pairs);
    let residual = report.transform.apply(offset);
    let error = ((residual[0]).powi(2) + (residual[1]).powi(2) + (residual[2]).powi(2)).sqrt();
    assert!(error < 0.1, "transform leaves {error} m of the offset");
}

#[test]
fn icp_reports_an_error_for_disjoint_clouds() {
    let a = common::plane(200, 12);
    let b = with_offset(common::plane(200, 13), [1_000.0, 0.0, 0.0]);
    let result = icp(
        &a,
        &b,
        5,
        1e-6,
        Transform::default(),
        &progress(),
        200,
        false,
    );
    assert!(
        result.is_err(),
        "a hopeless seed must be reported, not silently accepted"
    );
}

#[test]
fn measurements_report_distances_angles_and_lengths() {
    let segment = Segment::new([0.0, 0.0, 0.0], [3.0, 4.0, 0.0]);
    assert!((segment.length - 5.0).abs() < 1e-9);
    assert!((segment.dx - 3.0).abs() < 1e-9 && segment.dy.abs() - 4.0 < 1e-9);
    assert!(segment.summary().contains("5.000000"));

    let angle = Angle::new([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    assert!((angle.degrees - 90.0).abs() < 1e-9);

    let mut line = Polyline::default();
    for p in [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 2.0, 0.0]] {
        line.push(p);
    }
    assert!((line.length() - 3.0).abs() < 1e-9);
    line.pop();
    assert!((line.length() - 1.0).abs() < 1e-9);
}

#[test]
fn selection_splits_deletes_and_reclassifies() {
    let data = common::plane(1_000, 14);
    let cloud = Cloud::new_in_memory(1, "sel", data);
    let indices: Vec<u32> = (0..200).collect();

    let (inside, outside) = selection::split(&cloud, &indices);
    assert_eq!(inside.len(), 200);
    assert_eq!(outside.len(), 800);

    let mut copy = cloud.clone();
    selection::assign_class(&mut copy, &indices, 6);
    let classes = copy.data.classification.as_ref().expect("class column");
    assert_eq!(classes[0], 6);
    assert_eq!(classes[200], 1, "unselected points stay Unclassified");

    let mut copy = cloud;
    selection::delete_points(&mut copy, &indices);
    assert_eq!(copy.len(), 800);
}

#[test]
fn undo_redo_roundtrips_the_database_tree() {
    let cloud = Cloud::new_in_memory(7, "added", common::plane(100, 15));
    let mut tree = DbTree::default();
    let mut history = History::new(32);

    // The app applies the change first and then records it, so undo has
    // something to reverse.
    tree.push_cloud(cloud.clone(), RenderColorSpec::default());
    history.push(Box::new(AddCloud::new(cloud, RenderColorSpec::default())));
    assert_eq!(tree.iter_clouds().len(), 1);
    assert_eq!(tree.total_points(), 100);

    history.undo(&mut tree).expect("undo");
    assert!(tree.iter_clouds().is_empty());
    assert!(history.can_redo());

    history.redo(&mut tree).expect("redo again");
    assert_eq!(tree.iter_clouds().len(), 1);
    assert_eq!(tree.iter_clouds()[0].meta.name, "added");
}

/// A dense lattice over `[-10, 10]^2` mapped through `map`; every surface is
/// sampled with the same point count so cluster sizes stay comparable.
fn lattice(n: usize, map: impl Fn(f64, f64) -> [f64; 3]) -> CloudData {
    let mut data = CloudData::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            let u = -10.0 + 20.0 * i as f64 / (n - 1) as f64;
            let v = -10.0 + 20.0 * j as f64 / (n - 1) as f64;
            data.push_point(map(u, v));
        }
    }
    data.ensure_aligned();
    data
}

#[test]
fn region_growing_separates_a_floor_from_a_wall() {
    // A horizontal floor crossed by a vertical wall along `y = 4100000`;
    // both surfaces touch, so only the normal angle can split them.
    let mut data = lattice(40, |x, y| [500_000.0 + x, 4_100_000.0 + y, 120.0]);
    data.append(&lattice(40, |x, z| [500_000.0 + x, 4_100_000.0, 110.0 + z]));
    let result = region_grow(&data, &RegionGrowOptions::default(), &progress()).expect("grow");

    assert!(result.cluster_count >= 2, "clusters: {:?}", result.sizes);
    let floor = result.labels[0];
    let wall = result.labels[1600];
    assert_ne!(floor, region_grow::UNASSIGNED);
    assert_ne!(wall, region_grow::UNASSIGNED);
    assert_ne!(floor, wall, "the 90 degree crease must split the surfaces");

    let assigned: usize = result.sizes.iter().sum();
    assert!(
        assigned * 10 >= 1600 * 9,
        "assigned {assigned} of 1600 points, clusters: {:?}",
        result.sizes
    );
    let clusters = result.clusters();
    assert_eq!(clusters[0].1.len(), result.sizes[clusters[0].0 as usize]);
}

#[test]
fn region_growing_drops_clusters_below_min_points() {
    let mut data = lattice(40, |x, y| [x, y, 0.0]);
    data.append(&lattice(5, |x, y| [100.0 + 0.1 * x, y, 0.0]));
    let opts = RegionGrowOptions {
        min_cluster_size: 50,
        ..Default::default()
    };
    let result = region_grow(&data, &opts, &progress()).expect("grow");

    assert_eq!(result.cluster_count, 1, "clusters: {:?}", result.sizes);
    assert_eq!(result.sizes[0], 1600);
    assert!(
        result.labels[1600..]
            .iter()
            .all(|l| *l == region_grow::UNASSIGNED)
    );
}

#[test]
fn region_growing_rejects_empty_clouds() {
    let opts = RegionGrowOptions::default();
    assert!(region_grow(&CloudData::new(), &opts, &progress()).is_err());
}

#[test]
fn slice_extraction_keeps_only_the_clipped_slab() {
    // A 20 x 20 floor slab in the XY plane with heights spelling out the
    // column index, so a Z band is easy to predict.
    let data = lattice(20, |x, y| [x, y, (x + 10.0) * 0.5]);
    let slice = SliceBox::new([-10.0, -10.0, 2.0], [10.0, 10.0, 3.0]);
    let keep = extract_slice(&data, &slice, &progress()).expect("slice");

    assert!(!keep.is_empty());
    for &i in &keep {
        let p = data.point(i as usize);
        assert!(slice.contains(&p), "{p:?} escaped the clip box");
        assert!(p[2] >= 2.0 && p[2] <= 3.0);
    }
    assert!(keep.len() < data.len(), "the clip box kept everything");
}

#[test]
fn multi_slice_covers_every_point_once_and_names_each_slab() {
    let data = lattice(12, |x, y| [x, y, y]);
    let slabs = multi_slice(&data, SliceAxis::Y, 5.0, 5.0, &progress()).expect("slices");

    assert!(slabs.len() >= 4, "slabs: {}", slabs.len());
    let total: usize = slabs.iter().map(|s| s.indices.len()).sum();
    assert_eq!(total, data.len(), "every point belongs to exactly one slab");
    for slab in &slabs {
        assert!(!slab.is_empty());
        assert!(slab.max > slab.min);
        let parent = Cloud::new_in_memory(1, "floor", data.clone());
        let child = slice_cloud(&parent, slab, format!("band {:.1}", slab.min));
        assert_eq!(child.len(), slab.indices.len());
        assert!(child.scalar_fields.is_empty());
    }
}

#[test]
fn multi_slice_rejects_bad_parameters() {
    let data = lattice(8, |x, y| [x, y, 0.0]);
    assert!(multi_slice(&data, SliceAxis::X, 0.0, 1.0, &progress()).is_err());
    assert!(multi_slice(&data, SliceAxis::X, 1.0, -1.0, &progress()).is_err());
    assert!(multi_slice(&data, SliceAxis::X, 1e-6, 1.0, &progress()).is_err());
}

#[test]
fn euclidean_clustering_splits_separated_components() {
    let mut data = lattice(6, |x, y| [x, y, 0.0]);
    data.append(&lattice(6, |x, y| [100.0 + x, y, 0.0]));
    let opts = gnista::ops::cluster::ClusterOptions {
        radius: 5.0,
        min_cluster_size: 10,
    };
    let result =
        gnista::ops::cluster::euclidean_cluster(&data, &opts, &progress()).expect("cluster");
    assert_eq!(result.cluster_count, 2);
    assert_eq!(result.sizes, vec![36, 36]);
}

#[test]
fn ground_filter_separates_ground_and_roof() {
    let mut data = lattice(10, |x, y| [x, y, 0.0]);
    data.append(&lattice(4, |x, y| [x * 0.2, y * 0.2, 6.0]));
    let opts = gnista::ops::ground::GroundFilterOptions {
        grid_size: 2.5,
        max_height_diff: 0.5,
        slope_threshold: 0.3,
    };
    let result = gnista::ops::ground::classify_ground(&data, &opts, &progress()).expect("ground");
    assert_eq!(result.ground_count, 100);
    assert_eq!(result.non_ground_count, 16);
}
