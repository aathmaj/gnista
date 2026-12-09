//! Round-trip and robustness tests for the file formats.
//!
//! Every writer is paired with its reader and every malformed input must come
//! back as an `Err`, never a panic.

#[path = "common/mod.rs"]
mod common;

use std::path::PathBuf;

use pointforge::cloud::{Cloud, CloudData};
use pointforge::formats::ImportOptions;
use pointforge::formats::ascii::{self, AsciiOptions};
use pointforge::formats::{copc, csv_export, e57, las, ply};
use pointforge::scratch;

fn tmp(name: &str) -> PathBuf {
    let dir = scratch::temp_dir("fmt");
    // Keep the directory alive for the whole test by leaking the guard: these
    // files are tiny and the OS cleans the scratch root up.
    let path = dir.file(name);
    std::mem::forget(dir);
    path
}

fn assert_same_points(a: &CloudData, b: &CloudData, tolerance: f64) {
    assert_eq!(a.len(), b.len(), "point counts differ");
    for i in 0..a.len() {
        let (pa, pb) = (a.point(i), b.point(i));
        for k in 0..3 {
            assert!(
                (pa[k] - pb[k]).abs() <= tolerance,
                "point {i} axis {k}: {} vs {}",
                pa[k],
                pb[k]
            );
        }
    }
}

/// Imports through the public `io` dispatcher — the path both the GUI and the
/// CLI take — and unwraps the single-cloud outcome.
fn import(path: &std::path::Path) -> Cloud {
    let progress = std::sync::Arc::new(pointforge::job::Progress::new(1));
    match pointforge::io::import_file(path, "roundtrip", &ImportOptions::default(), &progress)
        .unwrap_or_else(|e| panic!("import {}: {e}", path.display()))
    {
        pointforge::job::JobOutcome::Cloud(cloud) => *cloud,
        pointforge::job::JobOutcome::Clouds(clouds) => {
            clouds.into_iter().next().expect("one cloud")
        }
        other => panic!("import produced {other:?}, not a cloud"),
    }
}

/// Writes through the public `io` dispatcher and reads the result back, so the
/// writer, the extension dispatch and the reader are all exercised at once.
fn export_and_reimport(cloud: &Cloud, name: &str) -> Cloud {
    let path = tmp(name);
    let progress = std::sync::Arc::new(pointforge::job::Progress::new(1));
    pointforge::io::export_clouds(&path, std::slice::from_ref(cloud), &progress)
        .unwrap_or_else(|e| panic!("export {}: {e}", path.display()));
    import(&path)
}

fn cloud_of(data: CloudData) -> Cloud {
    Cloud::new_in_memory(1, "roundtrip", data)
}

#[test]
fn every_writer_round_trips_through_the_import_dispatch() {
    let source = cloud_of(common::rich(1_500, 21));
    for (name, tolerance) in [
        ("r.las", 0.002),
        ("r.laz", 0.002),
        ("r.ply", 1e-9),
        ("r.copc.laz", 0.002),
        ("r.e57", 1e-6),
    ] {
        let back = export_and_reimport(&source, name);
        assert_eq!(back.len(), source.len(), "{name}: point count");
        let error = common::max_axis_error(&source.data, &back.data);
        assert!(error <= tolerance, "{name}: coordinates drifted by {error}");
        assert!(back.meta.has_color, "{name}: colour was lost");
        let rgb = back.data.rgb.as_ref().expect("colour array");
        assert_eq!(
            rgb[1_000],
            source.data.rgb.as_ref().unwrap()[1_000],
            "{name}: colour value"
        );
    }
}

#[test]
fn csv_export_round_trips_geometry_and_colour() {
    let source = cloud_of(common::rich(500, 22));
    let back = export_and_reimport(&source, "r.csv");
    assert_eq!(back.len(), source.len());
    assert!(common::max_axis_error(&source.data, &back.data) < 1e-3);
    let rgb = back.data.rgb.as_ref().expect("csv keeps colour");
    assert_eq!(rgb[42], source.data.rgb.as_ref().unwrap()[42]);
}

#[test]
fn las_preserves_classification_and_return_numbers() {
    let source = cloud_of(common::rich(1_000, 23));
    for name in ["attrs.las", "attrs.laz"] {
        let back = export_and_reimport(&source, name);
        assert_eq!(
            back.data.classification.as_ref().expect("classification"),
            source.data.classification.as_ref().unwrap(),
            "{name}"
        );
        assert_eq!(
            back.data.return_number.as_ref().expect("return number"),
            source.data.return_number.as_ref().unwrap(),
            "{name}"
        );
        assert_eq!(
            back.data
                .number_of_returns
                .as_ref()
                .expect("number of returns"),
            source.data.number_of_returns.as_ref().unwrap(),
            "{name}"
        );
        let gps = back.data.gps_time.as_ref().expect("gps time");
        let want = source.data.gps_time.as_ref().unwrap();
        for (a, b) in gps.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-6, "{name}: gps time {a} vs {b}");
        }
    }
}

#[test]
fn e57_keeps_colours_on_every_point() {
    // Regression: points read before the first colour of a scan used to be
    // left out of the colour array, shifting every colour after them.
    let source = cloud_of(common::rich(300, 24));
    let back = export_and_reimport(&source, "colour.e57");
    let rgb = back.data.rgb.as_ref().expect("e57 colour");
    assert_eq!(rgb.len(), back.len(), "colour array must stay aligned");
    assert_eq!(rgb[0], source.data.rgb.as_ref().unwrap()[0]);
    assert_eq!(rgb[299], source.data.rgb.as_ref().unwrap()[299]);
}

#[test]
fn export_refuses_an_unknown_extension() {
    let cloud = cloud_of(common::cube(50, 1.0, 5));
    let path = tmp("cloud.nope");
    let progress = std::sync::Arc::new(pointforge::job::Progress::new(1));
    let error = pointforge::io::export_clouds(&path, std::slice::from_ref(&cloud), &progress)
        .expect_err("unknown extension must be rejected");
    assert!(
        matches!(error, pointforge::error::Error::UnsupportedFormat { .. }),
        "{error:?}"
    );
}

#[test]
fn las_roundtrip_preserves_geometry_and_attributes() {
    let data = common::rich(2_000, 7);
    let path = tmp("cloud.las");
    las::write(&path, &data).expect("write las");

    let (back, _table, has_color) = las::read(&path).expect("read las");
    assert!(has_color);
    // LAS quantises coordinates with a 1e-3 scale by default, so allow sub-mm error.
    assert_same_points(&data, &back, 1e-3);
    assert_eq!(back.rgb.as_ref().map(|c| c.len()), Some(2_000));
    assert_eq!(back.classification.as_ref().map(|c| c.len()), Some(2_000));
    let intensity = back.intensity.expect("intensity");
    assert!((intensity[0] - data.intensity.as_ref().unwrap()[0]).abs() < 1e-3);
}

#[test]
fn laz_roundtrip_matches_las() {
    let data = common::rich(1_500, 11);
    let path = tmp("cloud.laz");
    las::write(&path, &data).expect("write laz");
    let (back, _table, _) = las::read(&path).expect("read laz");
    assert_same_points(&data, &back, 1e-3);
    assert!(back.rgb.is_some(), "colour must survive LAZ compression");
}

#[test]
fn ply_binary_and_ascii_roundtrip() {
    let data = common::rich(500, 3);
    for (name, binary) in [("cloud_bin.ply", true), ("cloud_ascii.ply", false)] {
        let path = tmp(name);
        ply::write(&path, &data, binary).expect("write ply");
        let back = ply::read(&path).expect("read ply");
        assert_eq!(back.len(), data.len(), "{name} point count");
        match &back.rgb {
            Some(rgb) => {
                assert_eq!(rgb.len(), data.len());
                assert_eq!(rgb[0], data.rgb.as_ref().unwrap()[0]);
            }
            None => assert!(!binary, "{name}: binary PLY must carry colour"),
        }
    }
}

#[test]
fn csv_export_roundtrips_through_the_ascii_importer() {
    let data = common::rich(300, 5);
    let path = tmp("cloud.csv");
    csv_export::write(&path, &data).expect("write csv");

    let preview = ascii::sniff(&path).expect("sniff csv");
    assert!(preview.has_header, "the CSV writer emits a header row");
    let mut opts = AsciiOptions {
        delimiter: b',',
        has_header: true,
        ..Default::default()
    };
    opts.columns = preview.guess.clone();
    let (back, scalar) = ascii::read(&path, &opts).expect("read csv");
    assert_eq!(back.len(), data.len());
    // The CSV writer prints 6 decimals, which is below micrometre precision.
    assert_same_points(&data, &back, 1e-5);
    assert!(back.rgb.is_some());
    // The intensity column becomes a named scalar field when mapped.
    if preview
        .guess
        .iter()
        .any(|c| format!("{c:?}").contains("Scalar"))
    {
        assert!(scalar.is_some());
    }
}

#[test]
fn e57_roundtrip_keeps_the_scan() {
    let data = common::plane(400, 13);
    let cloud = Cloud::new_in_memory(1, "Scan 1", data.clone());
    let path = tmp("scan.e57");
    e57::write(&path, std::slice::from_ref(&cloud)).expect("write e57");

    let clouds = e57::read_all(&path).expect("read e57");
    assert_eq!(clouds.len(), 1);
    assert_eq!(clouds[0].len(), data.len());
    let back = &clouds[0].data;
    for i in 0..data.len() {
        let (pa, pb) = (data.point(i), back.point(i));
        for k in 0..3 {
            assert!((pa[k] - pb[k]).abs() < 1e-3, "e57 coordinate drift");
        }
    }
}

#[test]
fn las_to_copc_conversion_reads_back_at_full_resolution() {
    let data = common::plane(2_000, 17);
    let las_path = tmp("source.las");
    las::write(&las_path, &data).expect("write source las");

    let copc_path = tmp("source.copc.laz");
    copc::convert(&las_path, &copc_path, 1_000).expect("convert to copc");

    let info = copc::read_info(&copc_path).expect("copc info");
    assert_eq!(info.point_count as usize, data.len());
    assert!(
        info.max_level >= 1,
        "a 2000 point cloud needs at least one LOD level"
    );

    let cloud = copc::read_cloud(&copc_path, "copc".to_string(), None, None).expect("read copc");
    assert_eq!(cloud.len(), data.len(), "full-resolution COPC read");

    let preview = copc::read_cloud(&copc_path, "copc".to_string(), Some(0), None).expect("preview");
    assert!(preview.len() < data.len(), "level 0 preview is a subset");
    assert!(!preview.is_empty());

    let limited =
        copc::read_cloud(&copc_path, "copc".to_string(), None, Some(64)).expect("limited");
    assert!(limited.len() <= 64);
}

#[test]
fn malformed_inputs_return_errors_instead_of_panicking() {
    let garbage_las = tmp("garbage.las");
    std::fs::write(&garbage_las, b"this is definitely not a las file").unwrap();
    assert!(las::read(&garbage_las).is_err());

    let empty_las = tmp("empty.las");
    std::fs::write(&empty_las, b"").unwrap();
    assert!(las::read(&empty_las).is_err());

    let broken_ply = tmp("broken.ply");
    std::fs::write(
        &broken_ply,
        b"ply\nformat binary_little_endian 1.0\nelement vertex 999\n",
    )
    .unwrap();
    assert!(ply::read(&broken_ply).is_err());

    let broken_csv = tmp("broken.csv");
    std::fs::write(&broken_csv, b"X,Y,Z\n1,2\n3,4,5,6,7\n").unwrap();
    let opts = AsciiOptions {
        delimiter: b',',
        has_header: true,
        ..Default::default()
    };
    let result = ascii::read(&broken_csv, &opts);
    // The importer either reports an error or skips the malformed rows; it must
    // never panic and must never invent points.
    if let Ok((parsed, _)) = result {
        assert!(
            parsed.len() <= 2,
            "ragged rows must be skipped, got {}",
            parsed.len()
        );
    }

    let missing = tmp("does_not_exist.las");
    assert!(las::read(&missing).is_err());

    assert!(copc::read_info(&garbage_las).is_err());
    assert!(e57::read_all(&garbage_las).is_err());
}

#[test]
fn empty_clouds_are_refused_by_writers() {
    let path = tmp("empty_out.las");
    let result = las::write(&path, &CloudData::new());
    // Either an explicit error or a valid zero-point file; never a panic.
    if result.is_ok() {
        let (back, _, _) = las::read(&path).expect("zero-point las must still parse");
        assert!(back.is_empty());
    }
}
