//! Configurable ASCII import (CSV, TSV, XYZ and generic delimited text).
//!
//! The dialog inspects a file first ([`sniff`]), guesses the delimiter and
//! header row, and proposes a column mapping. Imports then stream the file with
//! the chosen mapping, so a 50M line `.xyz` never has to be materialised twice.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::cloud::{Cloud, CloudData, ScalarField};
use crate::error::{Error, Result};

/// What a single column means.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsciiColumn {
    X,
    Y,
    Z,
    R,
    G,
    B,
    Intensity,
    Scalar,
    Classification,
    /// A point attribute stored by PointForge but not mapped to one of the
    /// roles above (return number, GPS time, a lone colour channel).
    Attribute,
    Ignore,
}

impl AsciiColumn {
    pub const ALL: [AsciiColumn; 11] = [
        AsciiColumn::X,
        AsciiColumn::Y,
        AsciiColumn::Z,
        AsciiColumn::R,
        AsciiColumn::G,
        AsciiColumn::B,
        AsciiColumn::Intensity,
        AsciiColumn::Scalar,
        AsciiColumn::Classification,
        AsciiColumn::Attribute,
        AsciiColumn::Ignore,
    ];

    pub fn label(self) -> &'static str {
        match self {
            AsciiColumn::X => "X",
            AsciiColumn::Y => "Y",
            AsciiColumn::Z => "Z",
            AsciiColumn::R => "Red",
            AsciiColumn::G => "Green",
            AsciiColumn::B => "Blue",
            AsciiColumn::Intensity => "Intensity",
            AsciiColumn::Scalar => "Scalar",
            // A plain attribute slot: kept by the importer, never exposed as
            // a scalar field or a colour.
            AsciiColumn::Attribute => "Attribute",
            AsciiColumn::Classification => "Class",
            AsciiColumn::Ignore => "Ignore",
        }
    }
}

/// Everything the importer needs to know about the text layout.
#[derive(Clone, Debug)]
pub struct AsciiOptions {
    pub delimiter: u8,
    /// Whether the first line is a header row.
    pub has_header: bool,
    /// One entry per column in the file.
    pub columns: Vec<AsciiColumn>,
    /// Name given to the imported scalar field.
    pub scalar_name: String,
    /// Treat RGB values in `[0, 1]` as floats.
    pub float_colors: bool,
    /// Stop after this many points (used by previews).
    pub limit: Option<usize>,
}

impl Default for AsciiOptions {
    fn default() -> Self {
        Self {
            delimiter: b" "[0],
            has_header: false,
            columns: vec![AsciiColumn::X, AsciiColumn::Y, AsciiColumn::Z],
            scalar_name: "Scalar".to_string(),
            float_colors: false,
            limit: None,
        }
    }
}

/// What was found in the head of a text file, used by the import dialog.
#[derive(Clone, Debug, Default)]
pub struct AsciiPreview {
    pub columns: usize,
    pub has_header: bool,
    pub header: Option<Vec<String>>,
    pub sample: Vec<Vec<String>>,
    pub delimiter: u8,
    /// Best-guess mapping for the detected column count.
    pub guess: Vec<AsciiColumn>,
    pub total_lines_hint: Option<usize>,
}

fn split(line: &str, delim: u8) -> Vec<&str> {
    if delim == b" "[0] {
        line.split_whitespace().collect()
    } else {
        line.split(delim as char).map(|s| s.trim()).collect()
    }
}

fn parse_f64(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Guesses the delimiter from the first non-empty line.
fn guess_delimiter(line: &str) -> u8 {
    let candidates: [u8; 4] = [b","[0], b";"[0], b"\t"[0], b" "[0]];
    let mut best = b" "[0];
    let mut best_hits = 0usize;
    for d in candidates {
        let hits = if d == b" "[0] {
            line.split_whitespace().count().saturating_sub(1)
        } else {
            line.matches(d as char).count()
        };
        if hits > best_hits {
            best_hits = hits;
            best = d;
        }
    }
    best
}

/// Suggests a mapping for `n` columns.
fn default_mapping(n: usize) -> Vec<AsciiColumn> {
    let mut out = vec![AsciiColumn::Ignore; n];
    if n >= 3 {
        out[0] = AsciiColumn::X;
        out[1] = AsciiColumn::Y;
        out[2] = AsciiColumn::Z;
    }
    match n {
        4 => out[3] = AsciiColumn::Intensity,
        6 => {
            out[3] = AsciiColumn::R;
            out[4] = AsciiColumn::G;
            out[5] = AsciiColumn::B;
        }
        7 => {
            out[3] = AsciiColumn::R;
            out[4] = AsciiColumn::G;
            out[5] = AsciiColumn::B;
            out[6] = AsciiColumn::Intensity;
        }
        // Any other layout: intensity first, then the CSV export column
        // order (Intensity, Classification), then everything else as plain
        // attributes. This keeps every column of a PointForge CSV export in
        // the right place when the header cannot be read.
        _ => {
            for (slot, column) in out.iter_mut().skip(3).enumerate() {
                *column = match slot {
                    0 => AsciiColumn::Intensity,
                    1 => AsciiColumn::Classification,
                    _ => AsciiColumn::Attribute,
                };
            }
        }
    }
    out
}

/// Maps header names such as `X` / `red` / `Intensity` onto columns. Names that
/// are not recognised stay [`AsciiColumn::Ignore`], so the user can fix them in
/// the import dialog.
fn mapping_from_header(names: &[String]) -> Vec<AsciiColumn> {
    names
        .iter()
        .map(|raw| {
            let name = raw.trim().trim_matches('"').to_ascii_lowercase();
            match name.as_str() {
                "x" | "east" | "easting" | "lon" | "longitude" => AsciiColumn::X,
                "y" | "north" | "northing" | "lat" | "latitude" => AsciiColumn::Y,
                "z" | "elev" | "elevation" | "height" | "alt" | "altitude" => AsciiColumn::Z,
                "r" | "red" => AsciiColumn::R,
                "g" | "green" => AsciiColumn::G,
                "b" | "blue" => AsciiColumn::B,
                "i" | "intensity" | "reflectance" => AsciiColumn::Intensity,
                "c" | "class" | "classification" => AsciiColumn::Classification,
                "return" | "return number" | "return_number" | "number of returns"
                | "number_of_returns" => AsciiColumn::Attribute,
                "scalar" | "value" | "gpstime" | "gps" | "time" => AsciiColumn::Scalar,
                _ => AsciiColumn::Ignore,
            }
        })
        .collect()
}

/// Reads the head of a text file to drive the import dialog.
pub fn sniff(path: &Path) -> Result<AsciiPreview> {
    let file = File::open(path).map_err(|e| Error::io(path.to_path_buf(), e))?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let mut preview = AsciiPreview::default();
    preview.delimiter = b" "[0];
    // The sample may end before any data row is seen (header-only previews),
    // so the delimiter is guessed from the same lines the sample shows.
    let mut guessed = false;
    let mut seen_any = false;
    while preview.sample.len() < 20 {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| Error::io(path.to_path_buf(), e))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("#") || trimmed.starts_with("//") {
            continue;
        }

        if !seen_any && !guessed {
            preview.delimiter = guess_delimiter(trimmed);
            guessed = true;
        }
        let fields: Vec<String> = split(trimmed, preview.delimiter)
            .into_iter()
            .map(|s| s.to_string())
            .collect();
        if fields.is_empty() {
            continue;
        }
        if !seen_any {
            seen_any = true;
            preview.columns = fields.len();
            let numeric = fields.iter().filter(|f| parse_f64(f).is_some()).count();
            if numeric == 0 {
                preview.has_header = true;
                preview.header = Some(fields);
                continue;
            }
        }
        let mut fields = fields;
        fields.resize(preview.columns, String::new());
        preview.sample.push(fields);
    }
    preview.guess = match &preview.header {
        // Header names beat a positional guess, but only when they name X/Y/Z.
        Some(names) if preview.columns >= 3 => {
            let mut guess = mapping_from_header(names);
            guess.resize(preview.columns, AsciiColumn::Ignore);
            let xyz = [AsciiColumn::X, AsciiColumn::Y, AsciiColumn::Z]
                .iter()
                .all(|wanted| guess.contains(wanted));
            if xyz {
                guess
            } else {
                default_mapping(preview.columns)
            }
        }
        _ => default_mapping(preview.columns),
    };
    if preview.columns == 0 {
        return Err(Error::Csv(format!(
            "{} contains no data rows",
            path.display()
        )));
    }
    if let Ok(meta) = std::fs::metadata(path) {
        let avg_line = (preview
            .sample
            .iter()
            .map(|r| r.join(" ").len() + 1)
            .sum::<usize>()
            / preview.sample.len().max(1))
        .max(1);
        preview.total_lines_hint = Some((meta.len() as usize / avg_line).max(1));
    }
    Ok(preview)
}

/// Streams a text file into a fresh [`Cloud`].
pub fn read_cloud(path: &Path, name: String, opts: &AsciiOptions) -> Result<Cloud> {
    let (data, scalar) = read(path, opts)?;
    let mut cloud = Cloud::new_in_memory(0, name, data);
    cloud.meta.has_color = cloud.data.rgb.is_some();
    cloud.meta.source_path = Some(path.to_path_buf());
    if let Some(field) = scalar {
        cloud.scalar_fields.push(field);
    }
    Ok(cloud)
}

/// Streams a text file into [`CloudData`] plus an optional scalar field.
pub fn read(path: &Path, opts: &AsciiOptions) -> Result<(CloudData, Option<ScalarField>)> {
    let file = File::open(path).map_err(|e| Error::io(path.to_path_buf(), e))?;
    let reader = BufReader::with_capacity(1 << 20, file);
    let cols = &opts.columns;
    let find = |c: AsciiColumn| cols.iter().position(|x| *x == c);
    let (Some(ix), Some(iy), Some(iz)) = (
        find(AsciiColumn::X),
        find(AsciiColumn::Y),
        find(AsciiColumn::Z),
    ) else {
        return Err(Error::invalid("ASCII import needs X, Y and Z columns"));
    };
    let ir = find(AsciiColumn::R);
    let ig = find(AsciiColumn::G);
    let ib = find(AsciiColumn::B);
    let has_color = ir.is_some() && ig.is_some() && ib.is_some();
    let ii = find(AsciiColumn::Intensity);
    let isc = find(AsciiColumn::Scalar);
    let icl = find(AsciiColumn::Classification);
    let max_col = cols.len().saturating_sub(1);

    let mut data = CloudData::new();
    let mut intensities: Vec<f32> = Vec::new();
    let mut scalars: Vec<f32> = Vec::new();
    let mut classes: Vec<u8> = Vec::new();
    let mut colors: Vec<[u8; 3]> = Vec::new();

    let mut skipped_header = !opts.has_header;
    let mut line = String::new();
    let mut bad_rows = 0u64;
    let mut buf = BufReader::new(reader);
    loop {
        line.clear();
        let n = buf
            .read_line(&mut line)
            .map_err(|e| Error::io(path.to_path_buf(), e))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("#") || trimmed.starts_with("//") {
            continue;
        }
        if !skipped_header {
            skipped_header = true;
            continue;
        }
        if let Some(limit) = opts.limit
            && data.len() >= limit
        {
            break;
        }
        let fields = split(trimmed, opts.delimiter);
        if fields.len() <= max_col {
            bad_rows += 1;
            continue;
        }
        let (Some(x), Some(y), Some(z)) = (
            parse_f64(fields[ix]),
            parse_f64(fields[iy]),
            parse_f64(fields[iz]),
        ) else {
            bad_rows += 1;
            continue;
        };
        data.push_point([x, y, z]);
        if has_color {
            let (r, g, b) = (ir.unwrap_or(0), ig.unwrap_or(0), ib.unwrap_or(0));
            let to_u8 = |v: Option<f64>| -> u8 {
                let v = v.unwrap_or(128.0);
                // An explicit R/G/B mapping means 0..255 bytes; only an
                // unstyled file gets the range guess.
                let explicit = opts
                    .columns
                    .iter()
                    .any(|c| matches!(c, AsciiColumn::R | AsciiColumn::G | AsciiColumn::B));
                let v = if explicit || opts.float_colors {
                    v
                } else if v <= 1.0 {
                    v * 255.0
                } else {
                    v
                };
                v.clamp(0.0, 255.0).round() as u8
            };
            colors.push([
                to_u8(parse_f64(fields[r])),
                to_u8(parse_f64(fields[g])),
                to_u8(parse_f64(fields[b])),
            ]);
        }
        if let Some(i) = ii {
            intensities.push(parse_f64(fields[i]).unwrap_or(0.0) as f32);
        }
        if let Some(i) = isc {
            scalars.push(parse_f64(fields[i]).unwrap_or(0.0) as f32);
        }
        if let Some(i) = icl {
            classes.push(parse_f64(fields[i]).unwrap_or(0.0).clamp(0.0, 255.0) as u8);
        }
    }

    if data.is_empty() {
        return Err(Error::Csv(format!(
            "{} yielded no valid points ({bad_rows} rows skipped)",
            path.display()
        )));
    }
    if has_color {
        data.rgb = Some(colors);
    }
    if !intensities.is_empty() {
        let max = intensities.iter().copied().fold(0.0f32, f32::max);
        if max > 1.0 {
            intensities.iter_mut().for_each(|v| *v /= max);
        }
        data.intensity = Some(intensities);
    }
    if !classes.is_empty() {
        data.classification = Some(classes);
    }
    data.ensure_aligned();
    let field = if scalars.is_empty() {
        None
    } else {
        Some(ScalarField::from_values(opts.scalar_name.clone(), scalars))
    };
    Ok((data, field))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str, body: &str) -> std::path::PathBuf {
        let p = crate::scratch::scratch_root().join(name);
        std::fs::write(&p, body).unwrap();
        p
    }

    #[test]
    fn xyz_whitespace_import() {
        let p = tmp("a.xyz", "1 2 3\n4 5 6\n7 8 9\n");
        let (d, scalar) = read(&p, &AsciiOptions::default()).unwrap();
        assert_eq!(d.len(), 3);
        assert!(scalar.is_none());
        assert!((d.x[2] - 7.0).abs() < 1e-9);
    }

    #[test]
    fn csv_with_header_and_colors() {
        let body = "x,y,z,r,g,b\n0,0,0,255,0,0\n1,1,1,0,255,0\n";
        let p = tmp("b.csv", body);
        let mut opts = AsciiOptions::default();
        opts.delimiter = b","[0];
        opts.has_header = true;
        opts.columns = vec![
            AsciiColumn::X,
            AsciiColumn::Y,
            AsciiColumn::Z,
            AsciiColumn::R,
            AsciiColumn::G,
            AsciiColumn::B,
        ];
        let (d, _) = read(&p, &opts).unwrap();
        assert_eq!(d.len(), 2);
        assert_eq!(d.rgb.as_ref().unwrap()[1], [0, 255, 0]);
    }

    #[test]
    fn sniff_detects_header_and_delimiter() {
        let p = tmp("c.csv", "x;y;z\n1;2;3\n4;5;6\n");
        let pv = sniff(&p).unwrap();
        assert_eq!(pv.delimiter, b";"[0]);
        assert_eq!(pv.columns, 3);
        assert!(pv.header.is_some());
        assert_eq!(
            pv.guess,
            vec![AsciiColumn::X, AsciiColumn::Y, AsciiColumn::Z]
        );
    }

    #[test]
    fn missing_coordinates_is_an_error() {
        let p = tmp("d.xyz", "1 2\n");
        let mut opts = AsciiOptions::default();
        opts.columns = vec![AsciiColumn::X, AsciiColumn::Y];
        assert!(read(&p, &opts).is_err());
    }

    #[test]
    fn garbage_rows_are_skipped() {
        let p = tmp("e.xyz", "0 0 0\nfoo bar baz\n1 1 1\n");
        let (d, _) = read(&p, &AsciiOptions::default()).unwrap();
        assert_eq!(d.len(), 2);
    }
}
