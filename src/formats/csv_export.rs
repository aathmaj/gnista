//! CSV export for interoperability with spreadsheets and other tools.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::cloud::CloudData;
use crate::error::{Error, Result};

/// Columns written by [`write`].
pub const HEADER: &str = "X,Y,Z,R,G,B,Intensity,Classification";

/// Writes comma separated points with a header row.
pub fn write(path: &Path, data: &CloudData) -> Result<()> {
    let file = File::create(path).map_err(|e| Error::io(path.to_path_buf(), e))?;
    let mut w = BufWriter::with_capacity(1 << 20, file);
    writeln!(w, "{HEADER}").map_err(|e| Error::io(path.to_path_buf(), e))?;
    let mut line = String::with_capacity(96);
    for i in 0..data.len() {
        line.clear();
        let r = data.rgb.as_ref().map_or(255, |c| c[i][0]);
        let g = data.rgb.as_ref().map_or(255, |c| c[i][1]);
        let b = data.rgb.as_ref().map_or(255, |c| c[i][2]);
        let inten = data.intensity.as_ref().map_or(0.0, |c| c[i]);
        let class = data.classification.as_ref().map_or(0, |c| c[i]);
        let _ = writeln!(
            line,
            "{:.6},{:.6},{:.6},{},{},{},{:.5},{}",
            data.x[i], data.y[i], data.z[i], r, g, b, inten, class
        );
        w.write_all(line.as_bytes())
            .map_err(|e| Error::io(path.to_path_buf(), e))?;
    }
    w.flush().map_err(|e| Error::io(path.to_path_buf(), e))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::ascii::{self, AsciiColumn, AsciiOptions};

    #[test]
    fn csv_roundtrip_through_importer() {
        let path = crate::scratch::scratch_root().join("out.csv");
        let mut d = CloudData::new();
        d.push_point([1.0, 2.0, 3.0]);
        d.push_point([4.0, 5.0, 6.0]);
        d.rgb = Some(vec![[10, 20, 30], [40, 50, 60]]);
        d.intensity = Some(vec![0.5, 0.25]);
        d.classification = Some(vec![2, 6]);
        write(&path, &d).unwrap();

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
            AsciiColumn::Intensity,
            AsciiColumn::Classification,
        ];
        let pv = ascii::sniff(&path).unwrap();
        assert_eq!(pv.columns, 8);
        assert!(pv.has_header);
        let (back, _) = ascii::read(&path, &opts).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!(back.rgb.as_ref().unwrap()[1], [40, 50, 60]);
        assert_eq!(back.classification.as_ref().unwrap()[0], 2);
    }
}
