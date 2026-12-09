//! Selection sets used by segmentation, classification assignment and deletion.
//!
//! A selection is always stored compactly as `Vec<u32>` indices so segmenting a
//! 500M point cloud never materialises a `Vec<bool>` twice.

use crate::cloud::{Cloud, CloudData};

/// Compacts a boolean mask into sorted indices.
pub fn mask_to_indices(mask: &[bool]) -> Vec<u32> {
    mask.iter()
        .enumerate()
        .filter(|(_, v)| **v)
        .map(|(i, _)| i as u32)
        .collect()
}

/// Expands indices into a full boolean mask.
pub fn indices_to_mask(indices: &[u32], n: usize) -> Vec<bool> {
    let mut mask = vec![false; n];
    for &i in indices {
        if let Some(slot) = mask.get_mut(i as usize) {
            *slot = true;
        }
    }
    mask
}

/// Splits `cloud` into (selected, rest) without touching the original.
pub fn split(cloud: &Cloud, indices: &[u32]) -> (CloudData, CloudData) {
    let inside = cloud.data.gather(indices);
    let outside = cloud.data.gather(&cloud.data.complement(indices));
    (inside, outside)
}

/// Removes the points at `indices`, keeping the cloud id and metadata.
pub fn delete_points(cloud: &mut Cloud, indices: &[u32]) {
    if indices.is_empty() {
        return;
    }
    cloud.data = cloud.data.gather(&cloud.data.complement(indices));
    cloud.touch();
}

/// Assigns a classification code to the selected points in place.
pub fn assign_class(cloud: &mut Cloud, indices: &[u32], code: u8) {
    if indices.is_empty() {
        return;
    }
    let n = cloud.len();
    let classes = cloud
        .data
        .classification
        .get_or_insert_with(|| vec![1u8; n]);
    for &i in indices {
        if let Some(slot) = classes.get_mut(i as usize) {
            *slot = code;
        }
    }
    cloud.class_table.ensure(code);
    cloud.revision += 1;
}

/// Overwrites intensity of the selected points.
pub fn assign_intensity(cloud: &mut Cloud, indices: &[u32], value: f32) {
    let n = cloud.len();
    let col = cloud.data.intensity.get_or_insert_with(|| vec![0.0; n]);
    let v = value.clamp(0.0, 1.0);
    for &i in indices {
        if let Some(slot) = col.get_mut(i as usize) {
            *slot = v;
        }
    }
    cloud.revision += 1;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud::CloudData;

    fn sample() -> Cloud {
        let mut d = CloudData::new();
        for i in 0..10 {
            d.push_point([i as f64, 0.0, 0.0]);
        }
        Cloud::new_in_memory(1, "s", d)
    }

    #[test]
    fn mask_roundtrip() {
        let mask = vec![true, false, true, true];
        let idx = mask_to_indices(&mask);
        assert_eq!(idx, vec![0, 2, 3]);
        assert_eq!(indices_to_mask(&idx, 4), mask);
    }

    #[test]
    fn split_partitions_every_point() {
        let c = sample();
        let (inside, outside) = split(&c, &[1, 4, 9]);
        assert_eq!(inside.len(), 3);
        assert_eq!(outside.len(), 7);
        assert_eq!(inside.x, vec![1.0, 4.0, 9.0]);
        assert_eq!(outside.x, vec![0.0, 2.0, 3.0, 5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn delete_and_assign() {
        let mut c = sample();
        assign_class(&mut c, &[0, 1, 2], 6);
        let classes = c.data.classification.clone().unwrap();
        assert_eq!(&classes[0..3], &[6, 6, 6]);
        delete_points(&mut c, &[0, 1]);
        assert_eq!(c.len(), 8);
        assert!(c.bounds.min[0] >= 2.0);
    }
}
