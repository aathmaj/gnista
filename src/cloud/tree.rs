//! Object database tree (folder + cloud hierarchy).

use std::collections::HashMap;

use super::{cloud::Cloud, color_spec::RenderColorSpec};

#[derive(Clone, Debug)]
pub enum DbItem {
    Folder {
        name: String,
        children: Vec<DbItem>,
    },
    Cloud {
        cloud: Cloud,
        color_spec: RenderColorSpec,
    },
}

impl DbItem {
    pub fn name(&self) -> &str {
        match self {
            DbItem::Folder { name, .. } => name,
            DbItem::Cloud { cloud, .. } => &cloud.meta.name,
        }
    }

    pub fn cloud_count(&self) -> usize {
        match self {
            DbItem::Folder { children, .. } => children.iter().map(|c| c.cloud_count()).sum(),
            DbItem::Cloud { .. } => 1,
        }
    }

    pub fn point_count(&self) -> u64 {
        match self {
            DbItem::Folder { children, .. } => children.iter().map(|c| c.point_count()).sum(),
            DbItem::Cloud { cloud, .. } => cloud.len() as u64,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct DbTree {
    /// Top-level entries in display order.
    pub roots: Vec<DbItem>,
    /// Selection state per cloud id.
    pub selected: HashMap<u64, bool>,
    /// Checkbox visibility per cloud id.
    pub visible: HashMap<u64, bool>,
    /// Expansion state per folder path.
    pub expanded: HashMap<String, bool>,
    next_id: u64,
}

impl DbTree {
    pub fn next_cloud_id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }

    pub fn add_root(&mut self, item: DbItem) {
        if let DbItem::Cloud { cloud, .. } = &item {
            self.visible.entry(cloud.id).or_insert(true);
        }
        self.roots.push(item);
    }

    /// Iterates all clouds in depth-first order.
    pub fn iter_clouds(&self) -> Vec<&Cloud> {
        let mut out: Vec<&Cloud> = Vec::new();
        for r in &self.roots {
            collect_clouds(r, &mut out);
        }
        out
    }

    pub fn iter_clouds_mut(&mut self) -> Vec<(&mut Cloud, &mut RenderColorSpec)> {
        let mut out: Vec<(&mut Cloud, &mut RenderColorSpec)> = Vec::new();
        for r in &mut self.roots {
            collect_clouds_mut(r, &mut out);
        }
        out
    }

    pub fn cloud(&self, id: u64) -> Option<&Cloud> {
        self.iter_clouds().into_iter().find(|c| c.id == id)
    }

    pub fn cloud_mut(&mut self, id: u64) -> Option<&mut Cloud> {
        for r in &mut self.roots {
            if let Some(c) = cloud_mut_in(r, id) {
                return Some(c);
            }
        }
        None
    }

    /// Mutable colour spec of a cloud (the tree stores it next to the cloud).
    pub fn spec_mut(&mut self, id: u64) -> Option<&mut RenderColorSpec> {
        for r in &mut self.roots {
            if let Some(c) = spec_mut_in(r, id) {
                return Some(c);
            }
        }
        None
    }

    pub fn is_visible(&self, id: u64) -> bool {
        *self.visible.get(&id).unwrap_or(&true)
    }

    pub fn set_visible(&mut self, id: u64, v: bool) {
        self.visible.insert(id, v);
    }

    pub fn selected_ids(&self) -> Vec<u64> {
        let mut v: Vec<u64> = self
            .selected
            .iter()
            .filter(|(_, s)| **s)
            .map(|(id, _)| *id)
            .collect();
        v.sort_unstable();
        v
    }

    pub fn is_selected(&self, id: u64) -> bool {
        *self.selected.get(&id).unwrap_or(&false)
    }

    /// Single-click selection (clears others).
    pub fn select_only(&mut self, id: u64) {
        self.selected.values_mut().for_each(|v| *v = false);
        self.selected.insert(id, true);
    }

    /// Ctrl-click toggle.
    pub fn toggle_selection(&mut self, id: u64) {
        let cur = self.is_selected(id);
        self.selected.insert(id, !cur);
    }

    /// Selects every cloud under an item (folder multi-selection).
    pub fn select_item(&mut self, item: &DbItem, additive: bool) {
        if !additive {
            self.selected.values_mut().for_each(|v| *v = false);
        }
        for id in item_ids(item) {
            self.selected.insert(id, true);
        }
    }

    pub fn ids(&self) -> Vec<u64> {
        self.iter_clouds().into_iter().map(|c| c.id).collect()
    }

    /// Removes a cloud by id; returns it if it existed.
    pub fn remove_cloud(&mut self, id: u64) -> Option<(Cloud, RenderColorSpec)> {
        if let Some(pos) = self
            .roots
            .iter()
            .position(|c| matches!(c, DbItem::Cloud { cloud, .. } if cloud.id == id))
            && let DbItem::Cloud { cloud, color_spec } = self.roots.remove(pos)
        {
            self.visible.remove(&id);
            self.selected.remove(&id);
            return Some((cloud, color_spec));
        }
        for r in &mut self.roots {
            if let Some(v) = remove_cloud_in(r, id) {
                self.visible.remove(&id);
                self.selected.remove(&id);
                return Some(v);
            }
        }
        None
    }
    /// Inserts a cloud as a new root entry.
    pub fn push_cloud(&mut self, cloud: Cloud, spec: RenderColorSpec) {
        self.visible.insert(cloud.id, true);
        self.roots.push(DbItem::Cloud {
            cloud,
            color_spec: spec,
        });
    }

    pub fn total_points(&self) -> u64 {
        self.roots.iter().map(|r| r.point_count()).sum()
    }
}

fn collect_clouds<'a>(item: &'a DbItem, out: &mut Vec<&'a Cloud>) {
    match item {
        DbItem::Folder { children, .. } => children.iter().for_each(|c| collect_clouds(c, out)),
        DbItem::Cloud { cloud, .. } => out.push(cloud),
    }
}

fn collect_clouds_mut<'a>(
    item: &'a mut DbItem,
    out: &mut Vec<(&'a mut Cloud, &'a mut RenderColorSpec)>,
) {
    match item {
        DbItem::Folder { children, .. } => {
            children.iter_mut().for_each(|c| collect_clouds_mut(c, out))
        }
        DbItem::Cloud { cloud, color_spec } => out.push((cloud, color_spec)),
    }
}

fn cloud_mut_in(item: &mut DbItem, id: u64) -> Option<&mut Cloud> {
    match item {
        DbItem::Folder { children, .. } => children.iter_mut().find_map(|c| cloud_mut_in(c, id)),
        DbItem::Cloud { cloud, .. } => (cloud.id == id).then_some(cloud),
    }
}

fn spec_mut_in(item: &mut DbItem, id: u64) -> Option<&mut RenderColorSpec> {
    match item {
        DbItem::Folder { children, .. } => children.iter_mut().find_map(|c| spec_mut_in(c, id)),
        DbItem::Cloud { cloud, color_spec } => (cloud.id == id).then_some(color_spec),
    }
}

fn remove_cloud_in(item: &mut DbItem, id: u64) -> Option<(Cloud, RenderColorSpec)> {
    match item {
        DbItem::Folder { children, .. } => {
            if let Some(pos) = children
                .iter()
                .position(|c| matches!(c, DbItem::Cloud { cloud, .. } if cloud.id == id))
                && let DbItem::Cloud { cloud, color_spec } = children.remove(pos)
            {
                return Some((cloud, color_spec));
            }
            children.iter_mut().find_map(|c| remove_cloud_in(c, id))
        }
        DbItem::Cloud { .. } => None,
    }
}

fn item_ids(item: &DbItem) -> Vec<u64> {
    match item {
        DbItem::Folder { children, .. } => children.iter().flat_map(item_ids).collect(),
        DbItem::Cloud { cloud, .. } => vec![cloud.id],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud::CloudData;

    fn cloud(tree: &mut DbTree) -> Cloud {
        let mut d = CloudData::new();
        d.push_point([0.0, 0.0, 0.0]);
        Cloud::new_in_memory(tree.next_cloud_id(), "c", d)
    }

    #[test]
    fn selection_and_removal() {
        let mut t = DbTree::default();
        let c1 = cloud(&mut t);
        let c2 = cloud(&mut t);
        t.push_cloud(c1.clone(), RenderColorSpec::Rgb);
        t.push_cloud(c2.clone(), RenderColorSpec::Rgb);
        t.select_only(c1.id);
        assert_eq!(t.selected_ids(), vec![c1.id]);
        t.toggle_selection(c2.id);
        assert_eq!(t.selected_ids(), vec![c1.id, c2.id]);
        assert_eq!(t.total_points(), 2);
        assert!(t.remove_cloud(c2.id).is_some());
        assert_eq!(t.iter_clouds().len(), 1);
    }

    #[test]
    fn folder_point_counts() {
        let mut t = DbTree::default();
        let c1 = cloud(&mut t);
        let c2 = cloud(&mut t);
        let folder = DbItem::Folder {
            name: "f".into(),
            children: vec![
                DbItem::Cloud {
                    cloud: c1,
                    color_spec: RenderColorSpec::Rgb,
                },
                DbItem::Cloud {
                    cloud: c2,
                    color_spec: RenderColorSpec::Rgb,
                },
            ],
        };
        t.add_root(folder);
        assert_eq!(t.total_points(), 2);
        assert_eq!(t.roots[0].cloud_count(), 2);
    }
}
