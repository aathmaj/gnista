//! Undo / redo history using the Command pattern.
//!
//! Every mutating operation produces a [`Command`] that knows how to undo and
//! redo itself on the [`DbTree`]. Commands own their data (moved cloud halves,
//! removed points), so history stays valid while the user keeps editing.

use std::collections::VecDeque;

use crate::cloud::{Cloud, DbItem, DbTree, RenderColorSpec};

/// One reversible edit of the database tree.
pub trait Command {
    /// Human readable label shown in the console, e.g. "Delete 12 345 points".
    fn label(&self) -> String;
    fn undo(&mut self, tree: &mut DbTree);
    fn redo(&mut self, tree: &mut DbTree);
}

/// Bounded undo stack; the oldest entry is dropped once `capacity` is reached.
#[derive(Default)]
pub struct History {
    undo_stack: VecDeque<Box<dyn Command + Send>>,
    redo_stack: Vec<Box<dyn Command + Send>>,
    capacity: usize,
}

impl History {
    pub fn new(capacity: usize) -> Self {
        Self {
            undo_stack: VecDeque::new(),
            redo_stack: Vec::new(),
            capacity: capacity.max(1),
        }
    }

    pub fn push(&mut self, cmd: Box<dyn Command + Send>) {
        self.redo_stack.clear();
        if self.undo_stack.len() >= self.capacity {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(cmd);
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn undo_label(&self) -> Option<String> {
        self.undo_stack.back().map(|c| c.label())
    }

    pub fn redo_label(&self) -> Option<String> {
        self.redo_stack.last().map(|c| c.label())
    }

    /// Undoes the most recent command; returns its label.
    pub fn undo(&mut self, tree: &mut DbTree) -> Option<String> {
        let mut cmd = self.undo_stack.pop_back()?;
        cmd.undo(tree);
        let label = cmd.label();
        self.redo_stack.push(cmd);
        Some(label)
    }

    /// Redoes the most recently undone command; returns its label.
    pub fn redo(&mut self, tree: &mut DbTree) -> Option<String> {
        let mut cmd = self.redo_stack.pop()?;
        cmd.redo(tree);
        let label = cmd.label();
        self.undo_stack.push_back(cmd);
        Some(label)
    }

    pub fn len(&self) -> usize {
        self.undo_stack.len()
    }

    pub fn is_empty(&self) -> bool {
        self.undo_stack.is_empty()
    }

    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }
}

/// Inserts a cloud (as a root entry) that did not exist before.
pub struct AddCloud {
    pub cloud: Cloud,
    pub spec: RenderColorSpec,
}

impl AddCloud {
    pub fn new(cloud: Cloud, spec: RenderColorSpec) -> Self {
        Self { cloud, spec }
    }
}

impl Command for AddCloud {
    fn label(&self) -> String {
        format!("Add cloud {}", self.cloud.meta.name)
    }

    fn undo(&mut self, tree: &mut DbTree) {
        let _ = tree.remove_cloud(self.cloud.id);
    }

    fn redo(&mut self, tree: &mut DbTree) {
        tree.push_cloud(self.cloud.clone(), self.spec.clone());
    }
}

/// Removes one cloud, keeping it in memory so the edit can be undone.
pub struct RemoveCloud {
    pub id: u64,
    stored: Option<(Cloud, RenderColorSpec)>,
    index_hint: usize,
}

impl RemoveCloud {
    pub fn new(id: u64) -> Self {
        Self {
            id,
            stored: None,
            index_hint: usize::MAX,
        }
    }
}

impl Command for RemoveCloud {
    fn label(&self) -> String {
        let extra = self
            .stored
            .as_ref()
            .map(|(c, _)| format!(" ({} points)", c.len()))
            .unwrap_or_default();
        format!("Delete cloud #{}{extra}", self.id)
    }

    fn undo(&mut self, tree: &mut DbTree) {
        if let Some((cloud, spec)) = self.stored.clone() {
            tree.push_cloud(cloud, spec);
            if self.index_hint != usize::MAX {
                let last = tree.roots.len() - 1;
                if self.index_hint < last {
                    let item = tree.roots.remove(last);
                    tree.roots.insert(self.index_hint, item);
                }
            }
        }
    }

    fn redo(&mut self, tree: &mut DbTree) {
        if let Some(pos) = tree
            .roots
            .iter()
            .position(|r| matches!(r, DbItem::Cloud { cloud, .. } if cloud.id == self.id))
        {
            self.index_hint = pos;
        }
        if let Some((cloud, spec)) = tree.remove_cloud(self.id) {
            self.stored = Some((cloud, spec));
        }
    }
}

/// Replaces the geometry of an in-place edited cloud.
pub struct ReplaceCloudData {
    pub before: Cloud,
    pub after: Cloud,
}

impl Command for ReplaceCloudData {
    fn label(&self) -> String {
        format!(
            "Edit {} ({} -> {} points)",
            self.after.meta.name,
            self.before.len(),
            self.after.len()
        )
    }

    fn undo(&mut self, tree: &mut DbTree) {
        swap_cloud(tree, &self.before);
    }

    fn redo(&mut self, tree: &mut DbTree) {
        swap_cloud(tree, &self.after);
    }
}

fn swap_cloud(tree: &mut DbTree, cloud: &Cloud) {
    if let Some(slot) = tree.cloud_mut(cloud.id) {
        *slot = cloud.clone();
    }
}

/// Applies a temporary change as one atomic undo step.
pub fn push_edit(
    history: &mut History,
    tree: &mut DbTree,
    id: u64,
    f: impl FnOnce(&mut Cloud) -> bool,
) -> bool {
    let before = match tree.cloud(id) {
        Some(c) => c.clone(),
        None => return false,
    };
    let mut after = before.clone();
    if !f(&mut after) {
        return false;
    }
    after.touch();
    *tree.cloud_mut(id).expect("cloud exists") = after.clone();
    history.push(Box::new(ReplaceCloudData { before, after }));
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud::CloudData;

    fn sample(tree: &mut DbTree, name: &str) -> Cloud {
        let mut d = CloudData::new();
        d.push_point([1.0, 2.0, 3.0]);
        Cloud::new_in_memory(tree.next_cloud_id(), name, d)
    }

    #[test]
    fn add_then_undo_removes() {
        let mut tree = DbTree::default();
        let mut history = History::new(16);
        let c = sample(&mut tree, "a");
        let id = c.id;
        tree.push_cloud(c.clone(), RenderColorSpec::Rgb);
        history.push(Box::new(AddCloud::new(c, RenderColorSpec::Rgb)));
        assert!(tree.cloud(id).is_some());
        history.undo(&mut tree);
        assert!(tree.cloud(id).is_none());
        history.redo(&mut tree);
        assert!(tree.cloud(id).is_some());
    }

    #[test]
    fn remove_then_undo_restores() {
        let mut tree = DbTree::default();
        let mut history = History::new(4);
        let c1 = sample(&mut tree, "a");
        let c2 = sample(&mut tree, "b");
        tree.push_cloud(c1.clone(), RenderColorSpec::Rgb);
        tree.push_cloud(c2.clone(), RenderColorSpec::Rgb);
        let mut cmd = RemoveCloud::new(c1.id);
        cmd.redo(&mut tree);
        assert!(tree.cloud(c1.id).is_none());
        history.push(Box::new(cmd));
        history.undo(&mut tree);
        assert!(tree.cloud(c1.id).is_some());
        assert_eq!(tree.roots.len(), 2);
    }

    #[test]
    fn history_is_bounded() {
        let mut tree = DbTree::default();
        let mut history = History::new(2);
        for i in 0..5 {
            let c = sample(&mut tree, &format!("c{i}"));
            history.push(Box::new(AddCloud::new(c, RenderColorSpec::Rgb)));
        }
        assert_eq!(history.len(), 2);
        assert!(history.can_undo());
    }

    #[test]
    fn push_edit_records_one_step() {
        let mut tree = DbTree::default();
        let mut history = History::new(8);
        let c = sample(&mut tree, "a");
        let id = c.id;
        tree.push_cloud(c, RenderColorSpec::Rgb);
        assert!(push_edit(&mut history, &mut tree, id, |c| {
            c.meta.name = "renamed".into();
            true
        }));
        assert_eq!(tree.cloud(id).unwrap().meta.name, "renamed");
        history.undo(&mut tree);
        assert_eq!(tree.cloud(id).unwrap().meta.name, "a");
    }
}
