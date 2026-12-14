//! Recently opened files, persisted as a small plain-text list in the
//! per-user configuration directory.
//!
//! Keeping this dependency-free matters more than being clever: the list is
//! tiny, human readable, and an unreadable entry can be skipped without
//! affecting the rest of the list.

use std::path::{Path, PathBuf};

/// How many entries the menu remembers.
pub const LIMIT: usize = 10;

/// Newest-first list of recently opened or written files.
#[derive(Clone, Debug, Default)]
pub struct RecentFiles {
    paths: Vec<PathBuf>,
    store: Option<PathBuf>,
}

impl RecentFiles {
    /// Loads the persisted list, if any. Failures are silent: a missing or
    /// unreadable list just means the menu starts empty.
    pub fn load() -> Self {
        let store = store_path();
        let paths = store
            .as_deref()
            .and_then(|path| std::fs::read_to_string(path).ok())
            .map(|text| parse(&text))
            .unwrap_or_default();
        Self { paths, store }
    }

    /// Newest first, as shown in the menu.
    pub fn paths(&self) -> &[PathBuf] {
        &self.paths
    }

    pub fn is_empty(&self) -> bool {
        self.paths.is_empty()
    }

    /// Moves `path` to the front, de-duplicating and capping the list, then
    /// persists it.
    pub fn record(&mut self, path: &Path) {
        push(&mut self.paths, path);
        self.save();
    }

    /// Empties the list and persists the empty state.
    pub fn clear(&mut self) {
        self.paths.clear();
        self.save();
    }

    fn save(&self) {
        let Some(store) = self.store.as_deref() else {
            return;
        };
        if let Some(dir) = store.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        // A failed save is not worth a modal: the in-memory list still works
        // for this session and the next launch simply starts without it.
        let _ = std::fs::write(store, render(&self.paths));
    }

    #[cfg(test)]
    fn from_paths(paths: Vec<PathBuf>) -> Self {
        Self { paths, store: None }
    }
}

/// Inserts `path` at the front, removes duplicates and truncates the list.
pub fn push(paths: &mut Vec<PathBuf>, path: &Path) {
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    paths.retain(|existing| existing != &path);
    paths.insert(0, path);
    paths.truncate(LIMIT);
}

/// Parses a persisted list, tolerating blank lines and duplicates.
pub fn parse(text: &str) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for line in text.lines().rev() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        push(&mut paths, Path::new(line));
    }
    paths
}

/// Serialises the list, one absolute path per line.
pub fn render(paths: &[PathBuf]) -> String {
    let mut out = String::new();
    for path in paths.iter().take(LIMIT) {
        if let Some(path) = path.to_str() {
            out.push_str(path);
            out.push('\n');
        }
    }
    out
}

/// Per-user configuration directory shared by every persisted file
/// (`recent.txt`, `workspace.json`, ...).
pub fn config_dir() -> Option<PathBuf> {
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".config")))
    }?;
    Some(base.join("gnista"))
}

fn store_path() -> Option<PathBuf> {
    config_dir().map(|dir| dir.join("recent.txt"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(name: &str) -> PathBuf {
        std::path::absolute(name).unwrap()
    }

    #[test]
    fn records_newest_first_without_duplicates() {
        let mut paths = Vec::new();
        push(&mut paths, Path::new("a.laz"));
        push(&mut paths, Path::new("b.laz"));
        push(&mut paths, Path::new("a.laz"));
        assert_eq!(paths, vec![p("a.laz"), p("b.laz")]);
    }

    #[test]
    fn caps_the_list() {
        let mut paths = Vec::new();
        for i in 0..(LIMIT + 5) {
            push(&mut paths, Path::new(&format!("scan-{i}.laz")));
        }
        assert_eq!(paths.len(), LIMIT);
        assert_eq!(paths[0], p(&format!("scan-{}.laz", LIMIT + 4)));
    }

    #[test]
    fn parse_keeps_order_and_ignores_blank_lines() {
        let paths = parse("a.laz\n\nb.laz\na.laz\n");
        assert_eq!(paths, vec![p("a.laz"), p("b.laz")]);
    }

    #[test]
    fn render_roundtrips() {
        let paths = vec![p("a.laz"), p("b.laz")];
        assert_eq!(parse(&render(&paths)), paths);
    }

    #[test]
    fn loaded_list_exposes_paths() {
        let recent = RecentFiles::from_paths(vec![p("a.laz")]);
        assert!(!recent.is_empty());
        assert_eq!(recent.paths().len(), 1);
    }
}
