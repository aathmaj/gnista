//! Scratch directories for tests and scratch files, rooted in the current
//! directory so unit tests work in sandboxes where the OS temp dir is read-only.

use std::path::{Path, PathBuf};

/// Directory used by tests and temporary exports.
pub fn scratch_root() -> PathBuf {
    let root = std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join(".pointforge-scratch");
    // Callers write straight into the root as well as into `temp_dir`s, so make
    // sure it exists even on a fresh checkout.
    let _ = std::fs::create_dir_all(&root);
    root
}

/// Creates a unique scratch directory named `prefix_<pid>_<counter>` and
/// removes it once the returned guard is dropped.
pub fn temp_dir(prefix: &str) -> TempDir {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = scratch_root().join(format!("{prefix}_{}_{n}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    TempDir { path: dir }
}

/// A scratch directory that deletes itself on drop.
#[derive(Debug)]
pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Path of a file inside the directory with the given file name.
    pub fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temp_dirs_are_unique_and_writable() {
        let a = temp_dir("unit");
        let b = temp_dir("unit");
        assert_ne!(a.path(), b.path());
        let f = a.file("x.txt");
        std::fs::write(&f, b"hi").unwrap();
        assert_eq!(std::fs::read(&f).unwrap(), b"hi");
    }
}
