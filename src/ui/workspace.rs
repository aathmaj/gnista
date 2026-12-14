//! Persistence of the docked workspace layout.
//!
//! Which panes are open and how the dock is split is written to
//! `workspace.json` next to the recent-files list, so the workstation reopens
//! exactly as it was left. Anything unexpected — a missing file, unreadable
//! JSON, a newer version tag, a layout that lost the 3D view — falls back to
//! the built-in layout instead of failing startup.

use std::path::{Path, PathBuf};

use egui_dock::DockState;
use serde::{Deserialize, Serialize};

use crate::ui::viewport::Tab;

/// Bumped whenever the pane set or the file shape changes; an older file is
/// ignored rather than migrated.
pub const VERSION: u32 = 1;

/// File name inside the per-user configuration directory.
pub const FILE_NAME: &str = "workspace.ron";

#[derive(Debug, Serialize, Deserialize)]
struct Workspace {
    version: u32,
    dock: DockState<Tab>,
}

/// Path of the layout file (same directory as `recent.txt`).
pub fn store_path() -> Option<PathBuf> {
    crate::recent::config_dir().map(|dir| dir.join(FILE_NAME))
}

/// Serialises a layout, including the version tag.
///
/// RON is used instead of JSON because a dock that was never laid out keeps
/// `NaN` pane rectangles, and JSON cannot represent those.
pub fn encode(dock: &DockState<Tab>) -> Option<String> {
    let file = Workspace {
        version: VERSION,
        dock: dock.clone(),
    };
    ron::ser::to_string_pretty(&file, ron::ser::PrettyConfig::default()).ok()
}

/// Parses a layout, returning `None` for corrupt, stale or unusable files.
pub fn decode(text: &str) -> Option<DockState<Tab>> {
    let file: Workspace = ron::from_str(text).ok()?;
    if file.version != VERSION {
        return None;
    }
    sanitize(file.dock)
}

/// A layout is usable only when the 3D view is still docked somewhere: without
/// it the window would show no point cloud at all.
fn sanitize(dock: DockState<Tab>) -> Option<DockState<Tab>> {
    dock.find_tab(&Tab::View).map(|_| dock)
}

/// Loads the saved layout, if there is a usable one.
pub fn load() -> Option<DockState<Tab>> {
    load_from(&store_path()?)
}

fn load_from(path: &Path) -> Option<DockState<Tab>> {
    let text = std::fs::read_to_string(path).ok()?;
    decode(&text)
}

/// Writes the layout and returns the bytes it wrote (so the caller can tell
/// whether the layout changed since the last save).
pub fn save(dock: &DockState<Tab>) -> Option<String> {
    let text = encode(dock)?;
    if let Some(path) = store_path() {
        write(&path, &text);
    }
    Some(text)
}

fn write(path: &Path, text: &str) -> Option<()> {
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    // A failed save only costs the next launch the default layout.
    std::fs::write(path, text).ok()
}

/// Forgets the saved layout so the next launch starts from the default one.
pub fn clear() {
    if let Some(path) = store_path() {
        let _ = std::fs::remove_file(path);
    }
}

/// Shows or hides one pane, keeping the 3D view locked in place — closing it
/// would leave nothing to look at.
pub fn set_pane(dock: &mut DockState<Tab>, tab: Tab, visible: bool) {
    if tab == Tab::View {
        return;
    }
    match (dock.find_tab(&tab), visible) {
        (Some(path), false) => {
            dock.remove_tab(path);
        }
        (None, true) => dock.push_to_focused_leaf(tab),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::viewport::DockHost;

    #[test]
    fn default_layout_round_trips() {
        let host = DockHost::default();
        let text = encode(&host.dock).expect("encode");
        let back = decode(&text).expect("decode");
        for tab in Tab::ALL {
            assert_eq!(
                host.dock.find_tab(&tab).is_some(),
                back.find_tab(&tab).is_some(),
                "{tab:?} did not survive the round trip"
            );
        }
    }

    #[test]
    fn corrupt_or_stale_files_fall_back() {
        assert!(decode("").is_none());
        assert!(decode("{ not json").is_none());
        assert!(decode("(version: 999, dock: ())").is_none());
        // A layout without the 3D view is unusable.
        let mut dock = DockHost::default().dock;
        if let Some(path) = dock.find_tab(&Tab::View) {
            dock.remove_tab(path);
        }
        let text = encode(&dock).expect("encode");
        assert!(decode(&text).is_none());
    }

    #[test]
    fn missing_file_loads_nothing() {
        let missing = std::env::temp_dir().join("gnista-no-such-workspace.json");
        let _ = std::fs::remove_file(&missing);
        assert!(load_from(&missing).is_none());
    }

    #[test]
    fn panes_can_be_hidden_and_shown_again() {
        let mut dock = DockHost::default().dock;
        assert!(dock.find_tab(&Tab::Console).is_some());
        set_pane(&mut dock, Tab::Console, false);
        assert!(dock.find_tab(&Tab::Console).is_none());
        set_pane(&mut dock, Tab::Console, true);
        assert!(dock.find_tab(&Tab::Console).is_some());
        // The 3D view cannot be closed.
        set_pane(&mut dock, Tab::View, false);
        assert!(dock.find_tab(&Tab::View).is_some());
    }
}
