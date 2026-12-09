//! Crate-wide constants.

/// Semantic version reported by `--version` and the LAS generating-software tag.
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Display name used in window titles and log entries.
pub const APP_NAME: &str = "PointForge";

/// Default point budget for the VRAM cache (points).
pub const DEFAULT_VRAM_POINTS: u64 = 20_000_000;

/// Lowest selectable VRAM budget.
pub const MIN_VRAM_POINTS: u64 = 5_000_000;

/// Highest selectable VRAM budget.
pub const MAX_VRAM_POINTS: u64 = 100_000_000;
