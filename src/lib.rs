//! PointForge — GPU point cloud viewer, inspector and processing workstation.
//!
//! The crate is split into a headless core (cloud model, formats, octree,
//! processing operations) and an optional GUI shell. Everything except the
//! `ui` and `render` backends is unit-testable without a GPU.

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::field_reassign_with_default,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::len_without_is_empty,
    clippy::large_enum_variant,
    clippy::module_inception
)]

pub mod app;
pub mod cli;
pub mod cloud;
pub mod consts;
pub mod error;
pub mod examples;
pub mod formats;
pub mod io;
pub mod job;
pub mod octree;
pub mod ops;
pub mod project;
pub mod recent;
pub mod render;
pub mod scene;
pub mod scratch;
pub mod ui;

pub use consts::{APP_NAME, APP_VERSION};
