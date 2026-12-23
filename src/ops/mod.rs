//! Processing operations run on background workers.
//!
//! Every algorithm here is pure (input slices in, index sets or fields out),
//! cancellable through [`crate::job::Progress`] and covered by unit tests, so the
//! UI layer only has to translate the results into commands.

pub mod cluster;
pub mod distance;
pub mod filters;
pub mod grid;
pub mod ground;
pub mod history;
pub mod m3c2;
pub mod measure;
pub mod mesh;
pub mod normals;
pub mod raster;
pub mod region_grow;
pub mod registration;
pub mod rgbd;
pub mod selection;
pub mod slice;
pub mod splat;
