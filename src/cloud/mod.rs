//! The cloud database: the object tree plus supporting state.

mod bounds;
mod classification;
mod cloud;
mod color_spec;
mod colormap;
mod data;
mod shading;
mod tree;

pub use bounds::Aabb;
pub use classification::{ClassTable, ClassificationClass};
pub use cloud::{Cloud, CloudMeta, CloudSource, default_opacity};
pub use color_spec::{ColorVariant, RenderColorSpec, ScalarAttribute, ScalarField};
pub use colormap::{ColorMap, custom_stops, reset_custom_stops, set_custom_stops};
pub use data::{CloudData, Rgb};
pub use shading::{
    ColoringData, HIST_BINS, ScalarStats, available_attributes, build_class_lut, build_lut,
    coloring_bytes, cpu_color, evaluate, histogram, scalar_values, stats_for,
};
pub use tree::{DbItem, DbTree};

pub mod tagger {
    pub use super::classification::hash_color;
}
