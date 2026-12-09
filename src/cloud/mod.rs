//! The cloud database: the object tree plus supporting state.

mod bounds;
mod classification;
mod cloud;
mod colormap;
mod color_spec;
mod data;
mod shading;
mod tree;

pub use bounds::Aabb;
pub use classification::{ClassTable, ClassificationClass};
pub use cloud::{Cloud, CloudMeta, CloudSource};
pub use colormap::ColorMap;
pub use color_spec::{ColorVariant, RenderColorSpec, ScalarAttribute, ScalarField};
pub use data::{CloudData, Rgb};
pub use shading::{
    available_attributes, build_class_lut, build_lut, coloring_bytes, cpu_color, evaluate, histogram, scalar_values, stats_for,
    ColoringData, ScalarStats, HIST_BINS,
};
pub use tree::{DbItem, DbTree};

pub mod tagger {
    pub use super::classification::hash_color;
}