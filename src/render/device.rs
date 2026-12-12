//! Lazily created offscreen GPU context.
//!
//! Adapter enumeration is the dominant cost of a headless screenshot (it can
//! take hundreds of milliseconds on a cold driver), and the exporter may render
//! several frames in a row. One process-wide context keeps that cost to a
//! single adapter/device request and lets the CLI, the capture path and the
//! tests share the same device.

use std::sync::OnceLock;

use crate::error::Error;

/// A wgpu instance, adapter, device and queue that live for the whole process.
pub struct GpuContext {
    /// Kept alive alongside the device and used for adapter information.
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

static CONTEXT: OnceLock<Result<GpuContext, String>> = OnceLock::new();

/// Returns the shared offscreen context, creating it on first use.
pub fn shared() -> Result<&'static GpuContext, Error> {
    CONTEXT
        .get_or_init(create)
        .as_ref()
        .map_err(|message| Error::invalid(message.clone()))
}

fn create() -> Result<GpuContext, String> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .map_err(|e| format!("no GPU adapter for offscreen rendering: {e}"))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("pointforge-offscreen"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .map_err(|e| format!("cannot open a GPU device for offscreen rendering: {e}"))?;
    Ok(GpuContext {
        instance,
        adapter,
        device,
        queue,
    })
}
