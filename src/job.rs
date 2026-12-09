//! Background job scheduling with progress reporting and cooperative cancellation.
//!
//! Long operations (import, octree indexing, filtering, ICP) never run on the UI
//! thread. Each one gets an [`Arc<Progress>`] that it advances itself and that the
//! status bar renders every frame. Results travel back over a channel and are
//! collected by [`TaskManager::poll`].

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::cloud::Cloud;
use crate::error::{Error, Result};

/// Identifies one background job.
pub type JobId = u64;

/// Shared, lock-light progress state for one job.
#[derive(Debug)]
pub struct Progress {
    done: AtomicU64,
    total: AtomicU64,
    cancelled: AtomicBool,
    stage: Mutex<String>,
}

impl Progress {
    pub fn new(total: u64) -> Arc<Self> {
        Arc::new(Self {
            done: AtomicU64::new(0),
            total: AtomicU64::new(total),
            cancelled: AtomicBool::new(false),
            stage: Mutex::new(String::new()),
        })
    }

    pub fn set_total(&self, total: u64) {
        self.total.store(total.max(1), Ordering::Relaxed);
    }

    pub fn advance(&self, n: u64) {
        self.done.fetch_add(n, Ordering::Relaxed);
    }

    pub fn set_done(&self, n: u64) {
        self.done.store(n, Ordering::Relaxed);
    }

    /// Completion in `[0, 1]`.
    pub fn fraction(&self) -> f32 {
        let total = self.total.load(Ordering::Relaxed).max(1);
        (self.done.load(Ordering::Relaxed) as f32 / total as f32).clamp(0.0, 1.0)
    }

    pub fn processed(&self) -> u64 {
        self.done.load(Ordering::Relaxed)
    }

    pub fn total(&self) -> u64 {
        self.total.load(Ordering::Relaxed)
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    /// Returns [`Error::Cancelled`] once the user pressed cancel.
    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }

    pub fn set_stage(&self, stage: impl Into<String>) {
        if let Ok(mut g) = self.stage.lock() {
            *g = stage.into();
        }
    }

    pub fn stage(&self) -> String {
        self.stage.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

/// What a finished job produced.
#[derive(Debug)]
pub enum JobOutcome {
    /// A single new cloud (import, filter, split half, ...).
    Cloud(Box<Cloud>),
    /// Several clouds (E57 multi-scan import, split).
    Clouds(Vec<Cloud>),
    /// A replacement for an existing cloud, keyed by its id.
    Replaced(Box<Cloud>),
    /// A boolean mask matching the point count of a cloud with this id.
    Selection { cloud: u64, mask: Vec<bool> },
    /// Free-form report shown in the console (ICP RMS, volume, ...).
    Report(String),
    /// Nothing to collect.
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobState {
    Running,
    Finished,
    Failed,
    Cancelled,
}

pub struct Job {
    pub id: JobId,
    pub title: String,
    pub state: JobState,
    pub progress: Arc<Progress>,
    pub started: Instant,
    pub error: Option<String>,
}

struct Completion {
    id: JobId,
    result: Result<JobOutcome>,
}

/// Owns every job, its progress and its result channel.
pub struct TaskManager {
    jobs: Vec<Job>,
    done_tx: Sender<Completion>,
    done_rx: Receiver<Completion>,
    next_id: JobId,
}

impl Default for TaskManager {
    fn default() -> Self {
        let (done_tx, done_rx) = channel();
        Self {
            jobs: Vec::new(),
            done_tx,
            done_rx,
            next_id: 0,
        }
    }
}

impl TaskManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts `f` on a worker thread and returns the job id.
    pub fn spawn<F>(&mut self, title: impl Into<String>, f: F) -> JobId
    where
        F: FnOnce(&Arc<Progress>) -> Result<JobOutcome> + Send + 'static,
    {
        self.next_id += 1;
        let id = self.next_id;
        let title = title.into();
        let progress = Progress::new(1);
        let tx = self.done_tx.clone();
        let worker = Arc::clone(&progress);
        self.jobs.push(Job {
            id,
            title: title.clone(),
            state: JobState::Running,
            progress: Arc::clone(&progress),
            started: Instant::now(),
            error: None,
        });
        let thread_name = format!("pointforge-job-{id}");
        let builder = std::thread::Builder::new().name(thread_name);
        let spawned = builder.spawn(move || {
            let result = if worker.is_cancelled() {
                Err(Error::Cancelled)
            } else {
                f(&worker)
            };
            let _ = tx.send(Completion { id, result });
        });
        if let Err(e) = spawned {
            let _ = self.done_tx.send(Completion {
                id,
                result: Err(Error::Other(format!("cannot start worker thread: {e}"))),
            });
        }
        id
    }

    pub fn cancel(&self, id: JobId) {
        if let Some(job) = self.jobs.iter().find(|j| j.id == id) {
            job.progress.cancel();
        }
    }

    pub fn cancel_all(&self) {
        self.jobs.iter().for_each(|j| j.progress.cancel());
    }

    /// Drains completions without blocking.
    pub fn poll(&mut self) -> Vec<(JobId, Result<JobOutcome>)> {
        let mut out = Vec::new();
        while let Ok(c) = self.done_rx.try_recv() {
            if let Some(job) = self.jobs.iter_mut().find(|j| j.id == c.id) {
                match &c.result {
                    Ok(_) => job.state = JobState::Finished,
                    Err(Error::Cancelled) => job.state = JobState::Cancelled,
                    Err(e) => {
                        job.state = JobState::Failed;
                        job.error = Some(e.to_string());
                    }
                }
                job.progress.set_done(job.progress.total());
            }
            out.push((c.id, c.result));
        }
        out
    }

    pub fn jobs(&self) -> &[Job] {
        &self.jobs
    }

    pub fn running(&self) -> impl Iterator<Item = &Job> {
        self.jobs.iter().filter(|j| j.state == JobState::Running)
    }

    pub fn is_busy(&self) -> bool {
        self.jobs.iter().any(|j| j.state == JobState::Running)
    }

    /// Removes finished jobs older than `keep`, keeping the list short.
    pub fn prune(&mut self, keep: Duration) {
        self.jobs.retain(|j| {
            j.state == JobState::Running || j.started.elapsed() < keep || j.error.is_some()
        });
    }

    pub fn clear_finished(&mut self) {
        self.jobs.retain(|j| j.state == JobState::Running);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration as StdDuration;

    #[test]
    fn progress_fraction_is_clamped() {
        let p = Progress::new(10);
        p.advance(4);
        assert!((p.fraction() - 0.4).abs() < 1e-6);
        p.advance(100);
        assert_eq!(p.fraction(), 1.0);
    }

    #[test]
    fn cancelled_job_reports_cancelled() {
        let mut tm = TaskManager::new();
        let id = tm.spawn("cancel me", |p| {
            p.cancel();
            p.check()?;
            Ok(JobOutcome::None)
        });
        let deadline = Instant::now() + StdDuration::from_secs(5);
        while tm.is_busy() && Instant::now() < deadline {
            tm.poll();
            std::thread::sleep(StdDuration::from_millis(5));
        }
        let job = tm.jobs().iter().find(|j| j.id == id).unwrap();
        assert_eq!(job.state, JobState::Cancelled);
    }

    #[test]
    fn successful_job_yields_payload() {
        let mut tm = TaskManager::new();
        tm.spawn("report", |p| {
            p.set_stage("halfway");
            Ok(JobOutcome::Report("ok".into()))
        });
        let deadline = Instant::now() + StdDuration::from_secs(5);
        let mut got = None;
        while got.is_none() && Instant::now() < deadline {
            for (_, r) in tm.poll() {
                got = Some(r);
            }
            std::thread::sleep(StdDuration::from_millis(5));
        }
        match got.expect("job completed") {
            Ok(JobOutcome::Report(s)) => assert_eq!(s, "ok"),
            other => panic!("unexpected outcome: {other:?}"),
        }
    }
}
