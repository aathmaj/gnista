//! Central error type, reported through modal notifications instead of panics.

use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("I/O error on {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("unsupported file format for {path}: {detail}")]
    UnsupportedFormat { path: PathBuf, detail: String },

    #[error("could not parse {format} file {path}: {detail}")]
    Parse {
        format: String,
        path: PathBuf,
        detail: String,
    },

    #[error("las/laz error: {0}")]
    Las(String),

    #[error("COPC error: {0}")]
    Copc(String),

    #[error("E57 error: {0}")]
    E57(String),

    #[error("PLY error: {0}")]
    Ply(String),

    #[error("CSV error: {0}")]
    Csv(String),

    #[error("invalid input: {0}")]
    Invalid(String),

    #[error("out of memory while {context}")]
    OutOfMemory { context: String },

    #[error("operation cancelled")]
    Cancelled,

    #[error("{0}")]
    Other(String),
}

impl Error {
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }

    pub fn invalid(msg: impl Into<String>) -> Self {
        Self::Invalid(msg.into())
    }
}

/// Result alias used across the app.
pub type Result<T> = std::result::Result<T, Error>;

/// Wraps `anyhow`/other errors into the app error type.
impl From<anyhow::Error> for Error {
    fn from(e: anyhow::Error) -> Self {
        Self::Other(e.to_string())
    }
}

impl From<std::io::Error> for Error {
    fn from(source: std::io::Error) -> Self {
        Self::Io {
            path: PathBuf::new(),
            source,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_are_human_readable() {
        let e = Error::invalid("bad column count");
        assert_eq!(e.to_string(), "invalid input: bad column count");
        let e = Error::io(PathBuf::from("a.las"), std::io::Error::other("nope"));
        assert!(e.to_string().contains("a.las"));
    }
}
