//! Silt: disk-native memory for AI agents. Format spec: docs/SPEC.md.

pub mod format;
pub mod manifest;
pub mod memory;
pub mod os_io;
pub mod store;

pub use manifest::Manifest;
pub use memory::{Hit, NewMemory, RecallOpts};
pub use store::{ClusterInfo, Pending, Store};

use std::fmt;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Format(format::FormatError),
    Manifest(String),
    /// Another program holds the store lock.
    Locked,
    /// `create` on a folder that is not empty.
    Exists,
    NoSuchCluster(u32),
    /// The store was closed, or a writer thread stopped, before the operation finished.
    Closed,
    BadInput(&'static str),
    /// Record larger than `segments.max_record_bytes`.
    TooLarge,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<format::FormatError> for Error {
    fn from(e: format::FormatError) -> Self {
        Error::Format(e)
    }
}
