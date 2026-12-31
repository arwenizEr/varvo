//! Varvo: disk-native memory for AI agents.

#[doc(hidden)] // its public items are re-exported at the crate root, the stable path
#[doc(hidden)] // its public items are re-exported at the crate root, the stable path
pub mod crypto;
pub mod brief;
pub mod cold;
pub mod format;
mod cachefile;
mod delete;
mod encrypt;
mod entries;
mod guest;
mod journal;
mod migrate;
mod locator;
mod model;
#[doc(hidden)] // its public items are re-exported at the crate root, the stable path
pub mod lookups;
pub mod manifest;
#[doc(hidden)] // its public items are re-exported at the crate root, the stable path
pub mod memory;
#[doc(hidden)] // its public items are re-exported at the crate root, the stable path
pub mod os_io;
#[doc(hidden)] // its public items are re-exported at the crate root, the stable path
pub mod sleep;
#[doc(hidden)] // its public items are re-exported at the crate root, the stable path
pub mod meter;
#[doc(hidden)] // its public items are re-exported at the crate root, the stable path
pub mod snapshot;
#[doc(hidden)] // its public items are re-exported at the crate root, the stable path
pub mod store;
#[doc(hidden)] // its public items are re-exported at the crate root, the stable path
pub mod toolcache;
#[doc(hidden)] // its public items are re-exported at the crate root, the stable path
pub mod unique;
pub mod watch;
#[doc(hidden)] // its public items are re-exported at the crate root, the stable path
pub mod strength;
#[doc(hidden)] // its public items are re-exported at the crate root, the stable path
pub mod surprise;
#[doc(hidden)] // its public items are re-exported at the crate root, the stable path
pub mod tokens;
pub mod kv;

pub use crypto::Key;
pub use cold::{ColdArchive, ColdFolder, ColdReport};
pub use delete::files_holding;
pub use encrypt::EncryptReport;
pub use migrate::MigrateReport;
pub use manifest::{BriefParams, CostParams, Manifest, ToolCache};
pub use lookups::cache_key;
pub use meter::{MeterFile, Tokenizer, Usage};
pub use lookups::{Context, Form};
pub use toolcache::{file_anchors, ToolCall, ToolResult};
pub use brief::{scope_term, Brief};
pub use snapshot::SnapshotReport;
pub use unique::Unique;
pub use memory::{Filter, Hit, NewMemory, RecallOpts, Reranker};
pub use store::{ClusterInfo, Pending, Store};
pub use sleep::{marked_strings, Dialogue, Gister, Keep, SleepReport, Truncate};
pub use surprise::{Action, Judge, Keyed, Outcome};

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
    /// Refused by a trust rule.
    Trust(&'static str),
    /// No live memory with that id.
    NotFound,
    /// A rewrite named a version that is no longer the memory's current one.
    Stale,
    /// A committed transaction failed to apply; close and reopen the store to finish it.
    NeedsRecovery,
    /// Record larger than `segments.max_record_bytes`.
    TooLarge,
    /// Only the owner program can do this (sleep, creating clusters); this one is a guest.
    Guest,
    /// The store is encrypted: open it with its key (`Store::open_with_key`).
    KeyNeeded,
    /// That key doesn't open this store.
    WrongKey,
    /// An offloaded archive file could not be read: no cold archive is set, or its copy is
    /// missing or not the file that was offloaded. The text names the file.
    Cold(String),
}

/// The variant's name first (the guide's troubleshooting table is keyed by it), then what happened.
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "Io: {e}"),
            Error::Format(e) => write!(f, "Format: a file failed its checks ({e:?})"),
            Error::Manifest(m) => write!(f, "Manifest: {m}"),
            Error::Locked => write!(f, "Locked: another program holds the store's lock (join it as a guest, or close the other program)"),
            Error::Exists => write!(f, "Exists: the folder is not empty"),
            Error::NoSuchCluster(n) => write!(f, "NoSuchCluster: cluster {n} does not exist"),
            Error::Closed => write!(f, "Closed: the store was closed, or a writer thread stopped, before the operation finished"),
            Error::BadInput(m) => write!(f, "BadInput: {m}"),
            Error::Trust(m) => write!(f, "Trust: {m}"),
            Error::NotFound => write!(f, "NotFound: no live memory has that id"),
            Error::Stale => write!(f, "Stale: the version named is no longer the current one"),
            Error::NeedsRecovery => write!(f, "NeedsRecovery: a committed change failed to apply; close and reopen the store to finish it"),
            Error::TooLarge => write!(f, "TooLarge: the record is bigger than segments.max_record_bytes"),
            Error::Guest => write!(f, "Guest: only the program that owns the store can do this"),
            Error::KeyNeeded => write!(f, "KeyNeeded: the store is encrypted; open it with its key"),
            Error::WrongKey => write!(f, "WrongKey: that key doesn't open this store"),
            Error::Cold(m) => write!(f, "Cold: {m}"),
        }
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
