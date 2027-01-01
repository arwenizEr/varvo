//! `MANIFEST`: the store's identity and every tunable parameter.

use crate::format::{crc, EmbedSpec, Id, ENC_F16, ENC_I8, FORMAT_MAJOR, FORMAT_MINOR};
use crate::os_io::atomic_replace;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use sha2::{Digest, Sha256};
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub format: String,
    pub format_major: u16,
    pub format_minor: u16,
    pub store_id: String,
    pub created_at: i64,
    pub embedding: EmbeddingParams,
    pub clusters: ClusterParams,
    pub recall: RecallParams,
    pub segments: SegmentParams,
    #[serde(default)]
    pub archive: ArchiveParams,
    pub strength: StrengthParams,
    pub surprise: SurpriseParams,
    pub cache: CacheParams,
    pub durability: DurabilityParams,
    pub helper_model: HelperModelParams,
    pub focus: FocusParams,
    #[serde(default)]
    pub sleep: SleepParams,
    /// Encryption at rest: the wrapped data key; none for a plain store.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encryption: Option<crate::crypto::Encryption>,
    /// The resume brief.
    #[serde(default)]
    pub brief: BriefParams,
    /// Prices for the meter's estimates; none by default: Varvo never ships a price.
    #[serde(default, skip_serializing_if = "CostParams::is_empty")]
    pub cost: CostParams,
    /// The token-vector cache of late-interaction rerankers.
    #[serde(default)]
    pub tokens: TokensParams,
    /// The per-memory KV caches a reader keeps.
    #[serde(default)]
    pub kv: KvParams,
}

/// The KV caches (`kv/`): their budget. They keep the token cache's free-space floor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct KvParams {
    /// The most the KV files may hold, in MB; 0 turns them off.
    pub cache_mb: u64,
}

impl Default for KvParams {
    fn default() -> Self {
        KvParams { cache_mb: 4096 }
    }
}

/// The token-vector cache (`tokens/`): its budget, its batches, and the free space it never takes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TokensParams {
    /// The most the cache may hold, in MB; 0 turns it off.
    pub cache_mb: u64,
    /// New vectors are written once this many MB wait in RAM.
    pub batch_mb: u64,
    /// The largest file sleep's merges write.
    pub generation_mb: u64,
    /// The cache never leaves less free space on its disk than the larger of these.
    pub free_floor_percent: f64,
    pub free_floor_mb: u64,
}

impl Default for TokensParams {
    fn default() -> Self {
        TokensParams { cache_mb: 1024, batch_mb: 4, generation_mb: 64, free_floor_percent: 5.0, free_floor_mb: 2048 }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BriefParams {
    /// The lowest trust a source may have: a brief opens every session, so no page reaches it.
    pub min_trust: u8,
    pub max_tokens: u64,
    pub max_sources: usize,
    /// This many memories written or changed in the scope since make the brief stale.
    pub refresh_after: usize,
}

impl Default for BriefParams {
    fn default() -> Self {
        BriefParams { min_trust: 2, max_tokens: 800, max_sources: 50, refresh_after: 20 }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CostParams {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_per_million_tokens: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub helper_input_per_million_tokens: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub helper_output_per_million_tokens: Option<f64>,
}

impl CostParams {
    fn is_empty(&self) -> bool {
        *self == CostParams::default()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingParams {
    pub model_id: String,
    pub dims: u16,
    pub encoding: String,
    pub metric: String,
    /// The model a change in progress moves to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next: Option<Box<EmbeddingParams>>,
    /// Seed of the rotation applied to every embedding before it is stored; none: embeddings are stored as given.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation: Option<u64>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClusterParams {
    pub target_records: u32,
    pub split_at: u32,
    pub merge_below: u32,
    pub probe: u32,
    pub boundary_margin: f64,
    /// λ of the spill rule; absent in older stores, which keep the margin rule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spill_weight: Option<f64>,
    /// Lowest cluster number never used; zero in stores written before it existed.
    #[serde(default)]
    pub next_no: u32,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecallParams {
    pub meaning_weight: f64,
    #[serde(default = "default_strength_weight")]
    pub strength_weight: f64,
    #[serde(default = "default_strength_offset")]
    pub strength_offset: f64,
    #[serde(default = "default_exact_term_clusters")]
    pub exact_term_clusters: u32,
    /// An encrypted store's RAM for decrypted cache pages.
    #[serde(default = "default_decrypted_pages_mb")]
    pub decrypted_pages_mb: u64,
    /// Bits per dimension of each cluster's vectors file: 8, or 4 with a rescore.
    #[serde(default = "default_vector_bits")]
    pub vector_bits: u8,
    /// With 4-bit vectors, how many candidates recall rescores from their records.
    #[serde(default = "default_rescore")]
    pub rescore: u32,
    /// Context assembly keeps the memories the last context also had in their order, first, so a
    /// model's cached prompt prefix reaches further.
    #[serde(default)]
    pub context_keep_order: bool,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SegmentParams {
    pub seal_bytes: u64,
    pub max_record_bytes: u32,
    #[serde(default = "default_compact_below")]
    pub compact_below: f64,
    #[serde(default = "default_compact_open_bytes")]
    pub compact_open_bytes: u64,
    #[serde(default = "default_cache_rewrite_share")]
    pub cache_rewrite_share: f64,
    /// Record bytes since their clusters' caches were saved, over the store, past which the
    /// most-changed clusters are written too: a bound on the RAM those records take after open.
    #[serde(default = "default_cache_unsaved_mb")]
    pub cache_unsaved_mb: u64,
}
/// Archive files: the size at which the next one starts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchiveParams {
    pub file_mb: u64,
}
impl Default for ArchiveParams {
    fn default() -> Self {
        ArchiveParams { file_mb: 64 }
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrengthParams {
    pub decay: f64,
    pub clock: String,
    pub idle_cap_seconds: u64,
    pub level_thresholds: [f64; 3],
    #[serde(default = "default_importance_boost")]
    pub importance_boost: f64,
    /// Whether each hit recall returns counts as a use. Off, only `used`, a detail read and a
    /// confirming update count, so strength follows what the agent actually used.
    #[serde(default = "default_recall_counts")]
    pub recall_counts: bool,
}

// Defaults for fields added after the first stores were written.
fn default_strength_weight() -> f64 {
    0.0 // at every weight measured, strength in the score lowered retrieval
}
fn default_strength_offset() -> f64 {
    5.5
}
fn default_exact_term_clusters() -> u32 {
    8
}
fn default_decrypted_pages_mb() -> u64 {
    256
}
/// A `MANIFEST` from before 4-bit vectors files keeps 8 bits; `Manifest::new` gives a new store 4.
fn default_answer_similarity() -> f64 {
    0.9
}
fn default_vector_bits() -> u8 {
    8
}
fn default_rescore() -> u32 {
    50
}
fn default_compact_below() -> f64 {
    0.5
}
fn default_cache_unsaved_mb() -> u64 {
    16
}
fn default_cache_rewrite_share() -> f64 {
    0.25
}
fn default_compact_open_bytes() -> u64 {
    1 << 20
}
fn default_importance_boost() -> f64 {
    0.5
}
fn default_recall_counts() -> bool {
    true
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurpriseParams {
    pub fast_threshold: f64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CacheParams {
    pub default_ttl_seconds: u64,
    /// The cosine at which a question put another way gets a cached answer.
    #[serde(default = "default_answer_similarity")]
    pub answer_similarity: f64,
    /// The tools whose results may be cached; none by default.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tools: BTreeMap<String, ToolCache>,
}

/// One tool that may be cached: its version (part of the key, so a new version misses) and how
/// long a result, and an empty result, stay valid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCache {
    #[serde(default)]
    pub version: String,
    pub ttl_seconds: u64,
    #[serde(default = "default_empty_ttl")]
    pub empty_ttl_seconds: u64,
}

fn default_empty_ttl() -> u64 {
    300
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DurabilityParams {
    pub group_commit_ms: u64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HelperModelParams {
    pub default: String,
    /// Tokens a sleep may spend on helper-model calls, input and output; none: no limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens_per_sleep: Option<u64>,
    /// A memory shorter than this doesn't fade: a model call would cost more than it saves.
    #[serde(default = "default_min_tokens")]
    pub min_tokens: u64,
}

fn default_min_tokens() -> u64 {
    50
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SleepParams {
    pub merge_similarity: f64,
    /// A cluster's due fades wait until this many are due.
    #[serde(default = "default_fade_batch")]
    pub fade_batch: u32,
    /// ...or until a due memory's strength is this far below the threshold it crossed.
    #[serde(default = "default_fade_slack")]
    pub fade_slack: f64,
    /// The most fades or merges one transaction, and so one pause of the writers, holds.
    #[serde(default = "default_max_per_pause")]
    pub max_per_pause: u32,
}

fn default_fade_batch() -> u32 {
    8
}
fn default_fade_slack() -> f64 {
    0.35
}
fn default_max_per_pause() -> u32 {
    1000
}

impl Default for SleepParams {
    fn default() -> Self {
        SleepParams { merge_similarity: 0.85, fade_batch: default_fade_batch(), fade_slack: default_fade_slack(), max_per_pause: default_max_per_pause() }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FocusParams {
    pub max_entries: u32,
}

impl Manifest {
    /// A new store's manifest with the default (often provisional) values.
    pub fn new(model_id: &str, dims: u16, store_id: Id, created_at: i64) -> Self {
        Manifest {
            format: "varvo".into(),
            format_major: FORMAT_MAJOR,
            format_minor: FORMAT_MINOR,
            store_id: uuid::Uuid::from_bytes(store_id).to_string(),
            created_at,
            embedding: EmbeddingParams { model_id: model_id.into(), dims, encoding: "int8".into(), metric: "cosine".into(), next: None, rotation: Some(u64::from_le_bytes(store_id[8..].try_into().unwrap())) },
            clusters: ClusterParams { target_records: 512, split_at: 1024, merge_below: 64, probe: 16, boundary_margin: 0.01, spill_weight: Some(1.0), next_no: 1 },
            recall: RecallParams { meaning_weight: 0.7, strength_weight: default_strength_weight(), strength_offset: default_strength_offset(), exact_term_clusters: default_exact_term_clusters(), decrypted_pages_mb: default_decrypted_pages_mb(), vector_bits: 4, rescore: default_rescore(), context_keep_order: false },
            segments: SegmentParams { seal_bytes: 8 << 20, max_record_bytes: 1 << 20, compact_below: default_compact_below(), compact_open_bytes: default_compact_open_bytes(), cache_rewrite_share: default_cache_rewrite_share(), cache_unsaved_mb: default_cache_unsaved_mb() },
            archive: ArchiveParams::default(),
            strength: StrengthParams { decay: 0.5, clock: "agent".into(), idle_cap_seconds: 1800, level_thresholds: [-5.1, -5.9, -6.6], importance_boost: default_importance_boost(), recall_counts: default_recall_counts() },
            surprise: SurpriseParams { fast_threshold: 0.02 },
            cache: CacheParams { default_ttl_seconds: 604_800, answer_similarity: default_answer_similarity(), tools: BTreeMap::new() },
            durability: DurabilityParams { group_commit_ms: 100 },
            helper_model: HelperModelParams { default: "local".into(), max_tokens_per_sleep: None, min_tokens: default_min_tokens() },
            focus: FocusParams { max_entries: 64 },
            sleep: SleepParams::default(),
            tokens: TokensParams::default(),
            kv: KvParams::default(),
            encryption: None,
            brief: BriefParams::default(),
            cost: CostParams::default(),
        }
    }

    pub fn store_id(&self) -> Id {
        *uuid::Uuid::parse_str(&self.store_id).expect("validated on load").as_bytes()
    }

    pub fn embed_spec(&self) -> EmbedSpec {
        let encoding = if self.embedding.encoding == "int8" { ENC_I8 } else { ENC_F16 };
        EmbedSpec { dims: self.embedding.dims, encoding }
    }

    /// First 8 bytes of SHA-256 of the embedding model id.
    pub fn model_hash(&self) -> [u8; 8] {
        Sha256::digest(self.embedding.model_id.as_bytes())[..8].try_into().unwrap()
    }

    /// The JSON with the checksum line last before the closing brace.
    pub fn to_bytes(&self) -> Vec<u8> {
        let json = serde_json::to_string_pretty(self).expect("plain data");
        let mut s = json.strip_suffix("\n}").expect("an object").to_string();
        s.push_str(",\n");
        let c = crc(&[s.as_bytes()]);
        s.push_str(&format!("  \"checksum\": \"crc32c:{c:08x}\"\n}}\n"));
        s.into_bytes()
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        Self::parse(b, false)
    }

    /// A Silt store's `MANIFEST`, for `migrate` only.
    pub(crate) fn from_silt_bytes(b: &[u8]) -> Result<Self, String> {
        Self::parse(b, true)
    }

    fn parse(b: &[u8], silt: bool) -> Result<Self, String> {
        let text = std::str::from_utf8(b).map_err(|e| e.to_string())?;
        let at = text.rfind("\"checksum\"").ok_or("no checksum")?;
        let line_start = text[..at].rfind('\n').map_or(0, |i| i + 1);
        let line_end = text[at..].find('\n').map(|i| at + i).ok_or("checksum line not followed by }")?;
        if text[line_end..].trim() != "}" {
            return Err("checksum line is not the last field".into());
        }
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if v["checksum"].as_str() != Some(&format!("crc32c:{:08x}", crc(&[&text.as_bytes()[..line_start]]))) {
            return Err("checksum mismatch".into());
        }
        let m: Manifest = serde_json::from_value(v).map_err(|e| e.to_string())?;
        if m.format == "silt" && !silt {
            return Err("a store in Silt's format, Varvo's earlier name: copy it into Varvo's with `varvo migrate <store> <new folder>`".into());
        }
        if (m.format != "varvo" && !(silt && m.format == "silt")) || m.format_major != FORMAT_MAJOR {
            return Err(format!("not a varvo {FORMAT_MAJOR}.x store"));
        }
        if uuid::Uuid::parse_str(&m.store_id).is_err() || !["float16", "int8"].contains(&m.embedding.encoding.as_str()) {
            return Err("bad store_id or embedding encoding".into());
        }
        Ok(m)
    }

    /// Reads `MANIFEST`, falling back to `MANIFEST.bak` (and restoring `MANIFEST` from it).
    pub fn load(root: &Path) -> Result<Self, String> {
        let read = |name: &str| std::fs::read(root.join(name)).map_err(|e| e.to_string()).and_then(|b| Self::from_bytes(&b));
        match read("MANIFEST") {
            Ok(m) => {
                let main = std::fs::read(root.join("MANIFEST")).map_err(|e| e.to_string())?;
                if std::fs::read(root.join("MANIFEST.bak")).ok().as_ref() != Some(&main) {
                    let _ = atomic_replace(&root.join("tmp"), &root.join("MANIFEST.bak"), &main); // a repair: a read-only store still opens
                }
                Ok(m)
            }
            Err(main) => {
                let m = read("MANIFEST.bak").map_err(|bak| format!("MANIFEST: {main}; MANIFEST.bak: {bak}"))?;
                let _ = atomic_replace(&root.join("tmp"), &root.join("MANIFEST"), &m.to_bytes()); // likewise
                Ok(m)
            }
        }
    }

    /// Replaces `MANIFEST`, then `MANIFEST.bak`, so one of them is always whole.
    pub fn save(&self, root: &Path) -> std::io::Result<()> {
        let b = self.to_bytes();
        atomic_replace(&root.join("tmp"), &root.join("MANIFEST"), &b)?;
        atomic_replace(&root.join("tmp"), &root.join("MANIFEST.bak"), &b)
    }

    /// A writer must not touch a store from a newer minor version (compaction could drop its data).
    pub fn writable(&self) -> bool {
        self.format_minor <= crate::format::FORMAT_MINOR_MAX
    }
}
