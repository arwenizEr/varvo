//! The tool cache (SPEC "Tool cache"): a tool's result reused for the same call, and dropped once
//! a file or tag it depends on changes. Only tools listed in `cache.tools` are cached.

use crate::format::*;
use crate::store::{now_micros, Store};
use crate::{Error, NewMemory};
use std::path::Path;

type Result<T, E = Error> = std::result::Result<T, E>;

/// One call of a tool: its name, its arguments (JSON, or any text), and where it ran.
#[derive(Debug, Clone, Copy)]
pub struct ToolCall<'a> {
    pub tool: &'a str,
    pub args: &'a str,
    /// What else changes the answer: a working folder, a commit. Empty if nothing.
    pub env: &'a str,
}

/// A cached result: its text, or `None` for a call that returned nothing.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolResult {
    pub text: Option<String>,
    pub memory_id: Id,
}

/// Arguments in one form: JSON written back compactly with sorted keys, else whitespace collapsed.
pub fn normalize_args(args: &str) -> String {
    match serde_json::from_str::<serde_json::Value>(args) {
        Ok(v) => v.to_string(), // serde_json's maps are sorted by key (no preserve_order feature)
        Err(_) => args.split_whitespace().collect::<Vec<_>>().join(" "),
    }
}

/// A tag's keyword term: `tag:` and the name, lowercase.
fn tag_term(tag: &str) -> String {
    format!("tag:{}", tag.trim().to_lowercase())
}

/// A file's (size, modification time in µs), or `None` if it can't be read.
fn stat(path: &Path) -> Option<(u64, i64)> {
    let m = std::fs::metadata(path).ok()?;
    let t = m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_micros() as i64;
    Some((m.len(), t))
}

/// Files as anchors or validators (SPEC "Anchors", "Tool cache"): each path with its size and
/// modification time in µs, `"size": null` for a file that is not there.
pub fn file_anchors(paths: &[&Path]) -> serde_json::Value {
    paths
        .iter()
        .map(|p| match stat(p) {
            Some((size, mtime)) => serde_json::json!({"path": p.to_string_lossy(), "size": size, "mtime": mtime}),
            None => serde_json::json!({"path": p.to_string_lossy(), "size": null}),
        })
        .collect()
}

/// Whether any file in a list made by `file_anchors` changed, appeared or went.
pub fn files_changed(list: &serde_json::Value) -> bool {
    list.as_array().into_iter().flatten().any(|f| f["path"].as_str().map(Path::new).and_then(stat) != f["size"].as_u64().zip(f["mtime"].as_i64()))
}

impl Store {
    fn tool_key(&self, call: &ToolCall) -> Result<([u8; 32], &crate::manifest::ToolCache)> {
        let t = self.manifest().cache.tools.get(call.tool).ok_or(Error::BadInput("this tool is not in cache.tools"))?;
        let key = crate::lookups::cache_key("varvo.tool", &format!("{}\0{}\0{}\0{}", call.tool, t.version, normalize_args(call.args), call.env));
        Ok((key, t))
    }

    /// Caches a tool's result (`None`: it returned nothing), valid while each file in `depends_on`
    /// keeps its size and modification time and no tag in `tags` is invalidated. `embedding` places
    /// it; the result's or the call's will do. Replaces an older result for the same call.
    pub fn tool_put(&self, call: &ToolCall, result: Option<&str>, embedding: &[f32], depends_on: &[&Path], tags: &[&str]) -> Result<Id> {
        let (key, t) = self.tool_key(call)?;
        let validators = file_anchors(depends_on);
        let mut prov = serde_json::json!({"tool": call.tool, "validators": validators, "tags": tags});
        if result.is_none() {
            prov["empty"] = serde_json::json!(true);
        }
        let ttl = if result.is_some() { t.ttl_seconds } else { t.empty_ttl_seconds };
        let text = result.unwrap_or("");
        let old = self.inner.locator.read().unwrap().cache_keys.get(&key).copied();
        let m = NewMemory {
            text: text.into(),
            embedding: embedding.to_vec(),
            class: CLASS_CACHE,
            source_kind: 2,
            trust: 1,
            provenance: prov.to_string(),
            cache_key: Some(key),
            terms: tags.iter().map(|t| tag_term(t)).collect(),
            ttl_seconds: Some(ttl),
            ..Default::default()
        };
        let (id, p) = self.write(&m)?;
        p.wait()?;
        if let Some(old) = old.filter(|o| *o != id) {
            let _ = self.delete(old); // the older result for this call; already gone is fine
        }
        Ok(id)
    }

    /// The cached result of this call, if it is live, unexpired, and every file it depends on is
    /// unchanged.
    pub fn tool_get(&self, call: &ToolCall) -> Result<Option<ToolResult>> {
        let (key, t) = self.tool_key(call)?;
        // a result cached before a store was migrated from Silt is held under Silt's key
        let hit = match self.tool_lookup(key)? {
            None => self.tool_lookup(crate::lookups::cache_key("silt.tool", &format!("{}\0{}\0{}\0{}", call.tool, t.version, normalize_args(call.args), call.env)))?,
            hit => hit,
        };
        self.inner.meter.add(if hit.is_some() { "tool_cache_hits" } else { "tool_cache_misses" }, 1);
        Ok(hit)
    }

    fn tool_lookup(&self, key: [u8; 32]) -> Result<Option<ToolResult>> {
        let Some(id) = self.inner.locator.read().unwrap().cache_keys.get(&key).copied() else { return Ok(None) };
        let Some((_, _, v)) = self.current(id)? else { return Ok(None) };
        if v.class != CLASS_CACHE || v.body.cache_key != Some(key) || (v.expires_at != 0 && v.expires_at <= now_micros()) {
            return Ok(None);
        }
        let prov: serde_json::Value = serde_json::from_str(v.body.provenance.as_deref().unwrap_or("{}")).unwrap_or_default();
        if files_changed(&prov["validators"]) {
            return Ok(None); // a file changed, appeared or went
        }
        let empty = prov["empty"].as_bool().unwrap_or(false);
        Ok(Some(ToolResult { text: (!empty).then(|| v.body.text.unwrap_or_default()), memory_id: id }))
    }

    /// Deletes every live cached result holding this tag; returns how many.
    pub fn tool_invalidate(&self, tag: &str) -> Result<usize> {
        let ids = self.with_term(&tag_term(tag))?;
        let mut n = 0;
        for id in ids {
            if self.current(id)?.is_some_and(|(_, _, v)| v.class == CLASS_CACHE) {
                self.delete(id)?;
                n += 1;
            }
        }
        Ok(n)
    }

    /// The cached result of `call`, or `run()`'s, which is then cached: `run` returns the result
    /// (`None` for nothing), the files it depends on and its tags.
    #[allow(clippy::type_complexity)]
    pub fn tool_cached(&self, call: &ToolCall, embedding: &[f32], run: impl FnOnce() -> Result<(Option<String>, Vec<std::path::PathBuf>, Vec<String>)>) -> Result<Option<String>> {
        if let Some(hit) = self.tool_get(call)? {
            return Ok(hit.text);
        }
        let (result, files, tags) = run()?;
        let files: Vec<&Path> = files.iter().map(|p| p.as_path()).collect();
        let tags: Vec<&str> = tags.iter().map(String::as_str).collect();
        self.tool_put(call, result.as_deref(), embedding, &files, &tags)?;
        Ok(result)
    }
}
