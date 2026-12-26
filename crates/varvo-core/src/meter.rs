//! The meter (SPEC "Meter"): what a store saved and spent, in per-program counter files. Counting
//! never fails an operation: a store whose `meter/` can't be written works, uncounted.

use crate::format::new_id;
use crate::os_io::{atomic_replace, try_lock};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, RwLock};

/// A token counter the caller supplies; without one, characters ÷ 4, rounded up.
pub type Tokenizer = Box<dyn Fn(&str) -> usize + Send + Sync>;

pub(crate) struct Meter {
    dir: PathBuf,
    pub(crate) id: String,
    opened_at: i64,
    counters: Mutex<BTreeMap<String, u64>>,
    tokenizer: RwLock<Option<Tokenizer>>,
    /// The stable part's hash of this program's last context, for `stable_prefix_reused`.
    last_stable: Mutex<Option<u32>>,
    /// Held while the program runs, so the owner folds the file only once it has gone.
    _lock: Option<File>,
}

impl Meter {
    pub(crate) fn start(root: &Path) -> Meter {
        let (dir, id) = (root.join("meter"), crate::store::hex16(&new_id()));
        let lock = fs::create_dir_all(&dir).ok().and_then(|_| File::create(dir.join(format!("{id}.lock"))).ok()).filter(|f| try_lock(f).unwrap_or(false));
        Meter { dir, id, opened_at: crate::store::now_micros(), counters: Mutex::default(), tokenizer: RwLock::new(None), last_stable: Mutex::new(None), _lock: lock }
    }

    pub(crate) fn add(&self, counter: &str, n: u64) {
        if n > 0 {
            *self.counters.lock().unwrap().entry(counter.into()).or_default() += n;
        }
    }

    /// Counts one `name` that took `us` microseconds, in its histogram's bucket (SPEC "Meter").
    pub(crate) fn observe(&self, name: &str, us: u64) {
        let bucket = BOUNDS_US.iter().find(|b| us <= **b).map_or("inf".to_string(), |b| b.to_string());
        let mut c = self.counters.lock().unwrap();
        *c.entry(format!("{name}_us_le_{bucket}")).or_default() += 1;
        *c.entry(format!("{name}_us_sum")).or_default() += us;
    }

    pub(crate) fn tokens(&self, text: &str) -> u64 {
        match &*self.tokenizer.read().unwrap() {
            Some(f) => f(text) as u64,
            None => text.chars().count().div_ceil(4) as u64,
        }
    }

    pub(crate) fn set_tokenizer(&self, f: Option<Tokenizer>) {
        *self.tokenizer.write().unwrap() = f;
    }

    /// Counts a context, and whether its stable part is the same as this program's last one.
    pub(crate) fn context(&self, stable_hash: u32) {
        self.add("contexts", 1);
        let mut last = self.last_stable.lock().unwrap();
        if *last == Some(stable_hash) {
            self.add("stable_prefix_reused", 1);
        }
        *last = Some(stable_hash);
    }

    /// Writes this program's file. Errors are ignored: the counts are not data.
    pub(crate) fn save(&self) {
        if self._lock.is_none() {
            return;
        }
        let counters = self.counters.lock().unwrap().clone();
        let tokenizer = if self.tokenizer.read().unwrap().is_some() { "caller" } else { "chars/4" };
        let file = MeterFile { program: self.id.clone(), opened_at: self.opened_at, tokenizer: tokenizer.into(), counters, folded: Vec::new() };
        let _ = atomic_replace(&self.dir, &self.dir.join(format!("{}.json", self.id)), file.encode().as_bytes());
    }
}

/// One `meter/*.json` file.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct MeterFile {
    pub program: String,
    pub opened_at: i64,
    pub tokenizer: String,
    pub counters: BTreeMap<String, u64>,
    /// `folded.json` only: the program ids already added into it.
    pub folded: Vec<String>,
}

fn crc_of(counters: &BTreeMap<String, u64>) -> u32 {
    crc32c::crc32c(serde_json::to_string(counters).unwrap().as_bytes()) // a BTreeMap serializes with its keys sorted
}

impl MeterFile {
    pub fn encode(&self) -> String {
        let mut v = serde_json::json!({"program": self.program, "opened_at": self.opened_at, "tokenizer": self.tokenizer, "counters": self.counters, "crc32c": crc_of(&self.counters)});
        if !self.folded.is_empty() {
            v["folded"] = serde_json::json!(self.folded);
        }
        v.to_string()
    }

    /// `None` for a file that doesn't parse or whose CRC doesn't match: readers skip it.
    pub fn decode(b: &[u8]) -> Option<MeterFile> {
        let v: serde_json::Value = serde_json::from_slice(b).ok()?;
        let counters: BTreeMap<String, u64> = serde_json::from_value(v.get("counters")?.clone()).ok()?;
        (v.get("crc32c")?.as_u64()? == crc_of(&counters) as u64).then_some(())?;
        Some(MeterFile {
            program: v.get("program")?.as_str()?.into(),
            opened_at: v.get("opened_at").and_then(|x| x.as_i64()).unwrap_or(0),
            tokenizer: v.get("tokenizer").and_then(|x| x.as_str()).unwrap_or("").into(),
            counters,
            folded: v.get("folded").and_then(|f| serde_json::from_value(f.clone()).ok()).unwrap_or_default(),
        })
    }
}

/// The store's meter: every valid file summed, counter by counter, and the tokenizers they used.
/// Reads files only, so it works on a store nobody has open.
pub fn read(root: &Path) -> (BTreeMap<String, u64>, Vec<String>) {
    let (mut sum, mut tokenizers) = (BTreeMap::<String, u64>::new(), Vec::new());
    for f in fs::read_dir(root.join("meter")).into_iter().flatten().flatten() {
        if f.path().extension().is_none_or(|x| x != "json") {
            continue;
        }
        let Some(m) = fs::read(f.path()).ok().and_then(|b| MeterFile::decode(&b)) else { continue };
        for (k, v) in m.counters {
            *sum.entry(k).or_default() += v;
        }
        if !m.tokenizer.is_empty() && !tokenizers.contains(&m.tokenizer) {
            tokenizers.push(m.tokenizer);
        }
    }
    (sum, tokenizers)
}

/// The owner, at sleep: adds every gone program's file into `folded.json`, then deletes it. An id
/// already in that list is deleted without being added again, so a crash between the two steps
/// counts nothing twice.
pub(crate) fn fold(root: &Path, own: &str) {
    let dir = root.join("meter");
    let path = dir.join("folded.json");
    let mut total = fs::read(&path).ok().and_then(|b| MeterFile::decode(&b)).unwrap_or(MeterFile { program: "folded".into(), ..Default::default() });
    let mut gone = Vec::new();
    for f in fs::read_dir(&dir).into_iter().flatten().flatten() {
        let name = f.file_name().to_string_lossy().into_owned();
        let Some(id) = name.strip_suffix(".lock") else { continue };
        if id == own || !File::open(f.path()).ok().is_some_and(|l| try_lock(&l).unwrap_or(false)) {
            continue; // its program still runs
        }
        gone.push(id.to_owned());
    }
    if gone.is_empty() {
        return;
    }
    let before = total.clone();
    for id in &gone {
        if total.folded.contains(id) {
            continue;
        }
        if let Some(m) = fs::read(dir.join(format!("{id}.json"))).ok().and_then(|b| MeterFile::decode(&b)) {
            for (k, v) in m.counters {
                *total.counters.entry(k).or_default() += v;
            }
            if total.tokenizer.is_empty() || total.tokenizer == m.tokenizer {
                total.tokenizer = m.tokenizer;
            } else {
                total.tokenizer = "mixed".into();
            }
        }
        total.folded.push(id.clone());
    }
    // the ids whose files are gone need no remembering
    total.folded.retain(|id| gone.contains(id) || dir.join(format!("{id}.json")).exists() || dir.join(format!("{id}.lock")).exists());
    if total != before && atomic_replace(&dir, &path, total.encode().as_bytes()).is_err() {
        return; // nothing is deleted unless the sum holds it
    }
    for id in &gone {
        for e in fs::read_dir(&dir).into_iter().flatten().flatten() {
            if e.file_name().to_string_lossy().starts_with(&format!("{id}.")) {
                let _ = fs::remove_file(e.path());
            }
        }
    }
}

/// Store-wide totals from a meter read: the counters and, when `MANIFEST` sets prices, what the
/// tokens cost. Every amount is an estimate from Varvo's own counts.
#[derive(Debug, Clone, Default)]
pub struct Usage {
    pub counters: BTreeMap<String, u64>,
    /// `"caller"`, `"chars/4"`, or both when programs differed.
    pub tokenizers: Vec<String>,
    /// `tokens_returned` at `cost.input_per_million_tokens`.
    pub recall_cost: Option<f64>,
    /// The helper model's tokens at its two prices.
    pub helper_cost: Option<f64>,
}

/// The latency histograms' bucket bounds, in microseconds (SPEC "Meter").
pub const BOUNDS_US: [u64; 13] = [250, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000, 250000, 1000000, 10000000, 60000000];
const HISTOGRAMS: [&str; 2] = ["recall", "sleep"];

/// The meter in Prometheus' text format (0.0.4): counters as `varvo_<name>_total`, the latency
/// histograms in seconds, then `gauges` as given (name without the `varvo_` prefix, value).
pub fn prometheus(u: &Usage, gauges: &[(&str, u64)]) -> String {
    let ok = |n: &str| !n.is_empty() && n.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
    let mut out = String::new();
    for (k, v) in u.counters.iter().filter(|(k, _)| ok(k) && !HISTOGRAMS.iter().any(|h| k.starts_with(&format!("{h}_us_")))) {
        out += &format!("# TYPE varvo_{k}_total counter\nvarvo_{k}_total {v}\n");
    }
    for h in HISTOGRAMS {
        let n = |k: String| *u.counters.get(&k).unwrap_or(&0);
        out += &format!("# TYPE varvo_{h}_seconds histogram\n");
        let mut seen = 0;
        for b in BOUNDS_US {
            seen += n(format!("{h}_us_le_{b}"));
            out += &format!("varvo_{h}_seconds_bucket{{le=\"{}\"}} {seen}\n", b as f64 / 1e6);
        }
        seen += n(format!("{h}_us_le_inf"));
        out += &format!("varvo_{h}_seconds_bucket{{le=\"+Inf\"}} {seen}\nvarvo_{h}_seconds_sum {}\nvarvo_{h}_seconds_count {seen}\n", n(format!("{h}_us_sum")) as f64 / 1e6);
    }
    for (g, v) in gauges.iter().filter(|(g, _)| ok(g)) {
        out += &format!("# TYPE varvo_{g} gauge\nvarvo_{g} {v}\n");
    }
    out
}

/// The meter of the store at `root`, read from its files alone (the store need not be open).
pub fn usage(root: &Path) -> Usage {
    let cost = crate::Manifest::load(root).map(|m| m.cost).unwrap_or_default();
    Usage::of(root, &cost)
}

impl Usage {
    pub(crate) fn of(root: &Path, cost: &crate::manifest::CostParams) -> Usage {
        let (counters, tokenizers) = read(root);
        let n = |k: &str| *counters.get(k).unwrap_or(&0) as f64 / 1e6;
        let recall_cost = cost.input_per_million_tokens.map(|p| n("tokens_returned") * p);
        let helper_cost = match (cost.helper_input_per_million_tokens, cost.helper_output_per_million_tokens) {
            (None, None) => None,
            (i, o) => Some(n("helper_tokens_in") * i.unwrap_or(0.0) + n("helper_tokens_out") * o.unwrap_or(0.0)),
        };
        Usage { counters, tokenizers, recall_cost, helper_cost }
    }
}
