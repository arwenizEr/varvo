//! `varvo`: look inside a store. See docs/guide/cli.md.
use serde_json::json;
use varvo_core::format::*;
use varvo_core::{Manifest, RecallOpts, Store};
use std::path::{Path, PathBuf};
use std::io::Write;
use std::process::ExitCode;

mod s3;

const USAGE: &str = "usage:
  varvo info <store>
  varvo ls <store> [--limit N]
  varvo search <store> <words...> [--k N]
  varvo show <store> <id>
  varvo export <store> [--graph [--cypher]]
  varvo verify <store>
  varvo log <store> [--limit N]
  varvo forget <store> <id>
  varvo repair <store>
  varvo meter <store> [--prometheus]
  varvo set <store> <setting> <value>
  varvo import <store> <file.jsonl> [--max-trust N]
  varvo snapshot <store> <folder | s3://bucket/prefix>
  varvo restore s3://bucket/prefix <new-folder>
  varvo archive-offload <store> <folder | s3://bucket/prefix>
  varvo archive-fetch <store>
  varvo change-key <store>
  varvo encrypt <store> <new-folder>
  varvo migrate <silt-store> <new-folder>

An encrypted store's key comes from VARVO_PASSPHRASE, or from VARVO_KEY_FILE (32 bytes, or 64 hex
digits); change-key and encrypt take the new one from VARVO_NEW_PASSPHRASE or VARVO_NEW_KEY_FILE.";

const CLASSES: [&str; 4] = ["normal", "pinned", "cache", "episode"];
const SOURCES: [&str; 6] = ["user", "agent", "tool", "web", "derived", "system"];

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(cmd), Some(root)) = (args.first(), args.get(1)) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let root = PathBuf::from(root);
    // offloaded archive files are fetched from where their stubs say: a folder or S3
    varvo_core::cold::set_default(Some(std::sync::Arc::new(s3::Cold { base: None })));
    let (pos, flags) = match parse(cmd, &args[1..]) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("varvo: {e} (run varvo alone for the usage)");
            return ExitCode::from(2);
        }
    };
    let flag = |name: &str| flags.get(name).copied().flatten();
    let has = |name: &str| flags.contains_key(name);
    let out = match cmd.as_str() {
        "info" => info(&root),
        "ls" => ls(&root, flag("--limit")),
        "search" => {
            search(&root, &pos[1..].join(" "), flag("--k").unwrap_or(10))
        }
        "show" => match args.get(2) {
            Some(id) => show(&root, id),
            None => Err("show needs an id".into()),
        },
        "export" if has("--graph") => export_graph(&root, has("--cypher")),
        "export" if has("--cypher") => Err("--cypher goes with --graph".into()),
        "export" => export(&root),
        "log" => log(&root, flag("--limit")),
        "forget" => match args.get(2) {
            Some(id) => forget(&root, id),
            None => Err("forget needs an id".into()),
        },
        "repair" => repair(&root),
        "meter" => meter(&root, has("--prometheus")),
        "archive-offload" => match args.get(2) {
            Some(to) => open_owner(&root).and_then(|s| {
                s.set_cold_archive(std::sync::Arc::new(s3::Cold { base: Some(to.trim_end_matches('/').into()) })).map_err(|e| why(&e))?;
                let r = s.offload_archive().map_err(|e| why(&e))?;
                s.close().map_err(|e| e.to_string())?;
                println!("offloaded {} archive files ({} bytes) to {to}; the newest stays", r.files, r.bytes);
                Ok(())
            }),
            None => Err("archive-offload needs a folder or s3:// URL".into()),
        },
        "archive-fetch" => open_owner(&root).and_then(|s| {
            let r = s.fetch_archive().map_err(|e| why(&e))?;
            s.close().map_err(|e| e.to_string())?;
            println!("fetched back {} archive files ({} bytes)", r.files, r.bytes);
            Ok(())
        }),
        "snapshot" => match args.get(2) {
            Some(t) if t.starts_with("s3://") => snapshot_s3(&root, t),
            Some(t) => open(&root).and_then(|s| {
                let r = s.snapshot(Path::new(t)).map_err(|e| e.to_string())?;
                println!("snapshot of {} files: {} copied, {} extended, {} removed, {} bytes written", r.files, r.copied, r.extended, r.removed, r.bytes_written);
                s.close().map_err(|e| e.to_string())
            }),
            None => Err("snapshot needs a folder".into()),
        },
        "import" => match args.get(2) {
            Some(f) => match flag("--max-trust") {
                Some(t) if t > 3 => Err("--max-trust is 0 to 3".into()),
                t => import(&root, Path::new(f), t.unwrap_or(3) as u8),
            },
            None => Err("import needs a file".into()),
        },
        "set" => match (args.get(2), args.get(3)) {
            (Some(k), Some(v)) => Store::set_setting(&root, k, v).map(|_| println!("{k} = {v}")).map_err(|e| e.to_string()),
            _ => Err("set needs a setting and a value".into()),
        },
        "verify" => return verify(&root),
        // `varvo restore s3://bucket/prefix <folder>`: the URL comes where a store usually does
        "restore" => match args.get(2) {
            Some(to) => restore_s3(&args[1], Path::new(to)),
            None => Err("restore needs a folder to restore into".into()),
        },
        "change-key" => change_key(&root),
        "encrypt" => match args.get(2) {
            Some(to) => encrypt(&root, Path::new(to)),
            None => Err("encrypt needs a new folder".into()),
        },
        "migrate" => match args.get(2) {
            Some(to) => migrate(&root, Path::new(to)),
            None => Err("migrate needs a new folder".into()),
        },
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match out {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("varvo: {e}");
            ExitCode::FAILURE
        }
    }
}

/// The positional arguments and flags of a command, refused unless each flag is one the command
/// takes, a flag's value is a whole number, and the count of positional arguments is right: a
/// mistyped `--max-trust=0` must not import a file at full trust.
fn parse(cmd: &str, args: &[String]) -> std::result::Result<(Vec<String>, std::collections::HashMap<String, Option<usize>>), String> {
    // (flags taking a number, flags alone, positional arguments: least, most)
    let (valued, plain, least, most): (&[&str], &[&str], usize, usize) = match cmd {
        "ls" | "log" => (&["--limit"], &[], 1, 1),
        "search" => (&["--k"], &[], 2, usize::MAX),
        "export" => (&[], &["--graph", "--cypher"], 1, 1),
        "meter" => (&[], &["--prometheus"], 1, 1),
        "import" => (&["--max-trust"], &[], 2, 2),
        "show" | "forget" | "archive-offload" | "snapshot" | "restore" | "encrypt" | "migrate" => (&[], &[], 2, 2),
        "set" => (&[], &[], 3, 3),
        _ => (&[], &[], 1, 1),
    };
    let (mut pos, mut flags) = (Vec::new(), std::collections::HashMap::new());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if !a.starts_with("--") {
            pos.push(a.clone());
            continue;
        }
        let (name, inline) = match a.split_once('=') {
            Some((n, v)) => (n, Some(v.to_string())),
            None => (a.as_str(), None),
        };
        if valued.contains(&name) {
            let v = inline.or_else(|| it.next().cloned()).ok_or(format!("{name} needs a number"))?;
            flags.insert(name.to_string(), Some(v.parse::<usize>().map_err(|_| format!("{name} needs a whole number, not {v:?}"))?));
        } else if plain.contains(&name) && inline.is_none() {
            flags.insert(name.to_string(), None);
        } else {
            return Err(format!("{cmd} doesn't take {a}"));
        }
    }
    if pos.len() < least || pos.len() > most {
        return Err(format!("{cmd} takes {} argument{}, not {}", if least == most { least.to_string() } else { format!("at least {least}") }, if least == 1 { "" } else { "s" }, pos.len()));
    }
    Ok((pos, flags))
}

type Res = std::result::Result<(), String>;

/// Prints a line; false once the reader has gone (`varvo export | head`), so the caller stops.
fn out(line: std::fmt::Arguments) -> bool {
    writeln!(std::io::stdout().lock(), "{line}").is_ok()
}

/// A key from the environment, zeroed when dropped.
enum EnvKey {
    Pass(zeroize::Zeroizing<Vec<u8>>),
    Ext(String, zeroize::Zeroizing<[u8; 32]>),
}

impl EnvKey {
    fn key(&self) -> varvo_core::Key<'_> {
        match self {
            EnvKey::Pass(p) => varvo_core::Key::Passphrase(p),
            EnvKey::Ext(id, k) => varvo_core::Key::External { id, key: k },
        }
    }
}

/// `{prefix}PASSPHRASE`, or `{prefix}KEY_FILE` (32 raw bytes or 64 hex digits) named by
/// `{prefix}KEY_ID`; none when neither is set. `prefix` is `VARVO_`, or `VARVO_NEW_` for a new key.
fn env_key(prefix: &str) -> std::result::Result<Option<EnvKey>, String> {
    // the format's first name, Silt, read SILT_*: still read for a while, VARVO_* first
    let var = |n: &str| [prefix.to_string(), prefix.replacen("VARVO_", "SILT_", 1)].iter().find_map(|p| std::env::var(format!("{p}{n}")).ok().filter(|v| !v.is_empty()));
    match (var("PASSPHRASE"), var("KEY_FILE")) {
        (None, None) => Ok(None),
        (Some(p), None) => Ok(Some(EnvKey::Pass(zeroize::Zeroizing::new(p.into_bytes())))),
        (None, Some(f)) => {
            let raw = zeroize::Zeroizing::new(std::fs::read(&f).map_err(|e| format!("{prefix}KEY_FILE {f}: {e}"))?);
            let text = std::str::from_utf8(&raw).map(str::trim).unwrap_or("");
            let mut k = zeroize::Zeroizing::new([0u8; 32]);
            if text.len() == 64 && text.is_ascii() {
                for (i, b) in k.iter_mut().enumerate() {
                    *b = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).map_err(|_| format!("{f}: not hex"))?;
                }
            } else if raw.len() == 32 {
                k.copy_from_slice(&raw);
            } else {
                return Err(format!("{f} must hold 32 bytes, or 64 hex digits"));
            }
            Ok(Some(EnvKey::Ext(var("KEY_ID").unwrap_or(f), k)))
        }
        (Some(_), Some(_)) => Err(format!("set {prefix}PASSPHRASE or {prefix}KEY_FILE, not both")),
    }
}

/// The store as the owner if no program has it open, else as a guest (`Store::join`).
fn open(root: &Path) -> std::result::Result<Store, String> {
    let s = match env_key("VARVO_")? {
        Some(k) => Store::join_with_key(root, k.key()),
        None => Store::join(root),
    };
    s.map_err(|e| format!("can't open {}: {}", root.display(), why(&e)))
}

/// The store as its only program (`Store::open`).
fn open_owner(root: &Path) -> std::result::Result<Store, String> {
    let s = match env_key("VARVO_")? {
        Some(k) => Store::open_with_key(root, k.key()),
        None => Store::open(root),
    };
    s.map_err(|e| format!("can't open {} as its only program: {}", root.display(), why(&e)))
}

fn why(e: &varvo_core::Error) -> String {
    match e {
        varvo_core::Error::KeyNeeded => "it is encrypted: set VARVO_PASSPHRASE or VARVO_KEY_FILE".into(),
        varvo_core::Error::WrongKey => "that key doesn't open it".into(),
        e => e.to_string(),
    }
}

/// A snapshot to S3 (or anything that speaks its API): staged locally, then pushed, with one
/// writer per prefix (docs/guide/operations.md).
fn snapshot_s3(root: &Path, url: &str) -> Res {
    let target = s3::S3::from_url(url)?;
    let s = open(root)?;
    if s.manifest().encryption.is_none() {
        eprintln!("varvo: note: this store is not encrypted, so its text goes to the bucket as it is; `varvo encrypt` makes an encrypted copy");
    }
    let store_id = hex(&s.manifest().store_id());
    let staging = s3::staging(&store_id);
    let r = s.snapshot(&staging).map_err(|e| why(&e))?;
    s.close().map_err(|e| e.to_string())?;
    let (uploaded, removed, bytes) = s3::push(&target, &staging, &store_id)?;
    println!("snapshot of {} files to {url}: {uploaded} uploaded ({bytes} bytes), {removed} removed (staged in {}, {} copied there)", r.files, staging.display(), r.copied + r.extended);
    Ok(())
}

/// Downloads a snapshot from S3 into a new folder, which becomes a store; this copy is then the
/// one that may push there next.
fn restore_s3(url: &str, to: &Path) -> Res {
    let (n, bytes, _) = s3::restore(&s3::S3::from_url(url)?, to)?;
    println!("restored {n} files ({bytes} bytes) into {}: open it as a store; snapshots of it may push to {url}", to.display());
    Ok(())
}

/// Copies a plain store into a new folder as an encrypted one, with the key in
/// `VARVO_NEW_PASSPHRASE` or `VARVO_NEW_KEY_FILE`.
fn encrypt(root: &Path, to: &Path) -> Res {
    let new = env_key("VARVO_NEW_")?.ok_or("set VARVO_NEW_PASSPHRASE or VARVO_NEW_KEY_FILE to the new store's key")?;
    let r = Store::encrypt_into(root, to, new.key()).map_err(|e| why(&e))?;
    println!("encrypted copy in {}: {} memories, {} segments, {} archive blocks{}", to.display(), r.memories, r.segments, r.archive_blocks, if r.damaged_skipped > 0 { format!("; {} damaged stretches left out (still in the plain store)", r.damaged_skipped) } else { String::new() });
    println!("the plain store at {} is unchanged: delete it once you have checked the copy", root.display());
    Ok(())
}

/// Copies a store in Silt's format, Varvo's first name, into a new folder in Varvo's; an
/// encrypted one with its key in `VARVO_PASSPHRASE` or `VARVO_KEY_FILE`.
fn migrate(root: &Path, to: &Path) -> Res {
    let key = env_key("VARVO_")?;
    let r = Store::migrate(root, to, key.as_ref().map(EnvKey::key)).map_err(|e| why(&e))?;
    println!("migrated into {}: {} memories, {} segments, {} archive blocks, {} keys computed again", to.display(), r.memories, r.segments, r.archive_blocks, r.keys_recomputed);
    println!("the Silt store at {} is unchanged: delete it once you have checked the copy", root.display());
    Ok(())
}

/// Wraps an encrypted store's data key with the key in `VARVO_NEW_PASSPHRASE` or `VARVO_NEW_KEY_FILE`.
fn change_key(root: &Path) -> Res {
    let old = env_key("VARVO_")?.ok_or("set VARVO_PASSPHRASE or VARVO_KEY_FILE to the store's key")?;
    let new = env_key("VARVO_NEW_")?.ok_or("set VARVO_NEW_PASSPHRASE or VARVO_NEW_KEY_FILE to the new key")?;
    Store::change_key(root, old.key(), new.key()).map_err(|e| why(&e))?;
    println!("key changed: the old one no longer opens {}", root.display());
    Ok(())
}

/// One line of memory text a terminal can't act on: control characters become spaces.
fn safe(text: &str, max: usize) -> String {
    let t: String = text.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    if t.chars().count() > max {
        format!("{}…", t.chars().take(max).collect::<String>())
    } else {
        t
    }
}

fn hex(id: &Id) -> String {
    id.iter().map(|b| format!("{b:02x}")).collect()
}

fn parse_id(s: &str) -> std::result::Result<Id, String> {
    let b: Vec<u8> = (0..s.len()).step_by(2).filter_map(|i| s.get(i..i + 2).and_then(|h| u8::from_str_radix(h, 16).ok())).collect();
    b.try_into().map_err(|_| "an id is 32 hex digits".to_string())
}

fn name<'a>(names: &'a [&'a str], i: u8) -> &'a str {
    names.get(i as usize).copied().unwrap_or("?")
}

/// The store's usage counters, summed over every program, with amounts if MANIFEST sets prices.
/// Reads the meter files only: it doesn't open the store.
fn meter(root: &Path, prometheus: bool) -> Res {
    Manifest::load(root)?;
    let u = varvo_core::meter::usage(root);
    if prometheus {
        // from the files alone: the gauges need the store open (Store::metrics)
        print!("{}", varvo_core::meter::prometheus(&u, &[]));
        return Ok(());
    }
    if u.counters.is_empty() {
        println!("nothing counted yet");
        return Ok(());
    }
    for (k, v) in &u.counters {
        println!("{k:<22}{v}");
    }
    println!("tokens counted by     {}", u.tokenizers.join(", "));
    let money = |label: &str, x: Option<f64>| match x {
        Some(x) => println!("{label:<22}{x:.4} (estimate, at the prices in MANIFEST)"),
        None => println!("{label:<22}no price set (varvo set <store> cost.input_per_million_tokens <price>)"),
    };
    money("recall cost", u.recall_cost);
    money("helper cost", u.helper_cost);
    Ok(())
}

/// Writes every memory of a `varvo export` file into the store: new ids, with links and sources
/// between imported memories mapped to them. Lines whose embedding came from another model, or
/// with none, are refused: this command has no model to embed them with.
fn import(root: &Path, file: &Path, max_trust: u8) -> Res {
    use std::collections::HashMap;
    use std::io::BufRead;
    let s = open(root)?;
    let (model, dims) = (s.manifest().embedding.model_id.clone(), s.manifest().embedding.dims as usize);
    let read = || std::fs::File::open(file).map(std::io::BufReader::new).map_err(|e| format!("{}: {e}", file.display()));
    // every line checked before any is written, so a bad line leaves the store as it was
    for (n, line) in read()?.lines().enumerate() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let j: serde_json::Value = serde_json::from_str(&line).map_err(|e| format!("line {}: {e}; nothing imported", n + 1))?;
        let get = |k: &str| j.get(k).filter(|v| !v.is_null());
        if get("model").and_then(|m| m.as_str()) != Some(model.as_str()) {
            return Err(format!("line {}: made with {:?}, this store uses {model}: its embedding would mean nothing here; nothing imported", n + 1, get("model")));
        }
        let named = |names: &[&str], k: &str| get(k).and_then(|v| v.as_str()).is_some_and(|v| names.contains(&v));
        let fine = get("embedding").and_then(|e| serde_json::from_value::<Vec<f32>>(e.clone()).ok()).is_some_and(|e| e.len() == dims);
        if !fine || !named(&CLASSES, "class") || !named(&SOURCES, "source") {
            return Err(format!("line {}: needs an embedding of {dims} numbers, a known class and a known source; nothing imported", n + 1));
        }
    }
    let f = read()?;
    let (mut ids, mut pending, mut skipped) = (HashMap::<String, Id>::new(), Vec::<varvo_core::Pending>::new(), (0usize, 0usize));
    let now = varvo_core::store::now_micros();
    for (n, line) in f.lines().enumerate() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let j: serde_json::Value = serde_json::from_str(&line).map_err(|e| format!("line {}: {e}", n + 1))?;
        let get = |k: &str| j.get(k).filter(|v| !v.is_null());
        if get("model").and_then(|m| m.as_str()) != Some(model.as_str()) {
            return Err(format!("line {}: made with {:?}, this store uses {model}: its embedding would mean nothing here", n + 1, get("model")));
        }
        let embedding: Vec<f32> = get("embedding").and_then(|e| serde_json::from_value(e.clone()).ok()).filter(|e: &Vec<f32>| e.len() == dims).ok_or(format!("line {}: no embedding of {dims} numbers", n + 1))?;
        let pos = |names: &[&str], k: &str| get(k).and_then(|v| v.as_str()).and_then(|v| names.iter().position(|x| *x == v)).map(|i| i as u8);
        let class = pos(&CLASSES, "class").ok_or(format!("line {}: unknown class", n + 1))?;
        let expires_at = get("expires_at").and_then(|v| v.as_i64()).unwrap_or(0);
        if class == CLASS_CACHE && expires_at != 0 && expires_at <= now {
            skipped.0 += 1; // an expired cache result
            continue;
        }
        let map = |id: &str| ids.get(id).copied();
        let strs = |k: &str| get(k).and_then(|v| serde_json::from_value::<Vec<String>>(v.clone()).ok()).unwrap_or_default();
        if get("sources").is_some() {
            // a source's version is read below: the writes before this line must be applied first
            for p in pending.drain(..) {
                p.wait().map_err(|e| e.to_string())?;
            }
        }
        let sources: Vec<(Id, Id)> = get("sources")
            .and_then(|v| serde_json::from_value::<Vec<(String, String)>>(v.clone()).ok())
            .unwrap_or_default()
            .iter()
            .filter_map(|(m, _)| map(m))
            .filter_map(|m| s.current(m).ok().flatten().map(|(_, _, v)| (m, v.version_id)))
            .collect();
        let m = varvo_core::NewMemory {
            text: get("text").and_then(|v| v.as_str()).unwrap_or("").into(),
            embedding,
            class,
            source_kind: pos(&SOURCES, "source").ok_or(format!("line {}: unknown source", n + 1))?,
            trust: (get("trust").and_then(|v| v.as_u64()).unwrap_or(0) as u8).min(max_trust),
            importance: get("importance").and_then(|v| v.as_u64()).unwrap_or(0) as u8,
            provenance: get("provenance").and_then(|v| v.as_str()).unwrap_or(r#"{"origin":"import"}"#).into(),
            session_no: get("session").and_then(|v| v.as_u64()).unwrap_or(0),
            keep: strs("keep"),
            links: strs("links").iter().filter_map(|l| map(l)).collect(),
            sources,
            terms: strs("terms"),
            cache_key: get("cache_key").and_then(|v| v.as_str()).and_then(|h| (0..32).map(|i| u8::from_str_radix(h.get(2 * i..2 * i + 2)?, 16).ok()).collect::<Option<Vec<u8>>>()).and_then(|v| v.try_into().ok()),
            ttl_seconds: (class == CLASS_CACHE && expires_at > now).then(|| ((expires_at - now) / 1_000_000).max(1) as u64),
            media: get("media").and_then(|v| v.as_str()).map(String::from),
            ..Default::default()
        };
        match s.write(&m) {
            Ok((id, p)) => {
                pending.push(p);
                if let Some(old) = get("id").and_then(|v| v.as_str()) {
                    ids.insert(old.into(), id);
                }
            }
            Err(e) => {
                eprintln!("varvo: line {} not imported: {e}", n + 1); // a trust rule, for example
                skipped.1 += 1;
            }
        }
    }
    for p in pending {
        p.wait().map_err(|e| e.to_string())?;
    }
    s.close().map_err(|e| e.to_string())?;
    println!("imported {} memories{}{}", ids.len(), if skipped.0 > 0 { format!("; {} expired cache results skipped", skipped.0) } else { String::new() }, if skipped.1 > 0 { format!("; {} refused", skipped.1) } else { String::new() });
    Ok(())
}

fn info(root: &Path) -> Res {
    let m = Manifest::load(root)?;
    let s = open(root)?;
    let mems = s.memories().map_err(|e| e.to_string())?;
    let count = |f: &dyn Fn(&IndexEntry) -> usize, n: usize| (0..n).map(|k| mems.iter().filter(|(_, _, e)| f(e) == k).count()).collect::<Vec<_>>();
    let disk: u64 = walk(root).iter().filter_map(|p| p.metadata().ok()).map(|m| m.len()).sum();
    println!("store       {}", root.display());
    println!("format      {}.{}", m.format_major, m.format_minor);
    println!("encrypted   {}", match m.encryption.as_ref().map(|e| &e.kdf) {
        None => "no".to_string(),
        Some(varvo_core::crypto::Kdf::Argon2id { .. }) => "yes, with a passphrase".to_string(),
        Some(varvo_core::crypto::Kdf::External { key_id }) => format!("yes, with the outside key {}", safe(key_id, 80)),
    });
    println!("model       {} ({} dims, {})", m.embedding.model_id, m.embedding.dims, m.embedding.encoding);
    println!("owner       {}", if s.is_owner() { "this program (no other had it open)" } else { "another program; opened as a guest" });
    println!("memories    {} in {} clusters", mems.len(), s.cluster_count());
    println!("by class    {:?}", CLASSES.iter().zip(count(&|e| e.class as usize, 4)).collect::<Vec<_>>());
    println!("by level    {:?}", ["verbatim", "trimmed", "gist", "merged"].iter().zip(count(&|e| e.level as usize, 4)).collect::<Vec<_>>());
    println!("by trust    {:?}", (0..4).zip(count(&|e| e.trust as usize, 4)).collect::<Vec<_>>());
    println!("disk        {:.1} MB", disk as f64 / 1e6);
    println!("agent clock {:.1} active hours", s.agent_time() as f64 / 3.6e9);
    Ok(())
}

fn ls(root: &Path, limit: Option<usize>) -> Res {
    let s = open(root)?;
    let mems = s.memories().map_err(|e| e.to_string())?;
    println!("{:<32}  {:<7}  lvl  trust  text", "id", "class");
    for (id, _, e) in mems.iter().take(limit.unwrap_or(usize::MAX)) {
        let text = s.current(*id).map_err(|e| e.to_string())?.and_then(|c| c.2.body.text).unwrap_or_default();
        if !out(format_args!("{}  {:<7}  {:>3}  {:>5}  {}", hex(id), name(&CLASSES, e.class), e.level, e.trust, safe(&text, 80))) {
            break;
        }
    }
    Ok(())
}

fn search(root: &Path, words: &str, k: usize) -> Res {
    let s = open(root)?;
    // exact words only: the command has no embedding model, so the cue's embedding is unused
    let zero = vec![0.0; s.manifest().embedding.dims as usize];
    for h in s.recall(words, &zero, RecallOpts { k, probe: None, meaning_weight: Some(0.0) }).map_err(|e| e.to_string())? {
        println!("{}  trust {}  level {}  {}", hex(&h.memory_id), h.trust, h.level, safe(&h.text, 100));
    }
    Ok(())
}

fn show(root: &Path, id: &str) -> Res {
    let s = open(root)?;
    let Some((home, e, v)) = s.current(parse_id(id)?).map_err(|e| e.to_string())? else { return Err(format!("no live memory {id}")) };
    println!("id          {id}");
    println!("home        cluster {home}");
    println!("class       {}   level {}   trust {}   importance {}", name(&CLASSES, v.class), v.level, v.trust, v.importance);
    println!("source      {}   provenance {}", name(&SOURCES, v.source_kind), safe(v.body.provenance.as_deref().unwrap_or(""), 200));
    println!("used        {} times; first seen at agent time {:.1} h", e.access_count, e.first_seen as f64 / 3.6e9);
    if v.session_no != 0 {
        println!("session     {}", v.session_no);
    }
    if let Some(k) = &v.body.keep {
        println!("keep        {}", k.iter().map(|k| safe(k, 60)).collect::<Vec<_>>().join(" | "));
    }
    if v.level > 0 || v.older_in_archive {
        println!("older       fuller versions are in the archive (recall_detail)");
    }
    println!("text\n{}", v.body.text.unwrap_or_default().lines().map(|l| format!("  {}", safe(l, usize::MAX))).collect::<Vec<_>>().join("\n"));
    Ok(())
}

/// The keyed facts as a graph (docs/guide/cli.md): one row per fact, its subject and property,
/// its text, its id, and the subjects of other keyed facts its text names (edges). CSV, or Cypher
/// statements for a graph database.
fn export_graph(root: &Path, cypher: bool) -> Res {
    let s = open(root)?;
    let csv = |t: &str| format!("\"{}\"", t.replace('"', "\"\""));
    let cy = |t: &str| format!("'{}'", t.replace('\\', "\\\\").replace('\'', "\\'"));
    if !cypher && !out(format_args!("subject,property,text,id,names")) {
        return Ok(());
    }
    for (id, _, _) in s.memories().map_err(|e| e.to_string())? {
        let Some((_, _, v)) = s.current(id).map_err(|e| e.to_string())? else { continue };
        let Some(key) = v.body.keywords.iter().flatten().find_map(|k| k.strip_prefix("key:")) else { continue };
        let (subject, property) = key.split_once(" | ").unwrap_or((key, ""));
        let text = v.body.text.clone().unwrap_or_default();
        let names = s.subjects_named_in(&text, Some(subject));
        let line = if cypher {
            let mut q = format!("MERGE (s:Subject {{name: {}}}) MERGE (s)-[:FACT {{property: {}, text: {}, id: '{}'}}]->(f:Fact {{id: '{}'}})", cy(subject), cy(property), cy(&text), hex(&id), hex(&id));
            for n in &names {
                q.push_str(&format!(" MERGE (o:Subject {{name: {}}}) MERGE (f)-[:NAMES]->(o)", cy(n)));
            }
            q + ";"
        } else {
            format!("{},{},{},{},{}", csv(subject), csv(property), csv(&text), hex(&id), csv(&names.join(";")))
        };
        if !out(format_args!("{line}")) {
            break;
        }
    }
    Ok(())
}

fn export(root: &Path) -> Res {
    let s = open(root)?;
    let model = s.manifest().embedding.model_id.clone();
    for (id, home, _) in s.memories().map_err(|e| e.to_string())? {
        let Some((_, e, v)) = s.current(id).map_err(|e| e.to_string())? else { continue };
        // the exact terms that carry connections (entity:, scope:, tag:, brief:), not the text's own words
        let terms: Vec<&String> = v.body.keywords.iter().flatten().filter(|k| k.contains(':')).collect();
        let line = json!({
            "id": hex(&id), "home": home, "class": name(&CLASSES, v.class), "level": v.level, "trust": v.trust,
            "source": name(&SOURCES, v.source_kind), "importance": v.importance, "session": v.session_no,
            "created_at": v.created_at, "access_count": e.access_count,
            "provenance": v.body.provenance, "keep": v.body.keep, "text": v.body.text,
            "links": v.body.links.map(|l| l.iter().map(hex).collect::<Vec<_>>()),
            "sources": v.body.sources.map(|l| l.iter().map(|(m, ver)| (hex(m), hex(ver))).collect::<Vec<_>>()),
            "terms": terms, "cache_key": v.body.cache_key.map(|k| k.iter().map(|b| format!("{b:02x}")).collect::<String>()),
            "expires_at": v.expires_at, "media": v.body.media, "model": model, "embedding": s.caller_embedding(&v.embedding),
        });
        if !out(format_args!("{line}")) {
            break;
        }
    }
    Ok(())
}

/// Every record the segments hold, oldest first: an audit trail of who wrote what, when, from
/// where. Read-only, like `verify`. Compaction drops replaced records (their old versions stay
/// in the archive), so this is what the store holds now, not every write it ever took.
fn log(root: &Path, limit: Option<usize>) -> Res {
    let m = Manifest::load(root)?;
    let (spec, max) = (m.embed_spec(), m.segments.max_record_bytes as usize);
    let keys = varvo_core::store::unlock_keys(root, env_key("VARVO_")?.as_ref().map(EnvKey::key)).map_err(|e| why(&e))?;
    // versions and deletes carry wall-clock time; notes and uses carry the agent clock, so they
    // can't be put in the same order and are left out
    let mut rows: Vec<(i64, String)> = Vec::new();
    for p in walk(&root.join("clusters")) {
        let file = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !(file.starts_with('s') && file.ends_with(".vv")) {
            continue;
        }
        let Ok(b) = std::fs::read(&p) else { continue };
        let Ok(scan) = scan_segment_with(&b, spec, max, keys.as_deref()) else { continue };
        for (_, rec) in scan.records {
            match rec {
                Record::Version(v) => rows.push((v.created_at, format!("write   {}  {:<6} trust {}  level {}  {}  {}", hex(&v.memory_id), name(&SOURCES, v.source_kind), v.trust, v.level, safe(v.body.provenance.as_deref().unwrap_or(""), 60), safe(v.body.text.as_deref().unwrap_or(""), 60)))),
                Record::Small(s) if matches!(s.body, SmallBody::Tombstone { pointer_only: false }) => rows.push((s.time, format!("delete  {}  {:<6} trust {}", hex(&s.memory_id), name(&SOURCES, s.source_kind), s.trust))),
                _ => {}
            }
        }
    }
    rows.sort_by_key(|r| r.0);
    for (t, r) in rows.iter().take(limit.unwrap_or(usize::MAX)) {
        if !out(format_args!("{t:>16}  {r}")) {
            break;
        }
    }
    Ok(())
}

/// Deletes a memory, purges it at once, and shows that its text is in no file of the store.
fn forget(root: &Path, id: &str) -> Res {
    let s = open(root)?;
    let mid = parse_id(id)?;
    let Some((_, _, v)) = s.current(mid).map_err(|e| e.to_string())? else { return Err(format!("no live memory {id}")) };
    let text = v.body.text.unwrap_or_default();
    s.delete(mid).map_err(|e| e.to_string())?;
    if !s.is_owner() {
        println!("deleted; another program owns the store, and its next sleep removes the text from every file");
        return Ok(());
    }
    // a sleep that fades nothing runs the purge (SPEC "Delete")
    let r = s.sleep(&varvo_core::Keep).map_err(|e| e.to_string())?;
    s.close().map_err(|e| e.to_string())?;
    let left = if text.is_empty() { Vec::new() } else { varvo_core::files_holding(root, text.as_bytes()).map_err(|e| e.to_string())? };
    if left.is_empty() {
        println!("deleted and purged ({} removed): its text is in no file of the store", r.purged);
        Ok(())
    } else {
        Err(format!("deleted, but its text is still in {}", left.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")))
    }
}

/// Rebuilds every cache (each cluster's `cache.vv`, the centroids and the locator files) from the
/// segments and the archive, the store's sources of truth. Needs the store closed by every other program.
fn repair(root: &Path) -> Res {
    let s = open_owner(root)?;
    s.close().map_err(|e| e.to_string())?;
    // the store's owner lock is held while the caches go, so no program opens it in between
    let lock = std::fs::OpenOptions::new().write(true).open(root.join("OWNER")).map_err(|e| e.to_string())?;
    if !varvo_core::os_io::try_lock(&lock).map_err(|e| e.to_string())? {
        return Err("another program opened the store: close it first".into());
    }
    let mut removed = 0;
    for p in walk(root) {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if matches!(name, "cache.vv" | "centroids.vv" | "locator.vv" | "words.vv" | "places.vv") {
            std::fs::remove_file(&p).map_err(|e| e.to_string())?;
            removed += 1;
        }
    }
    drop(lock);
    let s = open_owner(root)?;
    let (n, damaged) = (s.memories().map_err(|e| e.to_string())?.len(), s.damaged().len());
    s.close().map_err(|e| e.to_string())?;
    println!("rebuilt {removed} cache files from the segments: {n} memories{}", if damaged > 0 { format!("; {damaged} damaged stretches read past and kept in damaged/") } else { String::new() });
    Ok(())
}

fn walk(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(walk(&p));
        } else {
            out.push(p);
        }
    }
    out.sort();
    out
}

/// Checks every file it knows, without opening the store, so nothing is changed. Exit code 1 if
/// anything is damaged; a torn tail on an open segment is reported, and is what recovery cuts.
fn verify(root: &Path) -> ExitCode {
    let m = match Manifest::load(root) {
        Ok(m) => m,
        Err(e) => {
            println!("DAMAGED  MANIFEST: {e}");
            return ExitCode::FAILURE;
        }
    };
    let (id, spec, max) = (m.store_id(), m.embed_spec(), m.segments.max_record_bytes as usize);
    let keys = match env_key("VARVO_").and_then(|k| varvo_core::store::unlock_keys(root, k.as_ref().map(EnvKey::key)).map_err(|e| why(&e))) {
        Ok(k) => k,
        Err(e) => {
            println!("can't check {}: {e}", root.display());
            return ExitCode::FAILURE;
        }
    };
    let keys = keys.as_deref();
    let (mut checked, mut bad) = (0, 0);
    for p in walk(root) {
        let rel = p.strip_prefix(root).unwrap_or(&p).display().to_string();
        let file = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let cache = matches!(file, "cache.vv" | "centroids.vv" | "locator.vv" | "words.vv" | "places.vv" | "focus.vv" | "clock.vv" | "purge.vv");
        // a cache of an encrypted store is opened first; one whose pages fail is damaged
        let Ok(b) = (if cache { varvo_core::store::read_cache_with(&p, keys) } else { std::fs::read(&p) }) else {
            checked += 1;
            bad += 1;
            println!("DAMAGED  {rel}: can't be read or opened");
            continue;
        };
        let result: std::result::Result<String, String> = match file {
            n if rel.starts_with("clusters") && n.starts_with('s') && n.ends_with(".vv") => match scan_segment_with(&b, spec, max, keys) {
                // damage has good records after it; the store reads past it and keeps a copy (SPEC "Segment")
                Ok(sc) if !sc.damaged.is_empty() => Err(format!("{} damaged stretch(es) at {:?}: {} records still readable", sc.damaged.len(), sc.damaged.iter().map(|d| d.0).collect::<Vec<_>>(), sc.records.len())),
                Ok(sc) if sc.end < b.len() as u64 => Ok(format!("{} records; torn tail of {} bytes (a crash's unfinished write; recovery cuts it)", sc.records.len(), b.len() as u64 - sc.end)),
                Ok(sc) => Ok(format!("{} records", sc.records.len())),
                Err(e) => Err(e.to_string()),
            },
            "cache.vv" => CacheHeader::decode(&b, id).map_err(|e| e.to_string()).and_then(|h| {
                let part = |(at, len): (u64, u64)| b.get(at as usize..(at + len) as usize).ok_or("section past the end".to_string());
                IndexFile::decode(part(h.index)?, id).map_err(|e| format!("index: {e:?}"))?;
                VectorsView::new(part(h.vectors)?, id).map_err(|e| format!("vectors: {e:?}"))?;
                TermsFile::decode(part(h.terms)?, id).map_err(|e| format!("terms: {e:?}"))?;
                Ok("index, vectors and terms".into())
            }),
            "centroids.vv" => CentroidsFile::decode(&b, id).map(|_| String::new()).map_err(|e| e.to_string()),
            "locator.vv" => LocatorFile::decode(&b, id).map(|_| String::new()).map_err(|e| e.to_string()),
            "words.vv" => WordsFile::decode(&b, id).map(|w| format!("{} words", w.words.len())).map_err(|e| e.to_string()),
            "places.vv" => PlacesFile::decode(&b, id).map(|p| format!("{} memories", p.memories.len())).map_err(|e| e.to_string()),
            "focus.vv" => decode_focus(&b, id).map(|f| format!("{} entries", f.len())).map_err(|e| e.to_string()),
            "clock.vv" => ClockFile::decode(&b, id).map(|_| String::new()).map_err(|e| e.to_string()),
            "purge.vv" => decode_purge(&b, id).map(|p| format!("{} deletes awaiting their purge (the next sleep)", p.len())).map_err(|e| e.to_string()),
            n if rel.starts_with("archive") && n.ends_with(".vv") => CommonHeader::decode(&b).map_err(|e| e.to_string()).and_then(|_| {
                let (mut o, mut blocks) = (40, 0);
                while let Some((n, _)) = b.get(o..).and_then(|x| read_block_with(x, keys)) {
                    (o, blocks) = (o + n, blocks + 1);
                }
                if o == b.len() { Ok(format!("{blocks} blocks")) } else { Err(format!("{} bytes after the last good block", b.len() - o)) }
            }),
            n if rel.starts_with("archive") && n.ends_with(".cold") => varvo_core::cold::stub_info(&p).map(|(_, len, at)| format!("offloaded, {len} bytes at {at}")).map_err(|e| why(&e)),
            _ => continue, // MANIFEST (checked above), locks, the journal, inboxes, tmp
        };
        checked += 1;
        match result {
            Ok(note) => println!("ok       {rel}  {note}"),
            Err(e) => {
                bad += 1;
                println!("DAMAGED  {rel}: {e}");
            }
        }
    }
    println!("{checked} files checked, {bad} damaged{}", if bad > 0 { ": a damaged cache is rebuilt at the next open; a damaged segment or archive needs a backup" } else { "" });
    if bad > 0 { ExitCode::FAILURE } else { ExitCode::SUCCESS }
}
