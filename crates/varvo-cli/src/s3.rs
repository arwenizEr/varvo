//! Snapshots to S3 and anything that speaks its API (docs/guide/operations.md, "Snapshots to
//! object storage"): AWS Signature Version 4, path-style requests, and one writer per prefix
//! enforced with conditional writes on a WRITER object.

use hmac::{Hmac, KeyInit, Mac};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

type Res<T> = Result<T, String>;

/// Where to put objects: from `s3://bucket/prefix` and the usual AWS environment variables.
pub struct S3 {
    endpoint: String,
    host: String,
    region: String,
    bucket: String,
    prefix: String,
    access: String,
    secret: String,
    token: Option<String>,
    agent: ureq::Agent,
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn sha256(b: &[u8]) -> String {
    hex(&Sha256::digest(b))
}

fn hmac(key: &[u8], msg: &str) -> Vec<u8> {
    let mut m = <Hmac<Sha256> as KeyInit>::new_from_slice(key).expect("any key length");
    m.update(msg.as_bytes());
    m.finalize().into_bytes().to_vec()
}

/// RFC 3986 encoding of a path or query value; `/` kept in paths.
fn encode(s: &str, keep_slash: bool) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
            b'/' if keep_slash => "/".into(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// (YYYYMMDD'T'HHMMSS'Z', YYYYMMDD) now, in UTC.
fn amz_now() -> (String, String) {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // days since 1970-01-01 to a civil date (Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let y = yoe + era * 400 + i64::from(m <= 2);
    let date = format!("{y:04}{m:02}{d:02}");
    (format!("{date}T{:02}{:02}{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60), date)
}

/// A response: its status, ETag and body.
pub struct Reply {
    pub status: u16,
    pub etag: Option<String>,
    pub body: Vec<u8>,
}

impl S3 {
    /// `s3://bucket/prefix`, with `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, optionally
    /// `AWS_SESSION_TOKEN`, `AWS_REGION` (us-east-1) and `VARVO_S3_ENDPOINT` (another service, or
    /// a local one such as MinIO; default AWS's for the region).
    pub fn from_url(url: &str) -> Res<S3> {
        let rest = url.strip_prefix("s3://").ok_or("not an s3:// URL")?;
        let (bucket, prefix) = rest.split_once('/').unwrap_or((rest, ""));
        if bucket.is_empty() {
            return Err("the URL names no bucket".into());
        }
        let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let region = var("AWS_REGION").or_else(|| var("AWS_DEFAULT_REGION")).unwrap_or_else(|| "us-east-1".into());
        let endpoint = var("VARVO_S3_ENDPOINT").unwrap_or_else(|| format!("https://s3.{region}.amazonaws.com")).trim_end_matches('/').to_string();
        let host = endpoint.split("://").nth(1).unwrap_or(&endpoint).to_string();
        let agent = ureq::Agent::config_builder().http_status_as_error(false).build().into();
        Ok(S3 {
            endpoint,
            host,
            region,
            bucket: bucket.into(),
            prefix: prefix.trim_matches('/').into(),
            access: var("AWS_ACCESS_KEY_ID").ok_or("set AWS_ACCESS_KEY_ID")?,
            secret: var("AWS_SECRET_ACCESS_KEY").ok_or("set AWS_SECRET_ACCESS_KEY")?,
            token: var("AWS_SESSION_TOKEN"),
            agent,
        })
    }

    fn key(&self, name: &str) -> String {
        if self.prefix.is_empty() { name.into() } else { format!("{}/{name}", self.prefix) }
    }

    /// One signed request. `query` is already sorted and encoded; `extra` are unsigned headers.
    fn request(&self, method: &str, key: &str, query: &str, body: &[u8], extra: &[(&str, &str)]) -> Res<Reply> {
        let (amz, date) = amz_now();
        let path = format!("/{}/{}", encode(&self.bucket, false), encode(key, true));
        let payload = sha256(body);
        let mut headers = vec![("host", self.host.clone()), ("x-amz-content-sha256", payload.clone()), ("x-amz-date", amz.clone())];
        if let Some(t) = &self.token {
            headers.push(("x-amz-security-token", t.clone()));
        }
        let signed: Vec<&str> = headers.iter().map(|h| h.0).collect();
        let canonical = format!("{method}\n{path}\n{query}\n{}\n{}\n{payload}", headers.iter().map(|(k, v)| format!("{k}:{}\n", v.trim())).collect::<String>(), signed.join(";"));
        let scope = format!("{date}/{}/s3/aws4_request", self.region);
        let to_sign = format!("AWS4-HMAC-SHA256\n{amz}\n{scope}\n{}", sha256(canonical.as_bytes()));
        let k = hmac(&hmac(&hmac(&hmac(format!("AWS4{}", self.secret).as_bytes(), &date), &self.region), "s3"), "aws4_request");
        let auth = format!("AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={}, Signature={}", self.access, signed.join(";"), hex(&hmac(&k, &to_sign)));
        let url = if query.is_empty() { format!("{}{path}", self.endpoint) } else { format!("{}{path}?{query}", self.endpoint) };
        let mut req = http::Request::builder().method(method).uri(&url).header("authorization", auth);
        for (k, v) in headers.iter().filter(|(k, _)| *k != "host") {
            req = req.header(*k, v);
        }
        for (k, v) in extra {
            req = req.header(*k, *v);
        }
        let req = req.body(body.to_vec()).map_err(|e| e.to_string())?;
        let mut resp = self.agent.run(req).map_err(|e| format!("{method} {key}: {e}"))?;
        let etag = resp.headers().get("etag").and_then(|v| v.to_str().ok()).map(str::to_owned);
        let status = resp.status().as_u16();
        let body = resp.body_mut().read_to_vec().map_err(|e| e.to_string())?;
        Ok(Reply { status, etag, body })
    }

    pub fn put(&self, name: &str, body: &[u8], cond: &[(&str, &str)]) -> Res<Reply> {
        self.request("PUT", &self.key(name), "", body, cond)
    }

    pub fn get(&self, name: &str) -> Res<Reply> {
        self.request("GET", &self.key(name), "", &[], &[])
    }

    pub fn delete(&self, name: &str) -> Res<Reply> {
        self.request("DELETE", &self.key(name), "", &[], &[])
    }

    /// Every object under the prefix, as (name relative to it, size).
    pub fn list(&self) -> Res<Vec<(String, u64)>> {
        let (mut out, mut token) = (Vec::new(), None::<String>);
        let base = if self.prefix.is_empty() { String::new() } else { format!("{}/", self.prefix) };
        loop {
            let mut q = vec![("list-type".to_string(), "2".to_string()), ("prefix".to_string(), base.clone())];
            if let Some(t) = &token {
                q.push(("continuation-token".into(), t.clone()));
            }
            q.sort();
            let query = q.iter().map(|(k, v)| format!("{}={}", encode(k, false), encode(v, false))).collect::<Vec<_>>().join("&");
            let r = self.request("GET", "", &query, &[], &[])?;
            if r.status != 200 {
                return Err(format!("listing {}: HTTP {} {}", self.bucket, r.status, String::from_utf8_lossy(&r.body)));
            }
            let xml = String::from_utf8_lossy(&r.body).into_owned();
            for part in xml.split("<Contents>").skip(1) {
                let field = |t: &str| part.split(&format!("<{t}>")).nth(1).and_then(|s| s.split(&format!("</{t}>")).next()).unwrap_or("");
                let name = field("Key").replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'");
                out.push((name.strip_prefix(&base).unwrap_or(&name).to_string(), field("Size").parse().unwrap_or(0)));
            }
            token = xml.split("<NextContinuationToken>").nth(1).and_then(|s| s.split("</NextContinuationToken>").next()).map(str::to_owned);
            if token.is_none() {
                return Ok(out);
            }
        }
    }
}

/// The staging folder of a store's snapshots to object storage, and the file in it that holds the
/// WRITER ETag this copy last saw.
pub fn staging(store_id: &str) -> PathBuf {
    std::env::var("VARVO_SNAPSHOT_STAGING").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir().join(format!("varvo-snapshot-{store_id}")))
}

fn etag_file(staging: &Path) -> PathBuf {
    staging.join("S3_WRITER_ETAG")
}

/// The files a snapshot folder lists in its SNAPSHOT, with their lengths.
fn listing(dir: &Path) -> Res<Vec<(String, u64)>> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("SNAPSHOT")).map_err(|e| format!("{}: {e}", dir.display()))?).map_err(|e| e.to_string())?;
    let files = v["files"].as_object().ok_or("SNAPSHOT without files")?;
    Ok(files.iter().map(|(k, t)| (k.clone(), t["len"].as_u64().unwrap_or(0))).collect())
}

/// A file name from a SNAPSHOT, refused unless it stays inside the folder: plain parts only, so a
/// bucket someone else can write to can't place files anywhere else on the machine that restores.
fn inside(name: &str) -> Res<&str> {
    let ok = !name.is_empty() && Path::new(name).components().all(|c| matches!(c, std::path::Component::Normal(_)));
    ok.then_some(name).ok_or_else(|| format!("{name:?}: not a path inside the store"))
}

/// The object a file's bytes go to: its name and the SHA-256 of its content, so an object never
/// changes once written. A push uploads only what no object holds yet, and a SNAPSHOT names the
/// objects it needs, so one interrupted at any point leaves the last whole snapshot readable.
fn object_for(name: &str, bytes: &[u8]) -> (String, String) {
    let sha: String = Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect();
    (format!("{name}.{}", &sha[..32]), sha)
}

/// A file's bytes as zstd compressed them, when that is smaller (an encrypted store's files are
/// not): what a push uploads, so objects cost less to store and to move.
fn packed(bytes: &[u8]) -> Option<Vec<u8>> {
    zstd::bulk::compress(bytes, 3).ok().filter(|c| c.len() < bytes.len())
}

/// Pushes the staged snapshot in `dir` to `s3`: claims the WRITER object first (refused if another
/// copy pushed since this one last did), uploads each file whose content no object holds yet,
/// puts SNAPSHOT naming the objects, and only then removes the objects no snapshot needs any more.
/// Returns (uploaded, removed, bytes).
pub fn push(s3: &S3, dir: &Path, store_id: &str) -> Res<(usize, usize, u64)> {
    let mine = std::fs::read_to_string(etag_file(dir)).ok().map(|s| s.trim().to_string());
    let remote = s3.get("WRITER")?;
    let seq = match remote.status {
        200 => {
            let w: serde_json::Value = serde_json::from_slice(&remote.body).map_err(|e| format!("WRITER: {e}"))?;
            if w["store_id"].as_str() != Some(store_id) {
                return Err("that prefix holds another store's snapshots".into());
            }
            if mine.as_deref() != remote.etag.as_deref() {
                return Err("another copy of this store pushed to that prefix since this one last did: restore from it (varvo restore), or push to another prefix".into());
            }
            w["seq"].as_u64().unwrap_or(0) + 1
        }
        404 => 1,
        s => return Err(format!("WRITER: HTTP {s} {}", String::from_utf8_lossy(&remote.body))),
    };
    let body = serde_json::json!({"store_id": store_id, "seq": seq}).to_string();
    let cond: Vec<(&str, &str)> = match &remote.etag {
        Some(e) if remote.status == 200 => vec![("if-match", e.as_str())],
        _ => vec![("if-none-match", "*")],
    };
    let claimed = s3.put("WRITER", body.as_bytes(), &cond)?;
    match claimed.status {
        200 => std::fs::write(etag_file(dir), claimed.etag.clone().unwrap_or_default()).map_err(|e| e.to_string())?,
        412 | 409 => return Err("another copy of this store pushed at the same moment: restore from it, or push to another prefix".into()),
        s => return Err(format!("claiming WRITER: HTTP {s} {}", String::from_utf8_lossy(&claimed.body))),
    }
    let have: std::collections::HashMap<String, u64> = s3.list()?.into_iter().collect();
    let (mut uploaded, mut removed, mut bytes) = (0, 0, 0u64);
    let mut files = serde_json::Map::new();
    for (name, len) in listing(dir)? {
        let b = std::fs::read(dir.join(inside(&name)?)).map_err(|e| format!("{name}: {e}"))?;
        if b.len() as u64 != len {
            return Err(format!("{name}: the staged copy is not the length its SNAPSHOT lists"));
        }
        let (key, sha) = object_for(&name, &b);
        let z = packed(&b);
        let (key, body) = match &z {
            Some(c) => (format!("{key}.zst"), c.as_slice()),
            None => (key, b.as_slice()),
        };
        if have.get(&key) != Some(&(body.len() as u64)) {
            let r = s3.put(&key, body, &[])?;
            if r.status != 200 {
                return Err(format!("putting {name}: HTTP {}", r.status));
            }
            (uploaded, bytes) = (uploaded + 1, bytes + body.len() as u64);
        }
        files.insert(name, serde_json::json!({"len": len, "sha256": sha, "object": key, "zstd": z.is_some()}));
    }
    let wanted: std::collections::HashSet<String> = files.values().filter_map(|t| t["object"].as_str().map(str::to_owned)).collect();
    let snap = serde_json::json!({"store_id": store_id, "seq": seq, "files": files}).to_string();
    if s3.put("SNAPSHOT", snap.as_bytes(), &[])?.status != 200 {
        return Err("putting SNAPSHOT failed".into());
    }
    // after SNAPSHOT: until it is in place, the previous one and every object it names stay whole
    for name in have.keys().filter(|n| !wanted.contains(n.as_str()) && !matches!(n.as_str(), "SNAPSHOT" | "WRITER")) {
        s3.delete(name)?;
        removed += 1;
    }
    Ok((uploaded, removed, bytes))
}

/// Downloads the snapshot at `s3` into `to` (a new or empty folder, which becomes a store), and
/// records the WRITER this copy now continues from in its staging folder. Every file is checked
/// against its listed length and SHA-256, and synced before the restore is reported. Returns
/// (files, bytes, store id).
pub fn restore(s3: &S3, to: &Path) -> Res<(usize, u64, String)> {
    if to.exists() && std::fs::read_dir(to).map_err(|e| e.to_string())?.next().is_some() {
        return Err(format!("{} is not empty", to.display()));
    }
    let snap = s3.get("SNAPSHOT")?;
    if snap.status != 200 {
        return Err(format!("no snapshot there (HTTP {})", snap.status));
    }
    let v: serde_json::Value = serde_json::from_slice(&snap.body).map_err(|e| e.to_string())?;
    let store_id = v["store_id"].as_str().ok_or("SNAPSHOT without a store id")?.to_string();
    let files = v["files"].as_object().ok_or("SNAPSHOT without files")?;
    for name in files.keys() {
        inside(name)?; // every name checked before anything is written
    }
    let writer = s3.get("WRITER")?;
    let mut dirs = std::collections::BTreeSet::new();
    for d in ["", "clusters", "archive", "journal", "tmp", "inbox"] {
        std::fs::create_dir_all(to.join(d)).map_err(|e| e.to_string())?;
        dirs.insert(to.join(d));
    }
    let (mut n, mut bytes) = (0, 0u64);
    for (name, t) in files {
        let object = t["object"].as_str().unwrap_or(name); // a snapshot pushed before objects were named by content
        let r = s3.get(object)?;
        let len = t["len"].as_u64().unwrap_or(0);
        let body = match t["zstd"].as_bool() {
            // decompressed into at most the listed length, so a bad object can't fill the disk
            Some(true) if r.status == 200 => zstd::bulk::decompress(&r.body, len as usize).map_err(|e| format!("{name}: {e}"))?,
            _ => r.body,
        };
        let sha: String = Sha256::digest(&body).iter().map(|b| format!("{b:02x}")).collect();
        if r.status != 200 || body.len() as u64 != len || t["sha256"].as_str().is_some_and(|want| want != sha) {
            return Err(format!("{name}: HTTP {}, or not the length or content its SNAPSHOT lists", r.status));
        }
        let p = to.join(name);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            dirs.insert(parent.to_path_buf());
        }
        let mut f = std::fs::File::create(&p).map_err(|e| e.to_string())?;
        std::io::Write::write_all(&mut f, &body).map_err(|e| e.to_string())?;
        varvo_core::os_io::durable_sync(&f).map_err(|e| e.to_string())?;
        (n, bytes) = (n + 1, bytes + body.len() as u64);
    }
    for d in &dirs {
        varvo_core::os_io::sync_dir(d).map_err(|e| e.to_string())?;
    }
    let st = staging(&store_id);
    std::fs::create_dir_all(&st).map_err(|e| e.to_string())?;
    std::fs::write(etag_file(&st), writer.etag.unwrap_or_default()).map_err(|e| e.to_string())?;
    Ok((n, bytes, store_id))
}

/// The `varvo` command's cold archive (docs/guide/operations.md, "Offloading the archive"): a
/// location is a file's path or an `s3://` URL, so any command can fetch; `base` is where
/// `archive-offload` puts files.
pub struct Cold {
    pub base: Option<String>,
}

fn io(e: String) -> std::io::Error {
    std::io::Error::other(e)
}

/// The S3 client and object name for an `s3://bucket/prefix/name` location.
fn at(location: &str) -> std::io::Result<(S3, String)> {
    let (dir, name) = location.rsplit_once('/').filter(|(d, _)| d.len() > "s3:/".len()).ok_or_else(|| io(format!("{location}: not an object")))?;
    Ok((S3::from_url(dir).map_err(io)?, name.to_string()))
}

impl varvo_core::ColdArchive for Cold {
    fn put(&self, name: &str, bytes: &[u8]) -> std::io::Result<String> {
        let base = self.base.as_deref().ok_or_else(|| io("no place to offload to".into()))?;
        if !base.starts_with("s3://") {
            return varvo_core::ColdFolder(base.into()).put(name, bytes);
        }
        let r = S3::from_url(base).map_err(io)?.put(name, bytes, &[]).map_err(io)?;
        if r.status != 200 {
            return Err(io(format!("putting {name}: HTTP {}", r.status)));
        }
        Ok(format!("{base}/{name}"))
    }
    fn get(&self, location: &str) -> std::io::Result<Vec<u8>> {
        if !location.starts_with("s3://") {
            return std::fs::read(location);
        }
        let (s3, name) = at(location)?;
        let r = s3.get(&name).map_err(io)?;
        if r.status != 200 {
            return Err(io(format!("HTTP {}", r.status)));
        }
        Ok(r.body)
    }
    fn remove(&self, location: &str) -> std::io::Result<()> {
        if !location.starts_with("s3://") {
            return varvo_core::ColdFolder(Default::default()).remove(location);
        }
        let (s3, name) = at(location)?;
        match s3.delete(&name).map_err(io)?.status {
            200 | 204 | 404 => Ok(()),
            s => Err(io(format!("removing {location}: HTTP {s}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_snapshot_names_only_paths_inside_the_store() {
        for ok in ["MANIFEST", "clusters/c00000001/s00000001.vv", "archive/a00000001.vv"] {
            assert!(inside(ok).is_ok(), "{ok}");
        }
        for bad in ["", "../x", "clusters/../../x", "/etc/passwd", "./MANIFEST", "a//b/.."] {
            assert!(inside(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_file_is_packed_only_when_that_is_smaller() {
        let text = b"the same words again and again ".repeat(100);
        let c = packed(&text).unwrap();
        assert!(c.len() < text.len() / 5);
        assert_eq!(zstd::bulk::decompress(&c, text.len()).unwrap(), text);
        assert!(zstd::bulk::decompress(&c, text.len() - 1).is_err(), "never past the listed length");
        let noise: Vec<u8> = (0..128u32).flat_map(|i| Sha256::digest(i.to_le_bytes())).collect(); // like ciphertext
        assert!(packed(&noise).is_none(), "encrypted bytes go up as they are");
    }

    #[test]
    fn an_object_is_named_by_its_content() {
        let (a, _) = object_for("MANIFEST", b"one");
        let (b, _) = object_for("MANIFEST", b"two");
        assert!(a != b && a.starts_with("MANIFEST.") && object_for("MANIFEST", b"one").0 == a);
    }
}
